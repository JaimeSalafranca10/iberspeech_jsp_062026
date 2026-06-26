"""
Adversarial iEEG Word Decoder — Subject-Invariant Causal Transformer
=====================================================================
*** This python file was checked and commented using Generative AI and code assistance ***

The baseline TransformerDecoder learns features that are discriminative for
word identity, but those features may be affected with subject-specific
signal (electrode layout, impedance, individual anatomy).  Because GroupKFold
holds out entire subjects, the model is evaluated on electrode configurations
it has never see.

This module adds a Domain-Adversarial Neural Network (DANN) branch that
explicitly pushes the shared word representations toward subject-invariance:

  ┌──────────────────────────────────────────────────────────────┐
  │  iEEGWordEncoder  →  word_repr  (B, L, d_model)              │
  │         ↓  causal transformer                                │
  │  context_repr  (B, L, d_model)                               │
  │         ├──→  WordClassifier  →  word logits  (main task)    │
  │         └──→  GradientReversalLayer(λ)                       │
  │                     ↓                                        │
  │              SubjectDiscriminator  →  subject logits         │
  └──────────────────────────────────────────────────────────────┘

Training objective (minimised jointly):
    L = L_word  +  λ · L_subject_disc

The GRL flips the sign of the gradient flowing INTO the encoder from
L_subject_disc.  The discriminator tries to identify the subject; the
encoder tries to produce representations the discriminator cannot read.
At equilibrium, word-discriminative but subject-invariant features emerge.


Integration
-----------
    from word_pooled_model         import MultiSubjectWordPooler
    from adversarial_word_decoder  import AdversarialConfig, AdversarialDecoder

    pooler = MultiSubjectWordPooler.load_state('pooler_state.pkl')
    X, y, groups = pooler.build_dataset()

    cfg     = AdversarialConfig(d_model=64, n_layers=2, lambda_adv=1.0)
    decoder = AdversarialDecoder(pooler, config=cfg)
    results = decoder.run_cv()
    decoder.plot_results(results)
    decoder.plot_training_dynamics(results)
"""

from __future__ import annotations

import math
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight

# Reuse sentence data structures from transformer_word_decoder
from transformer_word_decoder import (
    Sentence,
    SentenceDataset,
    collate_sentences,
    group_into_sentences,
    build_word_encoder,
    _get_scheduler,
)


# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class AdversarialConfig:
    """
    Full configuration for the adversarial causal transformer decoder.

    Adversarial training knobs
    --------------------------
    lambda_adv : float
        Maximum gradient reversal weight.  1.0 is the DANN default.
        Increase to 2–3 for stronger subject-invariance pressure at the
        cost of potentially reduced word-decoding accuracy.  Sweep with
        lambda_sweep() to find the Pareto-optimal value for your data.

    lambda_schedule : bool
        If True (recommended), ramps λ from 0 → lambda_adv over training
        using the DANN schedule: λ(p) = lambda_adv · (2/(1+exp(−γ·p))−1).
        This lets the encoder first learn word structure before adversarial
        pressure is applied.  If False, uses lambda_adv from epoch 1.

    lambda_gamma : float
        Controls the steepness of the λ ramp.  10.0 (default) reaches
        ~95% of lambda_adv by the end of training.  Higher = faster ramp.

    disc_hidden_dim : int
        Hidden dimension of the subject discriminator MLP.  Keep ≤ d_model
        to avoid an over-powerful discriminator that collapses encoder training.

    disc_dropout : float
        Dropout inside the subject discriminator.

    adv_pool_mode : 'mean' | 'last' | 'cls'
        How to pool context_repr (B, L, d) → (B, d) before the discriminator.
        'mean' — average over all non-padded positions (most stable).
        'last' — take the representation at the last real word position.
        'cls'  — prepend a learnable [CLS] token and read its output (TODO).

    use_subject_embedding : bool
        If True, adds a per-subject learned bias BEFORE the transformer.
        This is deliberately set False by default: if the transformer already
        receives a subject-specific bias, it can route subject information
        through that bias rather than the shared representation, defeating
        the adversarial objective.


    Sentence context / word encoder / transformer / training
    --------------------------------------------------------
    Same as TransformerConfig — see transformer_word_decoder.py for details.
    """

    # ── Adversarial ──────────────────────────────────────────────────────────
    lambda_adv      : float = 1.0
    lambda_schedule : bool  = True
    lambda_gamma    : float = 10.0
    disc_hidden_dim : int   = 64
    disc_dropout    : float = 0.3
    adv_pool_mode   : Literal['mean', 'last'] = 'mean'

    # ── FGSM input robustness ────────────────────────────────────────────────
    use_fgsm    : bool  = False
    fgsm_epsilon: float = 0.01

    # ── Sentence context ─────────────────────────────────────────────────────
    sentence_gap_sec : float = 2.0
    max_sentence_len : int   = 20

    # ── Word encoder ─────────────────────────────────────────────────────────
    word_encoder     : Literal['conv', 'mlp', 'gru'] = 'conv'
    word_encoder_dim : int   = 32

    # ── Transformer core ──────────────────────────────────────────────────────
    d_model         : int   = 64
    n_heads         : int   = 4
    n_layers        : int   = 2
    dim_feedforward : int   = 128
    dropout         : float = 0.3
    pre_norm        : bool  = True

    # ── Subject embedding (disabled by default for full invariance) ───────────
    use_subject_embedding : bool = False

    # ── Training ──────────────────────────────────────────────────────────────
    batch_size        : int   = 16
    learning_rate     : float = 5e-4
    num_epochs        : int   = 25
    weight_decay      : float = 1e-4
    use_class_weights : bool  = True
    label_smoothing   : float = 0.0
    lr_warmup_steps   : int   = 0
    gradient_clip     : float = 1.0

    # ── Cross-validation ──────────────────────────────────────────────────────
    n_cv_folds   : int = 5
    random_state : int = 42

    # ── Device ───────────────────────────────────────────────────────────────
    device : str = field(
        default_factory=lambda: 'cuda' if torch.cuda.is_available() else 'cpu'
    )

    @property
    def label(self) -> str:
        fgsm_tag = f"+FGSM(ε={self.fgsm_epsilon})" if self.use_fgsm else ""
        sched_tag = f"sched(γ={self.lambda_gamma})" if self.lambda_schedule else "fixed"
        return (
            f"DANN  enc={self.word_encoder}  d={self.d_model}  L={self.n_layers}  "
            f"λ={self.lambda_adv}({sched_tag})  pool={self.adv_pool_mode}{fgsm_tag}"
        )

    def validate(self):
        assert self.d_model % self.n_heads == 0, \
            f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
        assert self.word_encoder in ('conv', 'mlp', 'gru'), \
            f"word_encoder must be 'conv', 'mlp', or 'gru'"
        assert self.adv_pool_mode in ('mean', 'last'), \
            f"adv_pool_mode must be 'mean' or 'last'"


# ═════════════════════════════════════════════════════════════════════════════
# RESULTS
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class AdversarialResults:
    """
    CV results for the adversarial decoder.

    Extra fields vs TransformerResults
    -----------------------------------
    fold_disc_accs : List[List[float]]
        Subject discriminator accuracy at each logged epoch, per fold.
        Shape: (n_folds, n_log_points).
        Converging toward 1/n_subjects (chance) indicates subject-invariant
        representations are being learned.

    fold_disc_epochs : List[List[int]]
        Epoch indices at which discriminator accuracy was logged.

    subject_invariance_score : float
        Mean discriminator accuracy in the final epoch across folds.
        Closer to 1/n_subjects = more invariant.  Reported alongside
        word-decoding metrics so you can see the invariance–accuracy trade-off.
    """
    fold_f1s               : List[float]
    fold_accs              : List[float]
    fold_top5s             : List[float]
    y_true                 : List[int]
    y_pred                 : List[int]
    idx2word               : Dict[int, str]
    fold_disc_accs         : List[List[float]]
    fold_disc_epochs       : List[List[int]]
    subject_invariance_score : float
    n_subjects             : int
    config                 : Optional[AdversarialConfig] = None

    @property
    def macro_f1_mean(self)  -> float: return float(np.mean(self.fold_f1s))
    @property
    def macro_f1_std(self)   -> float: return float(np.std(self.fold_f1s))
    @property
    def acc_mean(self)        -> float: return float(np.mean(self.fold_accs))
    @property
    def acc_std(self)         -> float: return float(np.std(self.fold_accs))
    @property
    def top5_mean(self)       -> float: return float(np.mean(self.fold_top5s))
    @property
    def disc_chance(self)     -> float: return 1.0 / max(self.n_subjects, 1)

    def per_word_f1(self) -> pd.Series:
        labels    = sorted(set(self.y_true))
        per_class = f1_score(self.y_true, self.y_pred,
                             labels=labels, average=None, zero_division=0)
        names     = [self.idx2word.get(i, str(i)) for i in labels]
        return pd.Series(per_class, index=names).sort_values(ascending=False)

    def summary(self, chance: float):
        print("\n" + "═" * 64)
        print("  ADVERSARIAL DECODER  —  RESULTS")
        print("═" * 64)
        if self.config:
            print(f"  Config     : {self.config.label}")
        print(f"  Chance     : {chance*100:.2f}%  ({self.n_subjects} subjects)")
        print()
        print("  ── Word decoding ──────────────────────────────────────────")
        print(f"  Macro-F1   : {self.macro_f1_mean*100:.2f}% ± {self.macro_f1_std*100:.2f}%")
        print(f"  Top-1 acc  : {self.acc_mean*100:.2f}% ± {self.acc_std*100:.2f}%")
        print(f"  Top-5 acc  : {self.top5_mean*100:.2f}%")
        print()
        print("  ── Subject invariance ─────────────────────────────────────")
        print(f"  Disc acc (final)  : {self.subject_invariance_score*100:.2f}%")
        print(f"  Disc chance level : {self.disc_chance*100:.2f}%")
        gap = self.subject_invariance_score - self.disc_chance
        if gap < 0.05:
            verdict = "✓  Strong invariance achieved"
        elif gap < 0.15:
            verdict = "~  Partial invariance — try higher lambda_adv"
        else:
            verdict = "✗  Discriminator still strong — increase lambda_adv or epochs"
        print(f"  Gap (acc − chance): {gap*100:+.2f}pp  {verdict}")
        print("═" * 64)


# ═════════════════════════════════════════════════════════════════════════════
# GRADIENT REVERSAL LAYER
# ═════════════════════════════════════════════════════════════════════════════

class _GradientReversalFn(torch.autograd.Function):
    """
    Straight-through forward pass; negated + scaled gradient in backward.
    The alpha parameter controls how strongly the gradient is reversed —
    this is the λ in the DANN objective.
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(alpha)
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        alpha, = ctx.saved_tensors
        return -alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Applies gradient reversal with a scalar weight alpha.
    In the forward pass it is an identity function.
    In the backward pass it multiplies gradients by −alpha.

    Usage:
        grl = GradientReversalLayer()
        reversed_repr = grl(features, alpha=0.5)
    """
    def forward(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        alpha_t = torch.tensor(alpha, dtype=torch.float32, device=x.device)
        return _GradientReversalFn.apply(x, alpha_t)


# ═════════════════════════════════════════════════════════════════════════════
# MODEL
# ═════════════════════════════════════════════════════════════════════════════

class SubjectDiscriminator(nn.Module):
    """
    Shallow MLP that predicts the subject index from a pooled representation.
    Intentionally kept weak (1 hidden layer, high dropout) so the encoder
    is not chasing an impossible target.

    Input  : (B, d_model)  — pooled sentence representation
    Output : (B, n_subjects)  — subject logits
    """
    def __init__(self, d_model: int, n_subjects: int,
                 hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_subjects),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AdversarialCausalDecoder(nn.Module):
    """
    Causal transformer word decoder with a subject-adversarial branch.

    Forward returns two tensors:
        word_logits    : (B, L, vocab_size)   — per-position word predictions
        subject_logits : (B, n_subjects)      — pooled subject predictions

    The subject branch passes through a GradientReversalLayer, so:
    • The subject discriminator is trained to minimise subject cross-entropy.
    • The encoder is trained to MAXIMISE subject cross-entropy (via reversed grad).
    • The result is a representation that is good for words, bad for subject ID.
    """

    def __init__(
        self,
        n_features : int,
        vocab_size : int,
        n_subjects : int,
        config     : AdversarialConfig,
    ):
        super().__init__()
        config.validate()
        self.config     = config
        self.d_model    = config.d_model
        self.vocab_size = vocab_size

        # ── Shared word encoder ───────────────────────────────────────────────
        self.word_encoder = build_word_encoder(
            config.word_encoder, n_features,
            config.word_encoder_dim, config.d_model, config.dropout,
        )

        # ── Optional subject embedding (disabled by default) ──────────────────
        self.subject_emb = (
            nn.Embedding(n_subjects, config.d_model)
            if config.use_subject_embedding else None
        )

        # ── Causal transformer (no positional encoding — same reasoning as
        #    TransformerDecoder: position perfectly predicts word in a
        #    fixed-stimulus experiment, creating data leakage) ─────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = config.d_model,
            nhead           = config.n_heads,
            dim_feedforward = config.dim_feedforward,
            dropout         = config.dropout,
            batch_first     = True,
            norm_first      = config.pre_norm,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers           = config.n_layers,
            enable_nested_tensor = False,
        )

        # ── Word classifier head ───────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, vocab_size),
        )

        # ── Subject adversarial branch ────────────────────────────────────────
        self.grl = GradientReversalLayer()
        self.subject_discriminator = SubjectDiscriminator(
            d_model    = config.d_model,
            n_subjects = n_subjects,
            hidden_dim = config.disc_hidden_dim,
            dropout    = config.disc_dropout,
        )

    @staticmethod
    def _causal_mask(L: int, device) -> torch.Tensor:
        return torch.triu(
            torch.full((L, L), float('-inf'), device=device), diagonal=1
        )

    def _pool(
        self,
        context       : torch.Tensor,   # (B, L, d_model)
        key_pad_mask  : torch.Tensor,   # (B, L)  True = padding
    ) -> torch.Tensor:
        """Pool context → (B, d_model) for the subject discriminator."""
        mode = self.config.adv_pool_mode

        if mode == 'last':
            # Take the representation at the last non-padded position per sentence.
            # (~seq_len - 1) for non-padded sentences.
            real_lengths = (~key_pad_mask).sum(dim=1).clamp(min=1)   # (B,)
            idx          = (real_lengths - 1).unsqueeze(-1).unsqueeze(-1)
            idx          = idx.expand(-1, 1, self.d_model)            # (B,1,d)
            return context.gather(1, idx).squeeze(1)                  # (B,d)

        else:  # 'mean'
            # Masked mean — exclude padding positions.
            mask_float = (~key_pad_mask).unsqueeze(-1).float()        # (B,L,1)
            summed     = (context * mask_float).sum(dim=1)            # (B,d)
            counts     = mask_float.sum(dim=1).clamp(min=1)           # (B,1)
            return summed / counts                                     # (B,d)

    def forward(
        self,
        tokens       : torch.Tensor,   # (B, L, n_features, max_frames)
        subject_idx  : torch.Tensor,   # (B,)
        key_pad_mask : torch.Tensor,   # (B, L)  True = padding
        alpha        : float = 1.0,    # gradient reversal weight λ
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        word_logits    : (B, L, vocab_size)
        subject_logits : (B, n_subjects)
        """
        B, L, F, T = tokens.shape

        # Encode each word frame sequence → (B, L, d_model)
        word_repr = self.word_encoder(tokens.view(B * L, F, T))
        word_repr = word_repr.view(B, L, self.d_model)

        if self.subject_emb is not None:
            word_repr = word_repr + self.subject_emb(subject_idx).unsqueeze(1)

        causal  = self._causal_mask(L, tokens.device)
        context = self.transformer(
            word_repr,
            mask                 = causal,
            src_key_padding_mask = key_pad_mask,
        )                                                   # (B, L, d_model)

        word_logits = self.classifier(context)              # (B, L, vocab_size)

        # Subject adversarial branch
        pooled         = self._pool(context, key_pad_mask)  # (B, d_model)
        reversed_repr  = self.grl(pooled, alpha)
        subject_logits = self.subject_discriminator(reversed_repr)  # (B, n_subj)

        return word_logits, subject_logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ═════════════════════════════════════════════════════════════════════════════
# LAMBDA SCHEDULE
# ═════════════════════════════════════════════════════════════════════════════

def _compute_lambda(
    epoch      : int,
    num_epochs : int,
    lambda_max : float,
    gamma      : float,
    schedule   : bool,
) -> float:
    """
    DANN lambda schedule (Ganin et al. 2016, eq. 6).
    p = fraction of training completed.
    λ(p) = lambda_max · (2 / (1 + exp(−γ·p)) − 1)
    At p=0: λ≈0.  At p=1: λ≈lambda_max.
    """
    if not schedule:
        return lambda_max
    p = epoch / max(num_epochs, 1)
    return lambda_max * (2.0 / (1.0 + math.exp(-gamma * p)) - 1.0)


# ═════════════════════════════════════════════════════════════════════════════
# TRAINING & EVALUATION LOOPS
# ═════════════════════════════════════════════════════════════════════════════

def _fgsm_perturb(
    model        : AdversarialCausalDecoder,
    tokens       : torch.Tensor,
    subject_idx  : torch.Tensor,
    key_pad_mask : torch.Tensor,
    labels       : torch.Tensor,
    criterion    : nn.Module,
    epsilon      : float,
) -> torch.Tensor:
    """
    Fast Gradient Sign Method perturbation of the input token tensor.

    Computes ∇_{tokens} L_word in a separate forward-backward pass, then
    returns tokens + ε · sign(∇).  The returned tensor is detached so the
    main training step's gradient graph is unaffected.
    """
    tokens_adv = tokens.clone().detach().requires_grad_(True)

    logits_adv, _ = model(tokens_adv, subject_idx, key_pad_mask, alpha=0.0)
    B, L, V = logits_adv.shape
    lf       = logits_adv.view(B * L, V)
    ll       = labels.view(B * L)
    active   = ll != 0
    if active.sum() == 0:
        return tokens.detach()

    loss_adv = criterion(lf[active], ll[active])
    loss_adv.backward()

    with torch.no_grad():
        perturbed = tokens + epsilon * tokens_adv.grad.sign()

    return perturbed.detach()


def _train_epoch_adv(
    model        : AdversarialCausalDecoder,
    loader       : DataLoader,
    optimizer    : optim.Optimizer,
    criterion_word : nn.Module,
    criterion_disc : nn.Module,
    device       : str,
    alpha        : float,        # current λ
    clip         : float,
    use_fgsm     : bool,
    fgsm_epsilon : float,
) -> Tuple[float, float, float]:
    """
    One training epoch.

    Returns
    -------
    loss_word_mean, loss_disc_mean, disc_acc
    """
    model.train()
    total_lw, total_ld, total_disc_correct, total_disc_n = 0., 0., 0, 0
    n_batches = 0

    for batch in loader:
        tokens      = batch['tokens'].to(device)         # (B,L,F,T)
        labels      = batch['labels'].to(device)         # (B,L)
        subject_idx = batch['subject_idx'].to(device)    # (B,)
        key_pad     = batch['key_pad_mask'].to(device)   # (B,L)

        # ── Optional FGSM perturbation ─────────────────────────────────────
        if use_fgsm:
            tokens = _fgsm_perturb(
                model, tokens, subject_idx, key_pad, labels,
                criterion_word, fgsm_epsilon,
            )

        # ── Forward ────────────────────────────────────────────────────────
        word_logits, subj_logits = model(tokens, subject_idx, key_pad, alpha=alpha)

        B, L, V = word_logits.shape
        lf_flat  = word_logits.view(B * L, V)
        ll_flat  = labels.view(B * L)
        active   = ll_flat != 0

        # ── Word classification loss ────────────────────────────────────────
        loss_word = (criterion_word(lf_flat[active], ll_flat[active])
                     if active.sum() > 0 else torch.tensor(0., device=device))

        # ── Subject discriminator loss ──────────────────────────────────────
        # GRL already handles the gradient sign flip for the encoder;
        # criterion_disc trains the discriminator head directly.
        loss_disc = criterion_disc(subj_logits, subject_idx)

        # Combined loss (GRL makes encoder gradient from loss_disc negative)
        loss = loss_word + alpha * loss_disc

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
        optimizer.step()

        # ── Tracking ───────────────────────────────────────────────────────
        total_lw += loss_word.item()
        total_ld += loss_disc.item()
        pred_subj = subj_logits.argmax(dim=1)
        total_disc_correct += (pred_subj == subject_idx).sum().item()
        total_disc_n       += len(subject_idx)
        n_batches          += 1

    lw_mean   = total_lw / max(n_batches, 1)
    ld_mean   = total_ld / max(n_batches, 1)
    disc_acc  = total_disc_correct / max(total_disc_n, 1)
    return lw_mean, ld_mean, disc_acc


@torch.no_grad()
def _evaluate_adv(
    model      : AdversarialCausalDecoder,
    loader     : DataLoader,
    device     : str,
    vocab_size : int,
) -> Tuple[float, float, float, List[int], List[int], np.ndarray, float]:
    """
    Returns
    -------
    top1, top5, macro_f1, y_true, y_pred, logits_all, disc_acc
    """
    model.eval()
    all_true, all_pred, all_logits = [], [], []
    disc_correct, disc_n = 0, 0

    for batch in loader:
        tokens      = batch['tokens'].to(device)
        labels      = batch['labels'].to(device)
        subject_idx = batch['subject_idx'].to(device)
        key_pad     = batch['key_pad_mask'].to(device)

        word_logits, subj_logits = model(tokens, subject_idx, key_pad, alpha=0.0)

        B, L, V  = word_logits.shape
        lf_flat  = word_logits.view(B * L, V)
        ll_flat  = labels.view(B * L)
        active   = ll_flat != 0

        if active.sum() > 0:
            lf_act = lf_flat[active]
            ll_act = ll_flat[active]
            pred   = lf_act.argmax(dim=1)
            all_true.extend(ll_act.cpu().tolist())
            all_pred.extend(pred.cpu().tolist())
            all_logits.append(lf_act.cpu().numpy())

        disc_correct += (subj_logits.argmax(1) == subject_idx).sum().item()
        disc_n       += len(subject_idx)

    disc_acc = disc_correct / max(disc_n, 1)

    if not all_true:
        empty = np.zeros((0, vocab_size))
        return 0., 0., 0., [], [], empty, disc_acc

    logits_np = np.concatenate(all_logits, axis=0)
    y_true_np = np.array(all_true)
    y_pred_np = np.array(all_pred)

    top1 = (y_pred_np == y_true_np).mean()
    k    = min(5, vocab_size)
    top5 = np.mean([y_true_np[i] in np.argsort(logits_np[i])[::-1][:k]
                    for i in range(len(y_true_np))])
    f1   = f1_score(all_true, all_pred, average='macro', zero_division=0)

    return top1, top5, f1, all_true, all_pred, logits_np, disc_acc


# ═════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ═════════════════════════════════════════════════════════════════════════════

class AdversarialDecoder:
    """
    End-to-end adversarial word decoder with GroupKFold CV.

    Trains the DANN model, tracks subject discriminator accuracy per epoch
    (the key diagnostic for subject invariance), and exposes comparison
    plots against a non-adversarial baseline.

    Parameters
    ----------
    pooler  : fitted MultiSubjectWordPooler (after build_dataset())
    config  : AdversarialConfig
    verbose : int

    Usage
    -----
        from adversarial_word_decoder import AdversarialConfig, AdversarialDecoder

        cfg     = AdversarialConfig(d_model=64, n_layers=2, lambda_adv=1.0)
        decoder = AdversarialDecoder(pooler, config=cfg)
        results = decoder.run_cv()
        decoder.plot_results(results)
        decoder.plot_training_dynamics(results)

        # Compare against vanilla TransformerDecoder:
        from transformer_word_decoder import TransformerConfig, TransformerDecoder
        base_cfg     = TransformerConfig(d_model=64, n_layers=2)
        base_decoder = TransformerDecoder(pooler, config=base_cfg)
        base_results = base_decoder.run_cv()
        decoder.plot_results(results, baseline_results=base_results)

        # Sweep lambda to find the best invariance–accuracy trade-off:
        sweep_df = decoder.lambda_sweep(
            lambdas=[0.0, 0.25, 0.5, 1.0, 2.0]
        )
        decoder.plot_lambda_sweep(sweep_df)
    """

    def __init__(
        self,
        pooler,
        config  : Optional[AdversarialConfig] = None,
        verbose : int = 1,
    ):
        if not pooler.all_segments:
            raise RuntimeError("Call pooler.build_dataset() before AdversarialDecoder.")

        self.pooler     = pooler
        self.config     = config or AdversarialConfig()
        self.verbose    = verbose
        self.vocab      = pooler.vocab
        self.word2idx   = pooler.word2idx
        self.idx2word   = pooler.idx2word
        self.n_features = pooler.n_features

        all_sids           = sorted(pooler._subject_segments.keys())
        self.subject2idx   = {sid: i for i, sid in enumerate(all_sids)}
        self.n_subjects    = len(all_sids)

        self.sentences: List[Sentence] = []
        self._build_sentences()

        self._log(f"\n✓ AdversarialDecoder ready")
        self._log(f"  Config     : {self.config.label}")
        self._log(f"  Subjects   : {self.n_subjects}  "
                  f"(disc chance = {1/self.n_subjects*100:.1f}%)")
        self._log(f"  Sentences  : {len(self.sentences)}")
        self._log(f"  n_features : {self.n_features}")
        self._log(f"  Params (est.): {self._estimate_params():,}")

    # ─────────────────────────────────────────────────────────────────────────
    # SENTENCE BUILDING
    # ─────────────────────────────────────────────────────────────────────────

    def _build_sentences(self):
        self._log("\n  Building sentences …")
        by_subject = defaultdict(list)
        for seg in self.pooler.all_segments:
            by_subject[seg.subject_id].append(seg)

        sent_id = 0
        for sid, segs in sorted(by_subject.items()):
            sents = group_into_sentences(
                segments      = segs,
                word2idx      = self.word2idx,
                subject_idx   = self.subject2idx[sid],
                max_frames    = self.pooler.config.max_seq_length,
                n_features    = self.n_features,
                sentence_gap  = self.config.sentence_gap_sec,
                max_sent_len  = self.config.max_sentence_len,
                start_id      = sent_id,
            )
            self.sentences.extend(sents)
            sent_id += len(sents)
            self._log(f"    sub-{sid} → {len(sents)} sentences  "
                      f"({sum(len(s.word_labels) for s in sents)} words)")

        lengths = [len(s.word_labels) for s in self.sentences]
        self._log(f"  Total: {len(self.sentences)} sentences  "
                  f"mean-len={np.mean(lengths):.1f}")

    # ─────────────────────────────────────────────────────────────────────────
    # CROSS-VALIDATION
    # ─────────────────────────────────────────────────────────────────────────

    def run_cv(self) -> AdversarialResults:
        """
        GroupKFold CV with leave-subject-out splits.
        Tracks per-epoch subject discriminator accuracy in each fold.

        Returns
        -------
        AdversarialResults
        """
        self._log("\n" + "═" * 64)
        self._log("ADVERSARIAL DECODER — GroupKFold CV")
        self._log("═" * 64)
        self._log(f"  Config : {self.config.label}")

        vocab_size    = len(self.vocab)
        chance        = 1.0 / vocab_size
        disc_chance   = 1.0 / self.n_subjects
        cfg           = self.config

        sent_subjects = np.array([s.subject_idx for s in self.sentences])
        n_unique      = len(np.unique(sent_subjects))
        n_splits      = min(cfg.n_cv_folds, n_unique)
        if n_splits < cfg.n_cv_folds:
            self._log(f"  ⚠  n_cv_folds reduced to {n_splits}")
        self._log(f"  Disc chance level : {disc_chance*100:.1f}%")

        gkf = GroupKFold(n_splits=n_splits)

        fold_f1s, fold_accs, fold_top5s = [], [], []
        fold_disc_accs, fold_disc_epochs = [], []
        all_true, all_pred               = [], []

        for fold_idx, (tr_idx, va_idx) in enumerate(
            gkf.split(sent_subjects, sent_subjects, groups=sent_subjects),
            start=1,
        ):
            val_subj = np.unique(sent_subjects[va_idx])
            self._log(f"\n  Fold {fold_idx}/{n_splits}  val={list(val_subj)}")

            train_sents = [self.sentences[i] for i in tr_idx]
            val_sents   = [self.sentences[i] for i in va_idx]

            # ── Class weights (word) ──────────────────────────────────────────
            train_labels = [lbl for s in train_sents for lbl in s.word_labels]
            weight_tensor = None
            if cfg.use_class_weights and len(set(train_labels)) > 1:
                classes       = np.unique(train_labels)
                cw            = compute_class_weight(
                    'balanced', classes=classes, y=np.array(train_labels)
                )
                weight_tensor = torch.zeros(vocab_size, dtype=torch.float32)
                weight_tensor[classes] = torch.tensor(cw, dtype=torch.float32)
                weight_tensor = weight_tensor.to(cfg.device)

            criterion_word = nn.CrossEntropyLoss(
                weight=weight_tensor, ignore_index=0,
                label_smoothing=cfg.label_smoothing,
            )
            criterion_disc = nn.CrossEntropyLoss()  # unweighted, all subjects

            # ── DataLoaders ────────────────────────────────────────────────────
            train_loader = DataLoader(
                SentenceDataset(train_sents), batch_size=cfg.batch_size,
                shuffle=True, collate_fn=collate_sentences, num_workers=0,
            )
            val_loader = DataLoader(
                SentenceDataset(val_sents), batch_size=cfg.batch_size,
                shuffle=False, collate_fn=collate_sentences, num_workers=0,
            )

            # ── Model + optimiser ──────────────────────────────────────────────
            model = AdversarialCausalDecoder(
                n_features = self.n_features,
                vocab_size = vocab_size,
                n_subjects = self.n_subjects,
                config     = cfg,
            ).to(cfg.device)

            optimizer   = optim.AdamW(
                model.parameters(),
                lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
            )
            total_steps = cfg.num_epochs * max(len(train_loader), 1)
            scheduler   = _get_scheduler(optimizer, cfg, total_steps)

            # ── Training ───────────────────────────────────────────────────────
            best_f1, best_state = 0.0, None
            epoch_disc_accs     = []
            epoch_log_indices   = []

            for epoch in range(1, cfg.num_epochs + 1):
                alpha = _compute_lambda(
                    epoch, cfg.num_epochs,
                    cfg.lambda_adv, cfg.lambda_gamma, cfg.lambda_schedule,
                )

                lw, ld, train_disc_acc = _train_epoch_adv(
                    model, train_loader, optimizer,
                    criterion_word, criterion_disc,
                    cfg.device, alpha, cfg.gradient_clip,
                    cfg.use_fgsm, cfg.fgsm_epsilon,
                )

                if isinstance(scheduler, optim.lr_scheduler.LambdaLR):
                    scheduler.step()

                if epoch % 5 == 0 or epoch == cfg.num_epochs:
                    if not isinstance(scheduler, optim.lr_scheduler.LambdaLR):
                        scheduler.step()

                    t1, t5, f1, _, _, _, val_disc_acc = _evaluate_adv(
                        model, val_loader, cfg.device, vocab_size
                    )
                    epoch_disc_accs.append(val_disc_acc)
                    epoch_log_indices.append(epoch)

                    self._log(
                        f"    ep{epoch:02d}  λ={alpha:.3f}  "
                        f"Lw={lw:.4f}  Ld={ld:.4f}  "
                        f"word-acc={t1*100:.1f}%  F1={f1*100:.1f}%  "
                        f"disc-acc={val_disc_acc*100:.1f}%"
                        f"  (chance={disc_chance*100:.1f}%)"
                    )
                    if f1 > best_f1:
                        best_f1    = f1
                        best_state = {k: v.cpu().clone()
                                      for k, v in model.state_dict().items()}

            # ── Final evaluation ───────────────────────────────────────────────
            if best_state:
                model.load_state_dict(
                    {k: v.to(cfg.device) for k, v in best_state.items()}
                )

            top1, top5, macro_f1, ft, fp, _, final_disc_acc = _evaluate_adv(
                model, val_loader, cfg.device, vocab_size
            )

            fold_f1s.append(macro_f1)
            fold_accs.append(top1)
            fold_top5s.append(top5)
            fold_disc_accs.append(epoch_disc_accs)
            fold_disc_epochs.append(epoch_log_indices)
            all_true.extend(ft)
            all_pred.extend(fp)

            self._log(
                f"  → Fold {fold_idx}  "
                f"acc={top1*100:.2f}%  macro-F1={macro_f1*100:.2f}%  "
                f"top-5={top5*100:.2f}%  "
                f"disc-acc={final_disc_acc*100:.2f}%  "
                f"(chance={disc_chance*100:.1f}%)"
            )

        # Mean final discriminator accuracy across folds
        subject_inv = float(np.mean([accs[-1] for accs in fold_disc_accs if accs]))

        results = AdversarialResults(
            fold_f1s               = fold_f1s,
            fold_accs              = fold_accs,
            fold_top5s             = fold_top5s,
            y_true                 = all_true,
            y_pred                 = all_pred,
            idx2word               = self.idx2word,
            fold_disc_accs         = fold_disc_accs,
            fold_disc_epochs       = fold_disc_epochs,
            subject_invariance_score = subject_inv,
            n_subjects             = self.n_subjects,
            config                 = cfg,
        )
        results.summary(chance)
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # LAMBDA SWEEP
    # ─────────────────────────────────────────────────────────────────────────

    def lambda_sweep(
        self,
        lambdas : Optional[List[float]] = None,
    ) -> pd.DataFrame:
        """
        Train the adversarial model at multiple lambda_adv values and record
        both word-decoding macro-F1 and final subject-discriminator accuracy.

        This reveals the invariance–accuracy trade-off curve: λ=0 is the
        non-adversarial baseline; increasing λ should push discriminator
        accuracy toward chance at the (possible) cost of word F1.

        Parameters
        ----------
        lambdas : list of float — lambda_adv values to sweep.
                  Defaults to [0.0, 0.25, 0.5, 1.0, 1.5, 2.0].

        Returns
        -------
        pd.DataFrame with columns:
            lambda_adv, macro_f1_mean, macro_f1_std,
            acc_mean, top5_mean, disc_acc_final, disc_chance
        """
        lambdas = lambdas or [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
        disc_chance = 1.0 / self.n_subjects

        print(f"\n{'═'*64}")
        print(f"  LAMBDA SWEEP  ({len(lambdas)} values)")
        print(f"  Disc chance level: {disc_chance*100:.1f}%")
        print(f"{'═'*64}")

        rows = []
        for lam in lambdas:
            print(f"\n  λ={lam:.2f} …")
            cfg_sweep = AdversarialConfig(
                **{k: v for k, v in self.config.__dict__.items()
                   if k != 'lambda_adv'},
                lambda_adv=lam,
            )
            dec = AdversarialDecoder(self.pooler, config=cfg_sweep, verbose=0)
            res = dec.run_cv()
            rows.append({
                'lambda_adv'     : lam,
                'macro_f1_mean'  : res.macro_f1_mean * 100,
                'macro_f1_std'   : res.macro_f1_std  * 100,
                'acc_mean'       : res.acc_mean       * 100,
                'top5_mean'      : res.top5_mean      * 100,
                'disc_acc_final' : res.subject_invariance_score * 100,
                'disc_chance'    : disc_chance * 100,
            })
            print(f"    macro-F1={res.macro_f1_mean*100:.2f}%  "
                  f"disc-acc={res.subject_invariance_score*100:.2f}%  "
                  f"(chance={disc_chance*100:.1f}%)")

        df = pd.DataFrame(rows)
        print(f"\n  Best macro-F1 at λ={df.loc[df.macro_f1_mean.idxmax(),'lambda_adv']:.2f}")
        print(f"  Most invariant  at λ={df.loc[(df.disc_acc_final-df.disc_chance).abs().idxmin(),'lambda_adv']:.2f}")
        return df

    # ─────────────────────────────────────────────────────────────────────────
    # VISUALISATION
    # ─────────────────────────────────────────────────────────────────────────

    def plot_results(
        self,
        results          : AdversarialResults,
        baseline_results = None,    # optional TransformerResults for comparison
        save_path        : Optional[str] = None,
    ):
        """
        4-panel results figure.

        A — Per-fold macro-F1  (adversarial ± baseline)
        B — Per-fold subject discriminator accuracy vs chance
        C — Macro-F1 summary bar chart
        D — Top-20 best decoded words
        """
        chance      = 1.0 / len(self.vocab)
        disc_chance = 1.0 / self.n_subjects
        folds       = np.arange(1, len(results.fold_f1s) + 1)

        fig = plt.figure(figsize=(20, 10))
        fig.suptitle(
            f"Adversarial Decoder — {self.config.label}\n"
            f"vocab={len(self.vocab)-2}  chance={chance*100:.2f}%  "
            f"n_subjects={self.n_subjects}  disc-chance={disc_chance*100:.1f}%",
            fontsize=11, fontweight='bold',
        )
        gs     = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.35)
        ax_f1  = fig.add_subplot(gs[0, 0])
        ax_disc= fig.add_subplot(gs[0, 1])
        ax_bar = fig.add_subplot(gs[1, 0])
        ax_w   = fig.add_subplot(gs[1, 1])

        # ── Panel A: per-fold word macro-F1 ───────────────────────────────────
        ax_f1.plot(folds, np.array(results.fold_f1s) * 100,
                   'o-', color='darkorange', lw=2, ms=7,
                   label=f'Adversarial  {results.macro_f1_mean*100:.1f}%')
        if baseline_results is not None:
            ax_f1.plot(folds, np.array(baseline_results.fold_f1s) * 100,
                       's--', color='steelblue', lw=1.8, ms=6,
                       label=f'Baseline  {np.mean(baseline_results.fold_f1s)*100:.1f}%')
        ax_f1.axhline(chance * 100, color='grey', ls=':', lw=1.2,
                      label=f'Word chance ({chance*100:.2f}%)')
        ax_f1.set_xlabel('Fold'); ax_f1.set_ylabel('Macro-F1 (%)')
        ax_f1.set_title('Per-fold Word Macro-F1', fontweight='bold')
        ax_f1.legend(fontsize=8); ax_f1.grid(alpha=0.3)
        ax_f1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

        # ── Panel B: subject discriminator accuracy per fold ──────────────────
        for fi, (disc_accs, disc_epochs) in enumerate(
            zip(results.fold_disc_accs, results.fold_disc_epochs), start=1
        ):
            ax_disc.plot(disc_epochs, np.array(disc_accs) * 100,
                         'o-', lw=1.3, ms=4, alpha=0.75,
                         label=f'Fold {fi}')
        ax_disc.axhline(disc_chance * 100, color='crimson', ls='--', lw=1.8,
                        label=f'Disc chance ({disc_chance*100:.1f}%)')
        ax_disc.set_xlabel('Epoch'); ax_disc.set_ylabel('Disc accuracy (%)')
        ax_disc.set_title('Subject Discriminator Accuracy\n'
                          '(→ chance = subject-invariant)',
                          fontweight='bold')
        ax_disc.legend(fontsize=7, ncol=2); ax_disc.grid(alpha=0.3)

        # ── Panel C: summary bar ──────────────────────────────────────────────
        names = ['Adversarial']
        means = [results.macro_f1_mean * 100]
        stds  = [results.macro_f1_std  * 100]
        cols  = ['darkorange']
        if baseline_results is not None:
            bl_f1s = baseline_results.fold_f1s
            names.append('Baseline')
            means.append(np.mean(bl_f1s) * 100)
            stds.append(np.std(bl_f1s)   * 100)
            cols.append('steelblue')

        bars = ax_bar.bar(names, means, yerr=stds, capsize=7,
                          color=cols, edgecolor='black', alpha=0.85)
        ax_bar.axhline(chance * 100, color='grey', ls='--', lw=1.2,
                       label=f'Chance ({chance*100:.2f}%)')
        for bar, m, s in zip(bars, means, stds):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, m + s + 0.2,
                        f'{m:.1f}%', ha='center', fontsize=9, fontweight='bold')
        ax_bar.set_ylabel('Macro-F1 (%)');  ax_bar.set_title('Macro-F1 Summary', fontweight='bold')
        ax_bar.legend(fontsize=8); ax_bar.grid(alpha=0.3, axis='y')

        # ── Panel D: top-20 best decoded words ────────────────────────────────
        pw     = results.per_word_f1()
        n_show = min(20, len(pw))
        best   = pw.head(n_show)
        norm   = plt.Normalize(vmin=0, vmax=max(pw.values) or 1)
        cmap   = plt.cm.RdYlGn
        ax_w.barh(
            best.index[::-1], best.values[::-1] * 100,
            color=[cmap(norm(v)) for v in best.values[::-1]],
            edgecolor='white', lw=0.4,
        )
        ax_w.axvline(chance * 100, color='crimson', ls='--', lw=1.4,
                     label=f'Chance ({chance*100:.2f}%)')
        for i, (w, v) in enumerate(zip(best.index[::-1], best.values[::-1])):
            ax_w.text(v * 100 + 0.3, i, f'{v*100:.1f}%', va='center', fontsize=8)
        ax_w.set_xlabel('F1 (%)'); ax_w.set_title('Top-20 best decoded words', fontweight='bold')
        ax_w.legend(fontsize=8); ax_w.grid(alpha=0.3, axis='x')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Results saved → {save_path}")
        plt.show()

    def plot_training_dynamics(
        self,
        results   : AdversarialResults,
        save_path : Optional[str] = None,
    ):
        """
        3-panel training dynamics figure.

        A — Subject discriminator accuracy across epochs, all folds overlaid.
            A horizontal line marks the chance level.  Convergence toward
            chance is the key indicator that adversarial training worked.

        B — Mean ± SD discriminator accuracy vs epoch (across folds).
            Cleaner view of the population trend.

        C — λ schedule across epochs (for the default DANN schedule).
            Illustrates when adversarial pressure starts ramping up.
        """
        disc_chance = 1.0 / self.n_subjects
        cfg         = self.config

        # Reconstruct λ schedule
        epochs   = np.arange(1, cfg.num_epochs + 1)
        lambdas  = [_compute_lambda(e, cfg.num_epochs, cfg.lambda_adv,
                                    cfg.lambda_gamma, cfg.lambda_schedule)
                    for e in epochs]

        fig, axes = plt.subplots(1, 3, figsize=(19, 5))
        fig.suptitle(
            f"Adversarial Training Dynamics  —  {self.config.label}",
            fontsize=12, fontweight='bold',
        )

        # Panel A — individual fold trajectories
        ax = axes[0]
        for fi, (disc_accs, disc_eps) in enumerate(
            zip(results.fold_disc_accs, results.fold_disc_epochs), start=1
        ):
            ax.plot(disc_eps, np.array(disc_accs) * 100,
                    'o-', lw=1.4, ms=5, alpha=0.7, label=f'Fold {fi}')
        ax.axhline(disc_chance * 100, color='crimson', ls='--', lw=2,
                   label=f'Chance ({disc_chance*100:.1f}%)')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Disc accuracy (%)')
        ax.set_title('Discriminator accuracy (per fold)', fontweight='bold')
        ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)

        # Panel B — mean ± SD across folds
        ax = axes[1]
        all_epochs = sorted(set(ep for eps in results.fold_disc_epochs for ep in eps))
        means_by_ep, stds_by_ep = [], []
        for ep in all_epochs:
            vals = [
                accs[eps.index(ep)]
                for accs, eps in zip(results.fold_disc_accs, results.fold_disc_epochs)
                if ep in eps
            ]
            means_by_ep.append(np.mean(vals) * 100)
            stds_by_ep.append(np.std(vals)   * 100)

        ax.errorbar(all_epochs, means_by_ep, yerr=stds_by_ep,
                    fmt='o-', color='darkorange', lw=2, ms=6, capsize=5,
                    label='Mean ± SD across folds')
        ax.axhline(disc_chance * 100, color='crimson', ls='--', lw=2,
                   label=f'Chance ({disc_chance*100:.1f}%)')

        final_mean = means_by_ep[-1] if means_by_ep else 0
        gap = final_mean - disc_chance * 100
        ax.text(0.98, 0.97,
                f"Final disc acc: {final_mean:.1f}%\n"
                f"Gap vs chance: {gap:+.1f}pp",
                transform=ax.transAxes, ha='right', va='top', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))
        ax.set_xlabel('Epoch'); ax.set_ylabel('Disc accuracy (%)')
        ax.set_title('Discriminator accuracy (mean ± SD)', fontweight='bold')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

        # Panel C — λ schedule
        ax = axes[2]
        ax.plot(epochs, lambdas, color='mediumseagreen', lw=2.5,
                label='λ(epoch) — DANN schedule' if cfg.lambda_schedule
                else 'λ (fixed)')
        ax.axhline(cfg.lambda_adv, color='grey', ls=':', lw=1.2,
                   label=f'λ_max = {cfg.lambda_adv}')
        ax.set_xlabel('Epoch'); ax.set_ylabel('λ (gradient reversal weight)')
        ax.set_title('Lambda schedule', fontweight='bold')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Training dynamics saved → {save_path}")
        plt.show()

    def plot_lambda_sweep(
        self,
        sweep_df  : pd.DataFrame,
        save_path : Optional[str] = None,
    ):
        """
        2-panel lambda sweep figure.

        A — Macro-F1 vs λ (find the best accuracy)
        B — Discriminator accuracy vs λ (find the most invariant model)

        The ideal λ is where macro-F1 is still competitive while disc-acc
        has converged toward chance — the Pareto front of the trade-off.
        """
        disc_chance = float(sweep_df['disc_chance'].iloc[0])

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Lambda sweep — Invariance vs Accuracy trade-off',
                     fontsize=13, fontweight='bold')

        # Panel A: word macro-F1
        ax = axes[0]
        ax.errorbar(sweep_df.lambda_adv, sweep_df.macro_f1_mean,
                    yerr=sweep_df.macro_f1_std,
                    fmt='o-', color='darkorange', lw=2, ms=7, capsize=5,
                    label='Macro-F1 ± SD')
        best_row = sweep_df.loc[sweep_df.macro_f1_mean.idxmax()]
        ax.axvline(best_row.lambda_adv, color='darkorange', ls=':', lw=1.5,
                   label=f'Best λ={best_row.lambda_adv:.2f}  ({best_row.macro_f1_mean:.1f}%)')
        ax.set_xlabel('λ (gradient reversal weight)')
        ax.set_ylabel('Macro-F1 (%)')
        ax.set_title('Word decoding accuracy vs λ', fontweight='bold')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

        # Panel B: discriminator accuracy
        ax = axes[1]
        ax.plot(sweep_df.lambda_adv, sweep_df.disc_acc_final,
                'o-', color='mediumpurple', lw=2, ms=7, label='Disc acc (final epoch)')
        ax.axhline(disc_chance, color='crimson', ls='--', lw=2,
                   label=f'Disc chance ({disc_chance*100:.1f}%)')
        most_inv = sweep_df.loc[(sweep_df.disc_acc_final - disc_chance).abs().idxmin()]
        ax.axvline(most_inv.lambda_adv, color='mediumpurple', ls=':', lw=1.5,
                   label=f'Most invariant λ={most_inv.lambda_adv:.2f}')
        ax.set_xlabel('λ (gradient reversal weight)')
        ax.set_ylabel('Discriminator accuracy (%)')
        ax.set_title('Subject discriminator accuracy vs λ\n'
                     '(lower = more subject-invariant)',
                     fontweight='bold')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Lambda sweep saved → {save_path}")
        plt.show()

    # ─────────────────────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────────────────────

    def _estimate_params(self) -> int:
        model = AdversarialCausalDecoder(
            n_features = self.n_features,
            vocab_size = len(self.vocab),
            n_subjects = self.n_subjects,
            config     = self.config,
        )
        return model.count_parameters()

    def _log(self, msg: str):
        if self.verbose >= 1:
            print(msg)


# ═════════════════════════════════════════════════════════════════════════════
# CONVENIENCE PRESETS
# ═════════════════════════════════════════════════════════════════════════════

def preset_dann_small() -> AdversarialConfig:
    """Small DANN: fast iteration, ~130K params."""
    return AdversarialConfig(
        d_model=64, n_layers=2, n_heads=4,
        word_encoder='conv', lambda_adv=1.0,
        lambda_schedule=True, num_epochs=25,
    )

def preset_dann_medium() -> AdversarialConfig:
    """Medium DANN: deeper model, stronger adversarial pressure."""
    return AdversarialConfig(
        d_model=128, n_layers=3, n_heads=4,
        word_encoder='gru', lambda_adv=1.5,
        lambda_schedule=True, num_epochs=35,
        disc_hidden_dim=128,
    )

def preset_dann_fgsm() -> AdversarialConfig:
    """DANN + FGSM: subject invariance + input robustness."""
    return AdversarialConfig(
        d_model=64, n_layers=2, n_heads=4,
        word_encoder='conv', lambda_adv=1.0,
        use_fgsm=True, fgsm_epsilon=0.01,
        num_epochs=25,
    )

def preset_dann_fixed_lambda() -> AdversarialConfig:
    """Fixed λ (no schedule): useful for ablating the schedule effect."""
    return AdversarialConfig(
        d_model=64, n_layers=2, n_heads=4,
        word_encoder='conv', lambda_adv=1.0,
        lambda_schedule=False, num_epochs=25,
    )
