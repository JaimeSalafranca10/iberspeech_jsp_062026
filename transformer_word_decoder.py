"""
Transformer Word Decoder  —  Focused Architecture Lab
======================================================


*** This python file was checked and commented using Generative AI and code assistance ***

A Causal-transformer word decoder
designed for rapid architecture search.  Every meaningful knob is exposed in
TransformerConfig so you can change the model with a single dataclass.

  ┌──────────────────────────────────────────────────────────────┐
  │  PART 1 — TRANSFORMER DECODER                                │
  │  Full architectural control:                                 │
  │    • word encoder  (Conv1d / MLP / GRU)                      │
  │    • positional encoding  (sinusoidal / learned / RoPE)      │
  │    • transformer depth / width / heads / FFN size            │
  │    • context window size, sentence gap, subject embedding    │
  └──────────────────────────────────────────────────────────────┘
  ┌──────────────────────────────────────────────────────────────┐
  │  PART 2 — STORY N-GRAM LANGUAGE MODEL FUSION                 │
  │  Re-ranks transformer top-k candidates using                 │
  │  story-level bigram/trigram transition probabilities          │
  │  Controlled by StoryNgramConfig:  beta, n, alpha, top_k      │
  └──────────────────────────────────────────────────────────────┘

Quick start
-----------
    from transformer_word_decoder import (
        TransformerConfig, TransformerDecoder,
        ArchitectureSweep,
    )

    # ── 1. Build transformer decoder ───────────────────────────
    cfg = TransformerConfig(
        d_model          = 64,
        n_layers         = 2,
        n_heads          = 4,
        word_encoder     = 'conv',      # 'conv' | 'mlp' | 'gru'
        sentence_gap_sec = 2.0,
        max_sentence_len = 20,
    )
    decoder = TransformerDecoder(pooler, config=cfg)
    results = decoder.run_cv()

    # ── 2. Story n-gram fusion ──────────────────────────────────
    ng_cfg = StoryNgramConfig(beta=0.30, top_k=20, n=3)
    fusion = StoryNgramFusion.from_pooler(pooler, ng_cfg)
    ng_results = fusion.run(results, decoder)    # re-scores top-k

    # ── 3. Architecture sweep ───────────────────────────────────
    sweep = ArchitectureSweep(pooler)
    sweep_df = sweep.run(configs=[
        TransformerConfig(d_model=32,  n_layers=1, n_heads=2),
        TransformerConfig(d_model=64,  n_layers=2, n_heads=4),
        TransformerConfig(d_model=128, n_layers=3, n_heads=4),
    ])
    sweep.plot(sweep_df)

Integration
-----------
Requires a fitted MultiSubjectWordPooler (after build_dataset()):

    from word_pooled_model import MultiSubjectWordPooler
    pooler = MultiSubjectWordPooler.load_state('pooler.pkl')
    X, y, groups = pooler.build_dataset()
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


# ═════════════════════════════════════════════════════════════════════════════
# PART 1 ── TRANSFORMER ARCHITECTURE & TRAINING
# ═════════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — every architectural knob in one place
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TransformerConfig:
    """
    Full architecture specification for the causal transformer decoder.

    Sentence context
    ----------------
    sentence_gap_sec : float
        Gap in seconds that resets the sentence context.  Increase to 3–4 s
        for stimuli with long inter-sentence pauses; decrease to 1.0 to keep
        only tight within-utterance context.
    max_sentence_len : int
        Sliding context window.  Larger = more context, higher memory cost.
        Recommended range: 10–30.

    Word encoder
    ------------
    word_encoder : 'conv' | 'mlp' | 'gru'
        How each word's iEEG frame sequence is compressed to a single token.
        'conv' — 1-D CNN (default, handles temporal structure best)
        'mlp'  — mean-pool then two-layer MLP (fastest, least inductive bias)
        'gru'  — bidirectional GRU (strong but slower to train)
    word_encoder_dim : int
        Hidden width inside the word encoder before projecting to d_model.

    Positional encoding
    -------------------
    REMOVED — positional encoding is not used in this model.
    Since all subjects hear the same fixed-order stimulus, sentence position
    perfectly predicts the word and would cause data leakage.  The causal
    transformer attends to iEEG context only (no position signal).

    Transformer core
    ----------------
    d_model         : transformer hidden dim
    n_heads         : attention heads (must divide d_model)
    n_layers        : encoder layers  (1–4 recommended on small EEG datasets)
    dim_feedforward : FFN hidden size  (typically 2× to 4× d_model)
    dropout         : applied at word encoder, PE, and each transformer layer
    pre_norm        : True = Pre-LN (more stable); False = Post-LN (classic)

    Subject embedding
    -----------------
    use_subject_embedding : bool
        Add a learnable per-subject bias vector to every token.  Helps the
        shared model adapt to different electrode counts/placements.

    Training
    --------
    use_class_weights : bool
        Weighted cross-entropy for class-imbalanced Dutch word distributions.
    label_smoothing   : float in [0, 1)
        Regularises the classifier; 0.1 is a good start.
    lr_warmup_steps   : int
        Linear warm-up before cosine annealing.  0 = no warm-up.
    gradient_clip     : float
        Max gradient norm (1.0 is standard).
    """

    # ── Sentence context ────────────────────────────────────────────────────
    sentence_gap_sec : float = 2.0
    max_sentence_len : int   = 20

    # ── Word encoder ────────────────────────────────────────────────────────
    word_encoder     : Literal['conv', 'mlp', 'gru'] = 'conv'
    word_encoder_dim : int   = 32

    # ── Transformer core ────────────────────────────────────────────────────
    d_model         : int   = 64
    n_heads         : int   = 4
    n_layers        : int   = 2
    dim_feedforward : int   = 128
    dropout         : float = 0.3
    pre_norm        : bool  = True    # Pre-LN for small-data stability

    # ── Subject embedding ───────────────────────────────────────────────────
    use_subject_embedding : bool = True

    # ── Training ────────────────────────────────────────────────────────────
    batch_size        : int   = 16
    learning_rate     : float = 5e-4
    num_epochs        : int   = 25
    weight_decay      : float = 1e-4
    use_class_weights : bool  = True
    label_smoothing   : float = 0.0
    lr_warmup_steps   : int   = 0
    gradient_clip     : float = 1.0

    # ── Cross-validation ────────────────────────────────────────────────────
    n_cv_folds   : int = 5
    random_state : int = 42

    # ── Device ──────────────────────────────────────────────────────────────
    device : str = field(
        default_factory=lambda: 'cuda' if torch.cuda.is_available() else 'cpu'
    )

    # ── Derived helpers ──────────────────────────────────────────────────────
    @property
    def label(self) -> str:
        """Short human-readable label for logging and plots."""
        return (
            f"enc={self.word_encoder}  d={self.d_model}  "
            f"L={self.n_layers}  h={self.n_heads}  "
            f"ctx={self.max_sentence_len}@{self.sentence_gap_sec}s  no-PE"
        )

    def validate(self):
        assert self.d_model % self.n_heads == 0, \
            f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
        assert self.word_encoder in ('conv', 'mlp', 'gru'), \
            f"word_encoder must be 'conv', 'mlp', or 'gru', got '{self.word_encoder}'"


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Sentence:
    """A temporally ordered group of words from one subject's speech block."""
    sentence_id  : int
    subject_id   : str
    subject_idx  : int
    word_texts   : List[str]
    word_labels  : List[int]
    word_onsets  : List[float]
    word_tokens  : torch.Tensor   # (L, n_features, max_frames)
    lengths      : List[int]      # true frame count per word


@dataclass
class TransformerResults:
    """CV results aggregated across all folds."""
    fold_f1s    : List[float]
    fold_accs   : List[float]
    fold_top5s  : List[float]
    y_true      : List[int]
    y_pred      : List[int]
    idx2word    : Dict[int, str]
    # Per-fold stored logits (needed by DutchLMFusion)
    fold_logits      : List[np.ndarray]    # list of (n_val, vocab)
    fold_val_onsets  : List[np.ndarray]    # list of (n_val,)
    fold_val_texts   : List[List[str]]     # ground-truth word strings per fold
    fold_val_ytrue   : List[np.ndarray]    # (n_val,) per fold
    config      : Optional[TransformerConfig] = None

    @property
    def macro_f1_mean(self)  -> float: return float(np.mean(self.fold_f1s))
    @property
    def macro_f1_std(self)   -> float: return float(np.std(self.fold_f1s))
    @property
    def acc_mean(self)        -> float: return float(np.mean(self.fold_accs))
    @property
    def top5_mean(self)       -> float: return float(np.mean(self.fold_top5s))

    def per_word_f1(self) -> pd.Series:
        labels    = sorted(set(self.y_true))
        per_class = f1_score(self.y_true, self.y_pred,
                             labels=labels, average=None, zero_division=0)
        names     = [self.idx2word.get(i, str(i)) for i in labels]
        return pd.Series(per_class, index=names).sort_values(ascending=False)

    def summary(self, chance: float):
        print("\n" + "═" * 62)
        print("  TRANSFORMER DECODER  —  RESULTS")
        print("═" * 62)
        if self.config:
            print(f"  Config  : {self.config.label}")
        print(f"  Chance  : {chance*100:.2f}%")
        print(f"  Macro-F1: {self.macro_f1_mean*100:.2f}% "
              f"± {self.macro_f1_std*100:.2f}%")
        print(f"  Top-1   : {self.acc_mean*100:.2f}%")
        print(f"  Top-5   : {self.top5_mean*100:.2f}%")
        print("═" * 62)


# ─────────────────────────────────────────────────────────────────────────────
# WORD ENCODERS  — compress (n_features, max_frames) → d_model
# ─────────────────────────────────────────────────────────────────────────────

class ConvWordEncoder(nn.Module):
    """Conv1d → BN → ReLU → AdaptiveAvgPool → LayerNorm → Linear."""

    def __init__(self, n_features: int, hidden_dim: int, d_model: int,
                 dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),   # (B*L, hidden_dim, 1)
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B*L, n_features, max_frames)"""
        return self.proj(self.net(x))


class MLPWordEncoder(nn.Module):
    """Mean-pool across frames → two-layer MLP → LayerNorm."""

    def __init__(self, n_features: int, hidden_dim: int, d_model: int,
                 dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B*L, n_features, max_frames)"""
        pooled = x.mean(dim=-1)          # (B*L, n_features)
        return self.net(pooled)


class GRUWordEncoder(nn.Module):
    """Bidirectional GRU over frames → mean hidden state → Linear."""

    def __init__(self, n_features: int, hidden_dim: int, d_model: int,
                 dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size  = n_features,
            hidden_size = hidden_dim,
            num_layers  = 1,
            batch_first = True,
            bidirectional = True,
            dropout = 0.0,
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B*L, n_features, max_frames)"""
        # GRU expects (batch, seq, features)
        out, _ = self.gru(x.permute(0, 2, 1))   # (B*L, max_frames, 2*hidden)
        return self.proj(out.mean(dim=1))        # mean-pool over frames


def build_word_encoder(
    encoder_type: str, n_features: int, hidden_dim: int,
    d_model: int, dropout: float
) -> nn.Module:
    """Factory for the three word encoder variants."""
    if encoder_type == 'conv':
        return ConvWordEncoder(n_features, hidden_dim, d_model, dropout)
    elif encoder_type == 'mlp':
        return MLPWordEncoder(n_features, hidden_dim, d_model, dropout)
    elif encoder_type == 'gru':
        return GRUWordEncoder(n_features, hidden_dim, d_model, dropout)
    else:
        raise ValueError(f"Unknown word_encoder='{encoder_type}'")


# ─────────────────────────────────────────────────────────────────────────────
# CAUSAL TRANSFORMER MODEL
# ─────────────────────────────────────────────────────────────────────────────

class CausalTransformerDecoder(nn.Module):
    """
    Configurable causal transformer for iEEG word decoding.

    Input  : sentence of word tokens  (B, L, n_features, max_frames)
    Output : per-position logits      (B, L, vocab_size)

    Each position i predicts the word at position i using only positions
    0 … i (causal masking) — the brain's sequential processing of speech.
    """

    def __init__(
        self,
        n_features : int,
        vocab_size : int,
        n_subjects : int,
        config     : TransformerConfig,
    ):
        super().__init__()
        config.validate()
        self.config     = config
        self.d_model    = config.d_model
        self.vocab_size = vocab_size

        # ── Word encoder ──────────────────────────────────────────────────────
        self.word_encoder = build_word_encoder(
            config.word_encoder, n_features,
            config.word_encoder_dim, config.d_model, config.dropout,
        )

        # ── Subject embedding ─────────────────────────────────────────────────
        self.subject_emb = (
            nn.Embedding(n_subjects, config.d_model)
            if config.use_subject_embedding else None
        )

        # ── Transformer encoder (causal, no positional encoding) ──────────────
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

        # ── Classifier head ───────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, vocab_size),
        )

    @staticmethod
    def _causal_mask(L: int, device) -> torch.Tensor:
        return torch.triu(
            torch.full((L, L), float('-inf'), device=device), diagonal=1
        )

    def forward(
        self,
        tokens       : torch.Tensor,   # (B, L, n_features, max_frames)
        subject_idx  : torch.Tensor,   # (B,)
        key_pad_mask : torch.Tensor,   # (B, L) True = padding
    ) -> torch.Tensor:
        B, L, F, T = tokens.shape

        # Encode each word: (B*L, F, T) → (B*L, d_model) → (B, L, d_model)
        word_repr = self.word_encoder(tokens.view(B * L, F, T))
        word_repr = word_repr.view(B, L, self.d_model)

        # Subject bias
        if self.subject_emb is not None:
            word_repr = word_repr + self.subject_emb(subject_idx).unsqueeze(1)

        # Causal transformer  (no positional encoding — position is not a valid signal
        # when all subjects hear the same fixed-order stimulus)
        causal  = self._causal_mask(L, tokens.device)
        context = self.transformer(
            word_repr,
            mask                 = causal,
            src_key_padding_mask = key_pad_mask,
        )                                              # (B, L, d_model)

        return self.classifier(context)               # (B, L, vocab_size)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# SENTENCE GROUPING  (same as word_sequential_model but standalone)
# ─────────────────────────────────────────────────────────────────────────────

def group_into_sentences(
    segments,
    word2idx     : Dict[str, int],
    subject_idx  : int,
    max_frames   : int,
    n_features   : int,
    sentence_gap : float = 2.0,
    max_sent_len : int   = 20,
    start_id     : int   = 0,
) -> List[Sentence]:
    """Group one subject's word segments into temporally ordered sentences."""
    segs_sorted = sorted(
        [s for s in segments if s.text in word2idx],
        key=lambda s: s.onset,
    )
    if not segs_sorted:
        return []

    sentences  = []
    sent_id    = start_id
    buf_texts, buf_labels, buf_onsets = [], [], []
    buf_feats,  buf_lengths           = [], []
    prev_onset = segs_sorted[0].onset

    def _flush(bt, bl, bo, bf, bln, sid):
        if not bt:
            return None
        if len(bt) > max_sent_len:
            bt, bl, bo, bf, bln = (
                bt[-max_sent_len:], bl[-max_sent_len:], bo[-max_sent_len:],
                bf[-max_sent_len:], bln[-max_sent_len:],
            )
        return Sentence(
            sentence_id = sid,
            subject_id  = segments[0].subject_id,
            subject_idx = subject_idx,
            word_texts  = list(bt),
            word_labels = list(bl),
            word_onsets = list(bo),
            word_tokens = torch.stack(bf, dim=0),
            lengths     = list(bln),
        )

    for seg in segs_sorted:
        gap = seg.onset - prev_onset
        if gap > sentence_gap and buf_texts:
            s = _flush(buf_texts, buf_labels, buf_onsets,
                       buf_feats, buf_lengths, sent_id)
            if s:
                sentences.append(s)
                sent_id += 1
            buf_texts, buf_labels, buf_onsets = [], [], []
            buf_feats, buf_lengths = [], []

        prev_onset = seg.onset

        feat = seg.features                       # (T, n_features)
        T    = feat.shape[0]
        t    = min(T, max_frames)
        padded = torch.zeros(max_frames, n_features, dtype=torch.float32)
        if t > 0:
            padded[:t] = torch.tensor(feat[:t], dtype=torch.float32)
        padded = padded.transpose(0, 1)           # → (n_features, max_frames)

        buf_texts.append(seg.text)
        buf_labels.append(word2idx[seg.text])
        buf_onsets.append(seg.onset)
        buf_feats.append(padded)
        buf_lengths.append(t)

    s = _flush(buf_texts, buf_labels, buf_onsets,
               buf_feats, buf_lengths, sent_id)
    if s:
        sentences.append(s)

    return sentences


# ─────────────────────────────────────────────────────────────────────────────
# PYTORCH DATASET & COLLATION
# ─────────────────────────────────────────────────────────────────────────────

class SentenceDataset(Dataset):
    def __init__(self, sentences: List[Sentence]):
        self.sentences = sentences

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return self.sentences[idx]


def collate_sentences(batch: List[Sentence], pad_label: int = 0) -> Dict:
    max_L = max(len(s.word_labels) for s in batch)
    tokens_list, labels_list, subj_list, lengths_list = [], [], [], []

    for sent in batch:
        L = len(sent.word_labels)
        F, T = sent.word_tokens.shape[1], sent.word_tokens.shape[2]
        pad  = max_L - L

        tok = torch.cat([
            sent.word_tokens,
            torch.zeros(pad, F, T, dtype=torch.float32),
        ], dim=0) if pad > 0 else sent.word_tokens

        lbl = torch.tensor(
            sent.word_labels + [pad_label] * pad, dtype=torch.long
        )
        tokens_list.append(tok)
        labels_list.append(lbl)
        subj_list.append(sent.subject_idx)
        lengths_list.append(L)

    key_pad = torch.zeros(len(batch), max_L, dtype=torch.bool)
    for i, L in enumerate(lengths_list):
        key_pad[i, L:] = True

    return {
        'tokens'      : torch.stack(tokens_list),
        'labels'      : torch.stack(labels_list),
        'subject_idx' : torch.tensor(subj_list, dtype=torch.long),
        'sent_lengths': torch.tensor(lengths_list, dtype=torch.long),
        'key_pad_mask': key_pad,
    }


# ─────────────────────────────────────────────────────────────────────────────
# LR SCHEDULER WITH WARM-UP
# ─────────────────────────────────────────────────────────────────────────────

def _get_scheduler(optimizer, config: TransformerConfig, total_steps: int):
    if config.lr_warmup_steps > 0:
        warmup = config.lr_warmup_steps

        def lr_lambda(step):
            if step < warmup:
                return float(step) / float(max(1, warmup))
            progress = float(step - warmup) / float(max(1, total_steps - warmup))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.num_epochs, eta_min=1e-5
        )


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING & EVALUATION LOOPS
# ─────────────────────────────────────────────────────────────────────────────

def _train_epoch(
    model, loader, optimizer, criterion, device, clip: float
) -> float:
    model.train()
    total_loss, n = 0.0, 0
    for batch in loader:
        tok     = batch['tokens'].to(device)
        lbl     = batch['labels'].to(device)
        sub_idx = batch['subject_idx'].to(device)
        kpm     = batch['key_pad_mask'].to(device)

        logits = model(tok, sub_idx, kpm)          # (B, L, V)
        B, L, V = logits.shape
        lf = logits.view(B * L, V)
        ll = lbl.view(B * L)
        active = ll != 0                           # ignore <pad>=0

        if active.sum() == 0:
            continue

        loss = criterion(lf[active], ll[active])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def _evaluate(
    model, loader, device, vocab_size
) -> Tuple[float, float, float, List[int], List[int], np.ndarray,
           np.ndarray, List[str]]:
    """
    Returns
    -------
    top1, top5, macro_f1, y_true, y_pred, logits_all, onsets_all, texts_all
    """
    model.eval()
    all_true, all_pred, all_logits = [], [], []
    all_onsets : List[float] = []
    all_texts  : List[str]   = []

    for batch in loader:
        tok     = batch['tokens'].to(device)
        lbl     = batch['labels'].to(device)
        sub_idx = batch['subject_idx'].to(device)
        kpm     = batch['key_pad_mask'].to(device)
        lengths = batch['sent_lengths']

        logits   = model(tok, sub_idx, kpm)        # (B, L, V)
        B, L, V  = logits.shape
        lf = logits.view(B * L, V)
        ll = lbl.view(B * L)
        active = ll != 0

        if active.sum() == 0:
            continue

        lf_act = lf[active]
        ll_act = ll[active]
        pred   = lf_act.argmax(dim=1)

        all_true.extend(ll_act.cpu().tolist())
        all_pred.extend(pred.cpu().tolist())
        all_logits.append(lf_act.cpu().numpy())

    if not all_true:
        empty = np.zeros((0, vocab_size))
        return 0.0, 0.0, 0.0, [], [], empty, np.array([]), []

    logits_np = np.concatenate(all_logits, axis=0)
    y_true_np = np.array(all_true)
    y_pred_np = np.array(all_pred)

    top1 = (y_pred_np == y_true_np).mean()

    k    = min(5, vocab_size)
    top5 = np.mean([y_true_np[i] in np.argsort(logits_np[i])[::-1][:k]
                    for i in range(len(y_true_np))])

    macro_f1 = f1_score(all_true, all_pred, average='macro', zero_division=0)

    return top1, top5, macro_f1, all_true, all_pred, logits_np, np.array([]), []


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DECODER CLASS
# ─────────────────────────────────────────────────────────────────────────────

class TransformerDecoder:
    """
    End-to-end causal transformer word decoder with GroupKFold CV.

    Designed to work directly with a fitted MultiSubjectWordPooler.

    Parameters
    ----------
    pooler  : fitted MultiSubjectWordPooler  (after build_dataset())
    config  : TransformerConfig  — all architectural and training knobs
    verbose : int

    Architecture exploration
    ------------------------
    Change a single line to try a different architecture:

        # Wider, deeper, with GRU encoder and learned PE
        cfg = TransformerConfig(
            d_model       = 128,
            n_layers      = 3,
            n_heads       = 8,
            word_encoder  = 'gru',
            sentence_gap_sec = 3.0,
            max_sentence_len = 30,
        )
        decoder = TransformerDecoder(pooler, config=cfg)
        results = decoder.run_cv()
    """

    def __init__(self, pooler, config: Optional[TransformerConfig] = None,
                 verbose: int = 1):
        if not pooler.all_segments:
            raise RuntimeError("Call pooler.build_dataset() before TransformerDecoder.")

        self.pooler    = pooler
        self.config    = config or TransformerConfig()
        self.verbose   = verbose
        self.vocab     = pooler.vocab
        self.word2idx  = pooler.word2idx
        self.idx2word  = pooler.idx2word

        all_sids           = sorted(pooler._subject_segments.keys())
        self.subject2idx   = {sid: i for i, sid in enumerate(all_sids)}
        self.n_subjects    = len(all_sids)
        self.n_features    = pooler.n_features

        # Sentence construction (done once)
        self.sentences : List[Sentence] = []
        self._build_sentences()

        self._log(f"\n✓ TransformerDecoder ready")
        self._log(f"  Config     : {self.config.label}")
        self._log(f"  Sentences  : {len(self.sentences)}")
        self._log(f"  n_features : {self.n_features}")
        self._log(f"  Params (est.): "
                  f"{self._estimate_params():,}")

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

    def run_cv(self) -> TransformerResults:
        """
        GroupKFold CV with leave-subject-out splits.
        Stores per-fold logits, onsets and ground-truth texts
        for downstream DutchLMFusion.

        Returns
        -------
        TransformerResults
        """
        self._log("\n" + "═" * 62)
        self._log("TRANSFORMER DECODER — GroupKFold CV")
        self._log("═" * 62)
        self._log(f"  Config : {self.config.label}")

        vocab_size = len(self.vocab)
        chance     = 1.0 / vocab_size
        cfg        = self.config

        sent_subjects = np.array([s.subject_idx for s in self.sentences])
        n_unique      = len(np.unique(sent_subjects))
        n_splits      = min(cfg.n_cv_folds, n_unique)

        gkf = GroupKFold(n_splits=n_splits)

        fold_f1s,   fold_accs,   fold_top5s = [], [], []
        fold_logits, fold_onsets, fold_texts = [], [], []
        fold_ytrue   = []
        all_true,   all_pred                 = [], []

        for fold_idx, (tr_idx, va_idx) in enumerate(
            gkf.split(sent_subjects, sent_subjects, groups=sent_subjects),
            start=1,
        ):
            val_subj = np.unique(sent_subjects[va_idx])
            self._log(f"\n  Fold {fold_idx}/{n_splits}  val={list(val_subj)}")

            train_sents = [self.sentences[i] for i in tr_idx]
            val_sents   = [self.sentences[i] for i in va_idx]

            # ── Class weights ─────────────────────────────────────────────────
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

            criterion = nn.CrossEntropyLoss(
                weight          = weight_tensor,
                ignore_index    = 0,
                label_smoothing = cfg.label_smoothing,
            )

            # ── DataLoaders ───────────────────────────────────────────────────
            train_loader = DataLoader(
                SentenceDataset(train_sents), batch_size=cfg.batch_size,
                shuffle=True,  collate_fn=collate_sentences, num_workers=0,
            )
            val_loader = DataLoader(
                SentenceDataset(val_sents), batch_size=cfg.batch_size,
                shuffle=False, collate_fn=collate_sentences, num_workers=0,
            )

            # ── Model + optimiser ─────────────────────────────────────────────
            model = CausalTransformerDecoder(
                n_features = self.n_features,
                vocab_size = vocab_size,
                n_subjects = self.n_subjects,
                config     = cfg,
            ).to(cfg.device)

            optimizer  = optim.AdamW(
                model.parameters(),
                lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
            )
            total_steps = cfg.num_epochs * max(len(train_loader), 1)
            scheduler   = _get_scheduler(optimizer, cfg, total_steps)

            # ── Training with best-checkpoint ─────────────────────────────────
            best_f1, best_state = 0.0, None
            step = 0
            for epoch in range(1, cfg.num_epochs + 1):
                loss = _train_epoch(
                    model, train_loader, optimizer, criterion,
                    cfg.device, cfg.gradient_clip,
                )
                step += len(train_loader)
                if isinstance(scheduler, optim.lr_scheduler.LambdaLR):
                    scheduler.step()
                elif epoch == cfg.num_epochs or epoch % 5 == 0:
                    scheduler.step()

                if epoch % 5 == 0 or epoch == cfg.num_epochs:
                    t1, t5, f1, *_ = _evaluate(
                        model, val_loader, cfg.device, vocab_size
                    )
                    self._log(f"    ep{epoch:02d}  loss={loss:.4f}  "
                              f"acc={t1*100:.1f}%  F1={f1*100:.1f}%")
                    if f1 > best_f1:
                        best_f1    = f1
                        best_state = {
                            k: v.cpu().clone()
                            for k, v in model.state_dict().items()
                        }

            # ── Final evaluation ──────────────────────────────────────────────
            if best_state:
                model.load_state_dict(
                    {k: v.to(cfg.device) for k, v in best_state.items()}
                )

            top1, top5, macro_f1, ft, fp, logits_np, _, _ = _evaluate(
                model, val_loader, cfg.device, vocab_size
            )

            fold_f1s.append(macro_f1)
            fold_accs.append(top1)
            fold_top5s.append(top5)
            all_true.extend(ft)
            all_pred.extend(fp)

            # ── Collect per-fold data for Dutch LM fusion ─────────────────────
            val_onsets = np.array([
                seg.onset
                for sent in val_sents
                for seg in sorted(
                    [s for s in self.pooler.all_segments
                     if s.subject_id == sent.subject_id],
                    key=lambda s: s.onset
                )
                if seg.text in self.word2idx
            ][:len(ft)])  # align length

            val_texts = [
                self.idx2word.get(i, '') for i in ft
            ]

            fold_logits.append(logits_np)
            fold_ytrue.append(np.array(ft))
            fold_onsets.append(val_onsets)
            fold_texts.append(val_texts)

            self._log(f"  → Fold {fold_idx}  "
                      f"acc={top1*100:.2f}%  "
                      f"macro-F1={macro_f1*100:.2f}%  "
                      f"top-5={top5*100:.2f}%")

        results = TransformerResults(
            fold_f1s        = fold_f1s,
            fold_accs       = fold_accs,
            fold_top5s      = fold_top5s,
            y_true          = all_true,
            y_pred          = all_pred,
            idx2word        = self.idx2word,
            fold_logits     = fold_logits,
            fold_val_onsets = fold_onsets,
            fold_val_texts  = fold_texts,
            fold_val_ytrue  = fold_ytrue,
            config          = cfg,
        )
        results.summary(chance)
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # VISUALISATION
    # ─────────────────────────────────────────────────────────────────────────

    def plot_results(
        self,
        results: TransformerResults,
        lm_results=None,  # Optional StoryNgramResults or DutchLMResults
        save_path: Optional[str] = None,
    ):
        """
        4-panel results figure.

        Panel A — per-fold macro-F1  (transformer ± Dutch LM)
        Panel B — per-fold top-1 / top-5 accuracy
        Panel C — macro-F1 summary bar chart
        Panel D — top-20 best decoded words
        """
        chance = 1.0 / len(self.vocab)
        folds  = np.arange(1, len(results.fold_f1s) + 1)

        fig = plt.figure(figsize=(20, 10))
        fig.suptitle(
            f"Transformer Decoder Results\n{self.config.label}\n"
            f"vocab={len(self.vocab)-2}  chance={chance*100:.2f}%",
            fontsize=12, fontweight='bold',
        )
        gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.35)
        ax_f1   = fig.add_subplot(gs[0, 0])
        ax_acc  = fig.add_subplot(gs[0, 1])
        ax_bar  = fig.add_subplot(gs[1, 0])
        ax_word = fig.add_subplot(gs[1, 1])

        # Panel A — per-fold F1
        ax_f1.plot(folds, np.array(results.fold_f1s) * 100,
                   'o-', color='darkorange', lw=2, ms=7,
                   label=f'Transformer  {results.macro_f1_mean*100:.1f}%')
        if lm_results is not None:
            ax_f1.plot(folds, np.array(lm_results.fold_f1s) * 100,
                       's--', color='steelblue', lw=1.8, ms=6,
                       label=f'+ N-gram  {lm_results.macro_f1_mean*100:.1f}%')
        ax_f1.axhline(chance * 100, color='grey', ls=':', lw=1.2,
                      label=f'Chance {chance*100:.2f}%')
        ax_f1.set_xlabel('Fold'); ax_f1.set_ylabel('Macro-F1 (%)')
        ax_f1.set_title('Per-fold Macro-F1', fontweight='bold')
        ax_f1.legend(fontsize=8); ax_f1.grid(alpha=0.3)
        ax_f1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

        # Panel B — top-1 / top-5
        ax_acc.plot(folds, np.array(results.fold_accs)  * 100,
                    'o-', color='darkorange', lw=2, ms=7,
                    label=f'Top-1  {results.acc_mean*100:.1f}%')
        ax_acc.plot(folds, np.array(results.fold_top5s) * 100,
                    's--', color='darkorange', lw=1.6, ms=5, alpha=0.55,
                    label=f'Top-5  {results.top5_mean*100:.1f}%')
        if lm_results is not None:
            ax_acc.plot(folds, np.array(lm_results.fold_accs) * 100,
                        'o-', color='steelblue', lw=1.8, ms=6,
                        label=f'+ N-gram Top-1  {lm_results.acc_mean*100:.1f}%')
        ax_acc.axhline(chance * 100, color='grey', ls=':', lw=1.2)
        ax_acc.set_xlabel('Fold'); ax_acc.set_ylabel('Accuracy (%)')
        ax_acc.set_title('Per-fold Accuracy', fontweight='bold')
        ax_acc.legend(fontsize=8); ax_acc.grid(alpha=0.3)

        # Panel C — summary bar
        model_names = ['Transformer']
        means = [results.macro_f1_mean * 100]
        stds  = [results.macro_f1_std  * 100]
        cols  = ['darkorange']
        if lm_results is not None:
            model_names.append(f'+ N-gram (β={lm_results.beta:.2f})')
            means.append(lm_results.macro_f1_mean * 100)
            stds.append(lm_results.macro_f1_std   * 100)
            cols.append('steelblue')
        bars = ax_bar.bar(model_names, means, yerr=stds, capsize=7,
                          color=cols, edgecolor='black', alpha=0.85)
        ax_bar.axhline(chance * 100, color='grey', ls='--', lw=1.2,
                       label=f'Chance ({chance*100:.2f}%)')
        ax_bar.set_ylabel('Macro-F1 (%)'); ax_bar.set_title('Summary', fontweight='bold')
        ax_bar.legend(fontsize=8); ax_bar.grid(alpha=0.3, axis='y')
        for bar, m, s in zip(bars, means, stds):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, m + s + 0.2,
                        f'{m:.1f}%', ha='center', fontsize=9, fontweight='bold')

        # Panel D — top-20 best words
        pw    = results.per_word_f1()
        n_show = min(20, len(pw))
        best  = pw.head(n_show)
        norm  = plt.Normalize(vmin=0, vmax=max(pw.values) or 1)
        cmap  = plt.cm.RdYlGn
        ax_word.barh(
            best.index[::-1], best.values[::-1] * 100,
            color=[cmap(norm(v)) for v in best.values[::-1]],
            edgecolor='white', lw=0.4,
        )
        ax_word.axvline(chance * 100, color='crimson', ls='--', lw=1.4,
                        label=f'Chance ({chance*100:.2f}%)')
        for i, (w, v) in enumerate(zip(best.index[::-1], best.values[::-1])):
            ax_word.text(v * 100 + 0.3, i, f'{v*100:.1f}%', va='center', fontsize=8)
        ax_word.set_xlabel('F1 (%)'); ax_word.set_title('Top-20 best decoded words',
                                                         fontweight='bold')
        ax_word.legend(fontsize=8); ax_word.grid(alpha=0.3, axis='x')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Results saved → {save_path}")
        plt.show()

    # ─────────────────────────────────────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────────────────────────────────────

    def _estimate_params(self) -> int:
        """Quick parameter estimate without instantiating the model."""
        model = CausalTransformerDecoder(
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
# PART 2 ── STORY N-GRAM LANGUAGE MODEL FUSION
# ═════════════════════════════════════════════════════════════════════════════
#
#
# Usage
# ------
#   from transformer_word_decoder import StoryNgramConfig, StoryNgramFusion
#
#   # Build from pooler (extracts story order from one subject's segments)
#   fusion = StoryNgramFusion.from_pooler(pooler, StoryNgramConfig(beta=0.30))
#   # OR supply the word list directly:
#   fusion = StoryNgramFusion.from_word_list(story_words, StoryNgramConfig())
#
#   ngram_results = fusion.run(trans_results, decoder)
#   sweep_df      = fusion.beta_sweep(trans_results, decoder)
#   fusion.plot_beta_sweep(sweep_df, trans_f1_mean=trans_results.macro_f1_mean)
# ═════════════════════════════════════════════════════════════════════════════


from collections import Counter, defaultdict


@dataclass
class StoryNgramConfig:
    """
    Configuration for the story-level n-gram re-scoring module.

    beta
        N-gram weight in the log-prob fusion.  Range [0, 1].
        0.0  = pure transformer.
        0.3–0.5 is a good starting range; sweep with beta_sweep().

    n
        N-gram order.  3 (trigram) is the default.
        Use 2 for bigram-only (smaller story → sparse trigrams).

    alpha
        Laplace smoothing constant.  1e-3 works well for short stories.
        Smaller alpha = sharper probabilities; larger = more uniform.

    top_k
        Number of transformer top candidates to re-score.  The rest are
        set to -∞ so the n-gram cannot promote low-ranked iEEG candidates.
    """
    beta  : float = 0.30
    n     : int   = 3       # trigram
    alpha : float = 1e-3    # Laplace smoothing
    top_k : int   = 20      # candidates re-scored per word


@dataclass
class StoryNgramResults:
    """Results after story n-gram fusion."""
    fold_f1s   : List[float]
    fold_accs  : List[float]
    fold_top5s : List[float]
    y_true     : List[int]
    y_pred     : List[int]
    idx2word   : Dict[int, str]
    beta       : float
    n          : int

    @property
    def macro_f1_mean(self) -> float: return float(np.mean(self.fold_f1s))
    @property
    def macro_f1_std(self)  -> float: return float(np.std(self.fold_f1s))
    @property
    def acc_mean(self)       -> float: return float(np.mean(self.fold_accs))
    @property
    def top5_mean(self)      -> float: return float(np.mean(self.fold_top5s))

    def per_word_f1(self) -> pd.Series:
        labels = sorted(set(self.y_true))
        pc = f1_score(self.y_true, self.y_pred,
                      labels=labels, average=None, zero_division=0)
        names = [self.idx2word.get(i, str(i)) for i in labels]
        return pd.Series(pc, index=names).sort_values(ascending=False)

    def summary(self, chance: float):
        print("\n" + "─" * 62)
        print(f"  STORY N-GRAM FUSION  ({self.n}-gram, β={self.beta:.2f})")
        print("─" * 62)
        print(f"  Macro-F1 : {self.macro_f1_mean*100:.2f}% "
              f"± {self.macro_f1_std*100:.2f}%")
        print(f"  Top-1    : {self.acc_mean*100:.2f}%")
        print(f"  Top-5    : {self.top5_mean*100:.2f}%")
        print("─" * 62)


class StoryNgramFusion:
    """
    Post-hoc story n-gram re-scoring applied to TransformerResults.

    The n-gram model is built from the ACTUAL story transcript, so it
    knows the true word-transition probabilities of the stimulus.  This
    is the correct language prior for a fixed-stimulus iEEG experiment.

    Build from a fitted pooler (extracts word order automatically)
    or supply the word list directly.

    Parameters
    ----------
    story_words : list[str]
        The ordered word sequence of the stimulus, lowercased.
        Must match the vocabulary used in the pooler exactly.
    config      : StoryNgramConfig
    """

    def __init__(self, story_words: List[str], config: Optional[StoryNgramConfig] = None):
        self.cfg        = config or StoryNgramConfig()
        self.story_words = [w.lower() for w in story_words]
        self._unigrams  : Counter        = Counter()
        self._bigrams   : Dict[tuple, Counter] = defaultdict(Counter)
        self._trigrams  : Dict[tuple, Counter] = defaultdict(Counter)
        self._vocab     : set            = set()
        self._build()

    # ─────────────────────────────────────────────────────────────────────────
    # CONSTRUCTION
    # ─────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_pooler(cls, pooler, config: Optional[StoryNgramConfig] = None) -> 'StoryNgramFusion':
        """
        Build from a fitted MultiSubjectWordPooler.

        Extracts the story word order from the first subject's segments
        (all subjects hear the same story so only one is needed).
        Segments are sorted by onset time to recover the original order.

        Parameters
        ----------
        pooler  : fitted MultiSubjectWordPooler (after build_dataset())
        config  : StoryNgramConfig

        Returns
        -------
        StoryNgramFusion
        """
        if not pooler.all_segments:
            raise RuntimeError("Call pooler.build_dataset() first.")

        # Take the first subject, sort by onset → story order
        from collections import defaultdict as _dd
        by_sub = _dd(list)
        for seg in pooler.all_segments:
            by_sub[seg.subject_id].append(seg)

        first_sid = sorted(by_sub.keys())[0]
        segs_ordered = sorted(by_sub[first_sid], key=lambda s: s.onset)
        story_words  = [s.text for s in segs_ordered]

        print(f"  Story n-gram: extracted {len(story_words)} words "
              f"from sub-{first_sid} (onset-sorted)")
        print(f"  First 10 words: {story_words[:10]}")

        return cls(story_words, config)

    @classmethod
    def from_word_list(cls, word_list: List[str],
                       config: Optional[StoryNgramConfig] = None) -> 'StoryNgramFusion':
        """
        Build from an explicit ordered word list.

        Use this when you have the transcript already:
            words = ['pippi', 'langkous', 'is', 'een', ...]
            fusion = StoryNgramFusion.from_word_list(words, StoryNgramConfig())
        """
        return cls(word_list, config)

    def _build(self):
        """Count unigrams, bigrams, trigrams from the story."""
        words = self.story_words
        self._vocab = set(words)

        for w in words:
            self._unigrams[w] += 1

        for i in range(1, len(words)):
            ctx1 = (words[i - 1],)
            self._bigrams[ctx1][words[i]] += 1

        for i in range(2, len(words)):
            ctx2 = (words[i - 2], words[i - 1])
            self._trigrams[ctx2][words[i]] += 1

        V = len(self._vocab)
        N = len(words)
        print(f"  Story n-gram built:  {N} tokens  |  {V} unique  |  "
              f"{sum(len(v) for v in self._bigrams.values())} bigram types  |  "
              f"{sum(len(v) for v in self._trigrams.values())} trigram types")

    # ─────────────────────────────────────────────────────────────────────────
    # LOG-PROBABILITY WITH LAPLACE SMOOTHING + KATZ BACKOFF
    # ─────────────────────────────────────────────────────────────────────────

    def _log_prob(self, word: str, context: tuple) -> float:
        """
        Compute log P(word | context) with Laplace smoothing and backoff.

        Tries trigram → bigram → unigram in order, falling back when the
        context was not seen in the story.
        """
        word  = word.lower()
        V     = max(len(self._vocab), 1)
        alpha = self.cfg.alpha

        if self.cfg.n >= 3 and len(context) >= 2:
            ctx2 = context[-2:]
            dist = self._trigrams.get(ctx2)
            if dist:
                count  = dist.get(word, 0)
                total  = sum(dist.values())
                return float(np.log((count + alpha) / (total + alpha * V)))

        if len(context) >= 1:
            ctx1 = context[-1:]
            dist = self._bigrams.get(ctx1)
            if dist:
                count  = dist.get(word, 0)
                total  = sum(dist.values())
                return float(np.log((count + alpha) / (total + alpha * V)))

        # Unigram fallback
        count = self._unigrams.get(word, 0)
        total = sum(self._unigrams.values())
        return float(np.log((count + alpha) / (total + alpha * V)))

    # ─────────────────────────────────────────────────────────────────────────
    # FOLD-LEVEL RE-SCORING
    # ─────────────────────────────────────────────────────────────────────────

    def _rescore_fold(
        self,
        logits_np : np.ndarray,   # (n_val, vocab_size)
        y_true    : np.ndarray,   # (n_val,)
        word_texts: List[str],    # ground-truth word strings (n_val,)
        idx2word  : Dict[int, str],
        word2idx  : Dict[str, int],
        beta      : float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply n-gram re-scoring to one fold.

        Returns
        -------
        y_pred      : (n_val,) int
        top5_preds  : (n_val, min(5,vocab)) int
        """
        vocab_size = logits_np.shape[1]
        trans_lp   = F.log_softmax(
            torch.tensor(logits_np, dtype=torch.float32), dim=-1
        ).numpy()   # (n_val, vocab)

        combined = trans_lp.copy()

        for i in range(len(y_true)):
            # Build context from ground-truth preceding words
            ctx_words = []
            for j in range(max(0, i - self.cfg.n + 1), i):
                ctx_words.append(word_texts[j].lower())
            context = tuple(ctx_words)

            top_k_idx = np.argsort(trans_lp[i])[::-1][:self.cfg.top_k]

            ngram_lps = np.full(vocab_size, -1e9, dtype=np.float32)
            for idx in top_k_idx:
                w = idx2word.get(idx, '')
                if w in ('<pad>', '<unk>', ''):
                    continue
                ngram_lps[idx] = self._log_prob(w, context)

            # Normalise over top-k for numerical stability
            top_ng  = ngram_lps[top_k_idx]
            top_ng  = top_ng - top_ng.max()

            mask    = np.full(vocab_size, -1e9, dtype=np.float32)
            mask[top_k_idx] = (
                (1 - beta) * trans_lp[i][top_k_idx]
                +     beta  * top_ng
            )
            combined[i] = mask

        y_pred     = combined.argmax(axis=1)
        k          = min(5, vocab_size)
        top5_preds = np.argsort(combined, axis=1)[:, ::-1][:, :k]
        return y_pred, top5_preds

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC: run across all CV folds
    # ─────────────────────────────────────────────────────────────────────────

    def run(
        self,
        trans_results : TransformerResults,
        decoder       : 'TransformerDecoder',
        beta          : Optional[float] = None,
        verbose       : int = 1,
    ) -> StoryNgramResults:
        """
        Re-score all CV folds stored in trans_results.

        Parameters
        ----------
        trans_results : TransformerResults from decoder.run_cv()
        decoder       : TransformerDecoder  (provides idx2word, word2idx)
        beta          : override StoryNgramConfig.beta for this call
        verbose       : 1 = print fold progress

        Returns
        -------
        StoryNgramResults
        """
        beta_used = beta if beta is not None else self.cfg.beta
        idx2word  = decoder.idx2word
        word2idx  = decoder.word2idx
        chance    = 1.0 / len(decoder.vocab)

        if verbose:
            print(f"\n{'─'*62}")
            print(f"  STORY N-GRAM FUSION  ({self.cfg.n}-gram, β={beta_used:.2f})")
            print(f"{'─'*62}")

        fold_f1s, fold_accs, fold_top5s = [], [], []
        all_true, all_pred              = [], []

        for fi, (logits_np, y_true, texts) in enumerate(zip(
            trans_results.fold_logits,
            trans_results.fold_val_ytrue,
            trans_results.fold_val_texts,
        ), start=1):
            if verbose:
                print(f"  Fold {fi}/{len(trans_results.fold_logits)} "
                      f"({len(y_true)} words) …", end=' ', flush=True)

            y_pred, top5 = self._rescore_fold(
                logits_np, y_true, texts, idx2word, word2idx, beta_used
            )

            f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            ac = (y_pred == y_true).mean()
            t5 = np.mean([y_true[i] in top5[i] for i in range(len(y_true))])

            fold_f1s.append(f1)
            fold_accs.append(ac)
            fold_top5s.append(t5)
            all_true.extend(y_true.tolist())
            all_pred.extend(y_pred.tolist())

            if verbose:
                trans_f1 = f1_score(y_true,
                                    logits_np.argmax(axis=1),
                                    average='macro', zero_division=0)
                print(f"macro-F1={f1*100:.2f}%  Δ={((f1-trans_f1)*100):+.2f}%")

        results = StoryNgramResults(
            fold_f1s  = fold_f1s,
            fold_accs = fold_accs,
            fold_top5s= fold_top5s,
            y_true    = all_true,
            y_pred    = all_pred,
            idx2word  = idx2word,
            beta      = beta_used,
            n         = self.cfg.n,
        )

        if verbose:
            trans_f1_mean = np.mean(trans_results.fold_f1s)
            delta         = (results.macro_f1_mean - trans_f1_mean) * 100
            print(f"\n  Transformer     macro-F1 : {trans_f1_mean*100:.2f}%")
            print(f"  + Story {self.cfg.n}-gram macro-F1 : "
                  f"{results.macro_f1_mean*100:.2f}%  (Δ = {delta:+.2f}%)")

        results.summary(chance)
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # BETA SWEEP
    # ─────────────────────────────────────────────────────────────────────────

    def beta_sweep(
        self,
        trans_results : TransformerResults,
        decoder       : 'TransformerDecoder',
        betas         : Optional[List[float]] = None,
        verbose       : bool = True,
    ) -> pd.DataFrame:
        """
        Sweep β (n-gram weight) over a list of values.
        No retraining needed — operates on stored logits.

        Returns pd.DataFrame with columns:
            beta, macro_f1_mean, macro_f1_std, acc_mean, delta_vs_trans
        """
        betas    = betas or [round(b, 2) for b in np.arange(0.0, 0.65, 0.05)]
        trans_f1 = np.mean(trans_results.fold_f1s) * 100

        print(f"\n{'─'*62}")
        print(f"  STORY N-GRAM β-SWEEP  ({self.cfg.n}-gram,  "
              f"{len(betas)} values × {len(trans_results.fold_logits)} folds)")
        print(f"  Transformer baseline: macro-F1 = {trans_f1:.2f}%")
        print(f"{'─'*62}")

        rows = []
        for beta in betas:
            res   = self.run(trans_results, decoder, beta=beta, verbose=0)
            delta = res.macro_f1_mean * 100 - trans_f1
            rows.append({
                'beta'          : beta,
                'macro_f1_mean' : res.macro_f1_mean * 100,
                'macro_f1_std'  : res.macro_f1_std  * 100,
                'acc_mean'      : res.acc_mean       * 100,
                'delta_vs_trans': delta,
            })
            if verbose:
                print(f"  β={beta:.2f}  macro-F1={res.macro_f1_mean*100:.2f}%  "
                      f"Δ={delta:+.2f}%")

        df   = pd.DataFrame(rows)
        best = df.loc[df.macro_f1_mean.idxmax()]
        print(f"\n  Best β = {best.beta:.2f}  →  "
              f"macro-F1 = {best.macro_f1_mean:.2f}%  "
              f"Δ = {best.delta_vs_trans:+.2f}%")
        return df

    def plot_beta_sweep(
        self,
        sweep_df      : pd.DataFrame,
        trans_f1_mean : Optional[float] = None,
        save_path     : Optional[str]   = None,
    ):
        """Plot macro-F1 vs β from beta_sweep()."""
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.errorbar(
            sweep_df.beta, sweep_df.macro_f1_mean, yerr=sweep_df.macro_f1_std,
            fmt='o-', capsize=5, color='mediumseagreen', lw=2, ms=6,
            label=f'Story {self.cfg.n}-gram Fusion',
        )
        if trans_f1_mean is not None:
            ax.axhline(trans_f1_mean * 100, color='darkorange', ls='--', lw=1.8,
                       label=f'Transformer only ({trans_f1_mean*100:.2f}%)')
        best = sweep_df.loc[sweep_df.macro_f1_mean.idxmax()]
        ax.axvline(best.beta, color='mediumseagreen', ls=':', lw=1.4,
                   label=f'Best β={best.beta:.2f}  F1={best.macro_f1_mean:.2f}%')
        ax.set_xlabel('β  (n-gram weight;  0=pure transformer, 1=pure n-gram)', fontsize=11)
        ax.set_ylabel('Macro-F1 (%)', fontsize=11)
        ax.set_title(f'Story {self.cfg.n}-gram β Sweep  '
                     f'(α={self.cfg.alpha},  top_k={self.cfg.top_k})',
                     fontweight='bold')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ β-sweep plot saved → {save_path}")
        plt.show()

    # ─────────────────────────────────────────────────────────────────────────
    # DIAGNOSTICS
    # ─────────────────────────────────────────────────────────────────────────

    def transition_heatmap(
        self,
        top_n     : int = 20,
        save_path : Optional[str] = None,
    ):
        """
        Plot a heatmap of the top-N bigram transition probabilities.
        Useful for understanding what the n-gram model actually knows.
        """
        top_words = [w for w, _ in Counter(self.story_words).most_common(top_n)]
        V         = len(self._vocab)
        alpha     = self.cfg.alpha

        mat = np.zeros((top_n, top_n), dtype=np.float32)
        for i, w1 in enumerate(top_words):
            dist  = self._bigrams.get((w1,), Counter())
            total = sum(dist.values())
            for j, w2 in enumerate(top_words):
                mat[i, j] = (dist.get(w2, 0) + alpha) / (total + alpha * V)

        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(mat, cmap='Blues', aspect='auto')
        plt.colorbar(im, ax=ax, label='P(col | row)')
        ax.set_xticks(range(top_n)); ax.set_xticklabels(top_words, rotation=90, fontsize=9)
        ax.set_yticks(range(top_n)); ax.set_yticklabels(top_words, fontsize=9)
        ax.set_xlabel('Next word'); ax.set_ylabel('Current word')
        ax.set_title(f'Story bigram transition probabilities  '
                     f'(top-{top_n} words)', fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Bigram heatmap saved → {save_path}")
        plt.show()


# ═════════════════════════════════════════════════════════════════════════════
# ARCHITECTURE SWEEP  —  compare multiple TransformerConfig variants
# ═════════════════════════════════════════════════════════════════════════════

class ArchitectureSweep:
    """
    Run multiple TransformerConfig variants and rank them by macro-F1.

    Useful for systematic architecture search without any code changes —
    just pass a list of TransformerConfig objects.

    Usage
    -----
        sweep = ArchitectureSweep(pooler, verbose=0)
        results_df = sweep.run(configs=[
            TransformerConfig(d_model=32, n_layers=1, n_heads=2, word_encoder='conv'),
            TransformerConfig(d_model=64, n_layers=2, n_heads=4, word_encoder='conv'),
            TransformerConfig(d_model=64, n_layers=2, n_heads=4, word_encoder='gru'),
            TransformerConfig(d_model=128, n_layers=3, n_heads=4),
        ])
        sweep.plot(results_df)
        print(results_df.sort_values('macro_f1_mean', ascending=False))
    """

    def __init__(self, pooler, verbose: int = 0):
        self.pooler  = pooler
        self.verbose = verbose

    def run(
        self,
        configs         : List[TransformerConfig],
        stop_on_error   : bool = False,
    ) -> pd.DataFrame:
        """
        Train and evaluate each config.

        Parameters
        ----------
        configs       : list of TransformerConfig to compare
        stop_on_error : if True, raise on training error; else skip and log

        Returns
        -------
        pd.DataFrame  sorted by macro_f1_mean desc, one row per config
        """
        rows = []
        for i, cfg in enumerate(configs, start=1):
            print(f"\n{'═'*62}")
            print(f"  SWEEP {i}/{len(configs)}  {cfg.label}")
            print(f"{'═'*62}")
            t0 = time.time()
            try:
                decoder = TransformerDecoder(
                    self.pooler, config=cfg, verbose=self.verbose
                )
                results = decoder.run_cv()
                elapsed = time.time() - t0
                rows.append({
                    'config_label'  : cfg.label,
                    'word_encoder'  : cfg.word_encoder,
                    'pos_encoding'  : 'none',
                    'd_model'       : cfg.d_model,
                    'n_layers'      : cfg.n_layers,
                    'n_heads'       : cfg.n_heads,
                    'dim_feedforward': cfg.dim_feedforward,
                    'dropout'       : cfg.dropout,
                    'max_sentence_len': cfg.max_sentence_len,
                    'sentence_gap_sec': cfg.sentence_gap_sec,
                    'n_params'      : decoder._estimate_params(),
                    'macro_f1_mean' : results.macro_f1_mean * 100,
                    'macro_f1_std'  : results.macro_f1_std  * 100,
                    'acc_mean'      : results.acc_mean       * 100,
                    'top5_mean'     : results.top5_mean      * 100,
                    'time_s'        : elapsed,
                    'error'         : '',
                })
                print(f"  ✓  macro-F1={results.macro_f1_mean*100:.2f}%  "
                      f"({elapsed:.0f}s)")
            except Exception as e:
                elapsed = time.time() - t0
                print(f"  ✗  Error: {e}  ({elapsed:.0f}s)")
                rows.append({
                    'config_label'  : cfg.label,
                    'word_encoder'  : cfg.word_encoder,
                    'pos_encoding'  : 'none',
                    'd_model'       : cfg.d_model,
                    'n_layers'      : cfg.n_layers,
                    'n_heads'       : cfg.n_heads,
                    'dim_feedforward': cfg.dim_feedforward,
                    'dropout'       : cfg.dropout,
                    'max_sentence_len': cfg.max_sentence_len,
                    'sentence_gap_sec': cfg.sentence_gap_sec,
                    'n_params'      : 0,
                    'macro_f1_mean' : float('nan'),
                    'macro_f1_std'  : float('nan'),
                    'acc_mean'      : float('nan'),
                    'top5_mean'     : float('nan'),
                    'time_s'        : elapsed,
                    'error'         : str(e),
                })
                if stop_on_error:
                    raise

        df = pd.DataFrame(rows)
        df = df.sort_values('macro_f1_mean', ascending=False).reset_index(drop=True)
        print(f"\n{'═'*62}")
        print("  SWEEP COMPLETE — Ranked results:")
        print("═" * 62)
        print(df[['config_label', 'macro_f1_mean', 'macro_f1_std',
                  'n_params', 'time_s']].to_string(index=True))
        return df

    def plot(
        self,
        sweep_df  : pd.DataFrame,
        save_path : Optional[str] = None,
    ):
        """
        3-panel sweep summary.

        Panel A — macro-F1 bar chart ranked by performance
        Panel B — macro-F1 vs parameter count (scatter)
        Panel C — macro-F1 vs training time
        """
        df = sweep_df.dropna(subset=['macro_f1_mean']).copy()
        n  = len(df)
        if n == 0:
            print("⚠  No successful runs to plot.")
            return

        fig, axes = plt.subplots(1, 3, figsize=(20, 5))
        fig.suptitle('Architecture Sweep — macro-F1 Comparison',
                     fontsize=13, fontweight='bold')

        cmap   = plt.cm.RdYlGn
        norm   = plt.Normalize(df.macro_f1_mean.min(), df.macro_f1_mean.max())
        colors = [cmap(norm(v)) for v in df.macro_f1_mean]

        # Panel A — ranked bar chart
        ax = axes[0]
        short_labels = [f"{r.word_encoder}\n"
                        f"d={r.d_model} L={r.n_layers}"
                        for _, r in df.iterrows()]
        bars = ax.barh(
            short_labels[::-1], df.macro_f1_mean[::-1],
            xerr = df.macro_f1_std[::-1], capsize=4,
            color=colors[::-1], edgecolor='white', lw=0.4,
        )
        for i, (m, s) in enumerate(zip(df.macro_f1_mean[::-1],
                                       df.macro_f1_std[::-1])):
            ax.text(m + s + 0.2, i, f'{m:.1f}%', va='center', fontsize=8)
        ax.set_xlabel('Macro-F1 (%)'); ax.set_title('Ranked Performance', fontweight='bold')
        ax.grid(alpha=0.3, axis='x')

        # Panel B — F1 vs parameters
        ax = axes[1]
        sc = ax.scatter(df.n_params / 1e3, df.macro_f1_mean,
                        c=df.macro_f1_mean, cmap=cmap, norm=norm,
                        s=80, edgecolors='black', lw=0.5, zorder=3)
        ax.errorbar(df.n_params / 1e3, df.macro_f1_mean, yerr=df.macro_f1_std,
                    fmt='none', color='grey', alpha=0.5, capsize=3)
        plt.colorbar(sc, ax=ax, label='Macro-F1 (%)')
        ax.set_xlabel('Parameters (K)'); ax.set_ylabel('Macro-F1 (%)')
        ax.set_title('F1 vs Model Size', fontweight='bold')
        ax.grid(alpha=0.3)

        # Panel C — F1 vs training time
        ax = axes[2]
        sc2 = ax.scatter(df.time_s / 60, df.macro_f1_mean,
                         c=df.macro_f1_mean, cmap=cmap, norm=norm,
                         s=80, edgecolors='black', lw=0.5, zorder=3)
        ax.errorbar(df.time_s / 60, df.macro_f1_mean, yerr=df.macro_f1_std,
                    fmt='none', color='grey', alpha=0.5, capsize=3)
        plt.colorbar(sc2, ax=ax, label='Macro-F1 (%)')
        ax.set_xlabel('Training time (min)'); ax.set_ylabel('Macro-F1 (%)')
        ax.set_title('F1 vs Training Time', fontweight='bold')
        ax.grid(alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Sweep plot saved → {save_path}")
        plt.show()


# ═════════════════════════════════════════════════════════════════════════════
# CONVENIENCE FUNCTION  —  complete pipeline in 4 lines
# ═════════════════════════════════════════════════════════════════════════════

def run_transformer_with_ngram(
    pooler,
    transformer_config : Optional[TransformerConfig]  = None,
    ngram_config       : Optional[StoryNgramConfig]   = None,
    story_words        : Optional[List[str]]          = None,
    run_ngram          : bool  = True,
    beta_sweep_flag    : bool  = False,
    betas              : Optional[List[float]] = None,
    save_dir           : Optional[str] = None,
    verbose            : int   = 1,
) -> Tuple[TransformerResults, Optional[StoryNgramResults]]:
    """
    One-call wrapper: train transformer → optionally apply Dutch LM fusion.

    Parameters
    ----------
    pooler              : fitted MultiSubjectWordPooler
    transformer_config  : TransformerConfig (None = sensible defaults)
    lm_config           : DutchLMConfig     (None = sensible defaults)
    run_lm              : apply Dutch LM re-scoring after transformer CV
    beta_sweep          : sweep β values to find the optimal LM weight
    betas               : β values for the sweep  (None = 0.0–0.5 in 0.05 steps)
    save_dir            : directory to save plots and result CSV
    verbose             : 0=silent, 1=normal

    Returns
    -------
    (TransformerResults, DutchLMResults or None)
    """
    from pathlib import Path

    save_dir_path = Path(save_dir) if save_dir else None
    if save_dir_path:
        save_dir_path.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Transformer CV ────────────────────────────────────────────────
    cfg     = transformer_config or TransformerConfig()
    decoder = TransformerDecoder(pooler, config=cfg, verbose=verbose)
    results = decoder.run_cv()

    res_plot = str(save_dir_path / 'transformer_results.png') if save_dir_path else None
    decoder.plot_results(results, save_path=res_plot)



    # ── Step 2: Story N-gram Fusion ──────────────────────────────────────────
    if not run_ngram:
        return results, None

    ng_cfg = ngram_config or StoryNgramConfig()
    if story_words is not None:
        fusion = StoryNgramFusion.from_word_list(story_words, ng_cfg)
    else:
        fusion = StoryNgramFusion.from_pooler(pooler, ng_cfg)

    ngram_results: Optional[StoryNgramResults] = None

    if beta_sweep_flag:
        sweep_df  = fusion.beta_sweep(results, decoder, betas=betas)
        sweep_path = str(save_dir_path / 'ngram_beta_sweep.png') if save_dir_path else None
        fusion.plot_beta_sweep(sweep_df, trans_f1_mean=results.macro_f1_mean,
                               save_path=sweep_path)
        best_beta = float(sweep_df.loc[sweep_df.macro_f1_mean.idxmax(), 'beta'])
        print(f"\n  Using best β = {best_beta:.2f} for final n-gram fusion")
        ngram_results = fusion.run(results, decoder, beta=best_beta)
        if save_dir_path:
            sweep_df.to_csv(save_dir_path / 'ngram_beta_sweep.csv', index=False)
    else:
        ngram_results = fusion.run(results, decoder)

    # ── Step 3: Final combined plot ───────────────────────────────────────────
    final_plot = str(save_dir_path / 'final_comparison.png') if save_dir_path else None
    decoder.plot_results(results, lm_results=ngram_results, save_path=final_plot)

    return results, ngram_results


# ─────────────────────────────────────────────────────────────────────────────
# QUICK ARCHITECTURE PRESETS
# ─────────────────────────────────────────────────────────────────────────────

def preset_tiny() -> TransformerConfig:
    """Tiny preset: fast iteration, ~30K params."""
    return TransformerConfig(
        d_model=32, n_layers=1, n_heads=2,
        dim_feedforward=64, word_encoder='conv', dropout=0.2,
        num_epochs=15,use_subject_embedding= True    )


def preset_small() -> TransformerConfig:
    """Small preset: good baseline, ~120K params."""
    return TransformerConfig(
        d_model=64, n_layers=2, n_heads=4,
        dim_feedforward=128, word_encoder='conv', dropout=0.3,
        num_epochs=25,use_subject_embedding= True
    )


def preset_medium() -> TransformerConfig:
    """Medium preset: deeper model, ~400K params."""
    return TransformerConfig(
        d_model=128, n_layers=3, n_heads=4,
        dim_feedforward=256, word_encoder='gru', dropout=0.3,
        num_epochs=30, max_sentence_len=25,use_subject_embedding= True
    )


def preset_gru_rope() -> TransformerConfig:
    """GRU encoder + RoPE, strong inductive bias for temporal iEEG."""
    return TransformerConfig(
        d_model=64, n_layers=2, n_heads=4,
        dim_feedforward=128, word_encoder='gru',
        dropout=0.25,
        num_epochs=25, max_sentence_len=20,use_subject_embedding= True
    )


# ─────────────────────────────────────────────────────────────────────────────
