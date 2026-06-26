"""
Sequential iEEG Word Decoder — Causal Transformer over Sentence Context
========================================================================

*** This python file was checked and commented using Generative AI and code assistance ***


Core idea
---------
Every existing model (LR, CNN, SimpleCNN) classifies each word in
isolation.  Words, however, occur inside sentences.  The brain's neural
state at word i carries residual activity from processing words
0 … i-1.  A causal transformer explicitly models this:

    P(word_i | iEEG_0, iEEG_1, …, iEEG_i)

where each iEEG_j is the encoded high-gamma feature vector of word j,
and causal masking ensures position i only sees positions 0 … i.

Architecture
------------

  ┌────────────────────────────────────────────────────────────┐
  │  Word iEEG features  (n_frames, n_feat)                    │
  │         ↓  iEEGWordEncoder  (mean-pool + LayerNorm + proj) │
  │  Word token  (d_model,)                                    │
  └────────────────────────────────────────────────────────────┘
              ↓  ×  sentence_length  words  in order
  ┌────────────────────────────────────────────────────────────┐
  │  Sentence token sequence  (S, d_model)                     │
  │  + Subject embedding      (d_model,)  ← added at each pos │
  │  (no positional encoding — fixed-order stimulus)           │
  │         ↓  CausalTransformerEncoder  (masked self-attn)    │
  │  Context-enriched repr    (S, d_model)                     │
  │         ↓  Linear classifier                               │
  │  Word logits              (S, vocab_size)                  │
  └────────────────────────────────────────────────────────────┘

Training:  teacher-forcing over all sentence positions simultaneously.
           Cross-entropy at every non-padded position.
Inference: causal pass over the actual word sequence of each subject.

Sentence grouping
-----------------
Words from the same subject with consecutive onsets separated by less
than SENTENCE_GAP_SEC are placed in the same sentence.  Longer gaps
(pauses between speech blocks) reset the context.

Integration
-----------
Works directly with the output of MultiSubjectWordPooler:

    from word_pooled_model   import MultiSubjectWordPooler
    from word_sequential_model import SequentialWordDecoder, SeqConfig

    decoder = SequentialWordDecoder(pooler, config=SeqConfig())
    results = decoder.run_cv()
    decoder.plot_results(results)
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings('ignore')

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


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SeqConfig:
    """
    All hyper-parameters for the sequential transformer decoder.

    Key knobs
    ---------
    sentence_gap_sec : float
        Time gap (seconds) between consecutive words that triggers a new
        sentence / context reset.  2.0 s covers inter-block silences.

    d_model : int
        Transformer hidden dimension.  Keep small (32–64) given ~30
        samples per class.

    n_heads : int
        Number of attention heads.  Must divide d_model evenly.

    n_layers : int
        Transformer encoder layers.  1–2 recommended for small datasets.

    max_sentence_len : int
        Maximum words per sentence (longer sentences are truncated from
        the beginning so the most recent context is always preserved).

    use_subject_embedding : bool
        Add a learnable per-subject bias vector at every token position.
        Helps the shared model adapt to different electrode layouts.

    use_class_weights : bool
        Weighted cross-entropy loss to handle word frequency imbalance.
    """
    # Sentence grouping
    sentence_gap_sec:     float = 2.0
    max_sentence_len:     int   = 20    # max words per sentence context window

    # Word encoder (iEEG frames → single token)
    word_encoder_dim:     int   = 32    # intermediate dim in word encoder

    # Transformer
    d_model:              int   = 64
    n_heads:              int   = 4     # must divide d_model
    n_layers:             int   = 2
    dim_feedforward:      int   = 128   # FFN hidden size inside each layer
    dropout:              float = 0.3

    # Training
    batch_size:           int   = 16    # sentences per batch
    learning_rate:        float = 5e-4
    num_epochs:           int   = 20
    weight_decay:         float = 1e-4
    use_class_weights:    bool  = True

    # Subject embedding
    use_subject_embedding: bool = True

    # Cross-validation
    n_cv_folds:           int   = 5

    # Misc
    random_state:         int   = 42
    device:               str   = 'cuda' if torch.cuda.is_available() else 'cpu'


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Sentence:
    """
    A temporally ordered group of words from one subject in one speech block.

    Attributes
    ----------
    sentence_id  : int    unique identifier across all subjects
    subject_id   : str    e.g. '01'
    subject_idx  : int    integer index for subject embedding lookup
    word_texts   : list[str]   surface form of each word
    word_labels  : list[int]   vocabulary index of each word
    word_onsets  : list[float] onset time in seconds
    word_tokens  : Tensor (L, n_feat, max_frames)  padded iEEG features
    lengths      : list[int]   true frame count per word (for padding mask)
    """
    sentence_id:  int
    subject_id:   str
    subject_idx:  int
    word_texts:   List[str]
    word_labels:  List[int]
    word_onsets:  List[float]
    word_tokens:  torch.Tensor          # (L, n_features, max_frames)
    lengths:      List[int]             # true frame count per word


@dataclass
class SeqResults:
    """Aggregated CV results for the sequential transformer."""
    fold_f1s:    List[float]
    fold_accs:   List[float]
    fold_top5s:  List[float]
    y_true:      List[int]
    y_pred:      List[int]
    idx2word:    Dict[int, str]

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
    def top5_std(self)        -> float: return float(np.std(self.fold_top5s))

    def per_word_f1(self) -> pd.Series:
        labels    = sorted(set(self.y_true))
        per_class = f1_score(self.y_true, self.y_pred,
                             labels=labels, average=None, zero_division=0)
        names = [self.idx2word.get(i, str(i)) for i in labels]
        return pd.Series(per_class, index=names).sort_values(ascending=False)

    def summary(self, chance: float):
        print("\n" + "=" * 60)
        print("  SEQUENTIAL TRANSFORMER — RESULTS")
        print("=" * 60)
        print(f"  Chance level  : {chance*100:.2f}%")
        print(f"  Macro-F1      : {self.macro_f1_mean*100:.2f}% "
              f"± {self.macro_f1_std*100:.2f}%")
        print(f"  Top-1 acc     : {self.acc_mean*100:.2f}% "
              f"± {self.acc_std*100:.2f}%")
        print(f"  Top-5 acc     : {self.top5_mean*100:.2f}% "
              f"± {self.top5_std*100:.2f}%")
        print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# SENTENCE GROUPING
# ─────────────────────────────────────────────────────────────────────────────

def group_into_sentences(
    segments,                        # list of SubjectWordSegment (one subject)
    word2idx:      Dict[str, int],
    subject_idx:   int,
    max_frames:    int,
    n_features:    int,
    sentence_gap:  float = 2.0,
    max_sent_len:  int   = 20,
    start_id:      int   = 0,
) -> List[Sentence]:
    """
    Group a subject's word segments into temporally ordered sentences.

    A new sentence begins whenever the gap between consecutive word
    onsets exceeds ``sentence_gap`` seconds (inter-block pause).

    Words whose label is not in word2idx (filtered out) are skipped,
    breaking the sentence at that point.

    Parameters
    ----------
    segments     : temporally sorted list of SubjectWordSegment
    word2idx     : vocabulary mapping  {word: idx}
    subject_idx  : integer index for this subject's embedding
    max_frames   : frame padding length (same as config.max_seq_length)
    n_features   : feature dimension per frame
    sentence_gap : seconds of silence that resets context
    max_sent_len : sliding window — keep only last N words as context
    start_id     : first sentence_id to assign

    Returns
    -------
    list[Sentence]
    """
    # Sort by onset within subject
    segs_sorted = sorted(segments, key=lambda s: s.onset)

    # Filter to vocabulary
    segs_sorted = [s for s in segs_sorted if s.text in word2idx]
    if not segs_sorted:
        return []

    sentences  = []
    sent_id    = start_id
    # Running buffer for the current sentence
    buf_texts   = []
    buf_labels  = []
    buf_onsets  = []
    buf_feats   = []      # list of (n_features, max_frames) tensors
    buf_lengths = []

    prev_onset = segs_sorted[0].onset

    def _flush(buf_t, buf_l, buf_o, buf_f, buf_ln, sid):
        if not buf_t:
            return None
        # If longer than max_sent_len, keep only the last max_sent_len words
        if len(buf_t) > max_sent_len:
            buf_t  = buf_t[-max_sent_len:]
            buf_l  = buf_l[-max_sent_len:]
            buf_o  = buf_o[-max_sent_len:]
            buf_f  = buf_f[-max_sent_len:]
            buf_ln = buf_ln[-max_sent_len:]
        tokens = torch.stack(buf_f, dim=0)   # (L, n_features, max_frames)
        return Sentence(
            sentence_id = sid,
            subject_id  = segments[0].subject_id,
            subject_idx = subject_idx,
            word_texts  = list(buf_t),
            word_labels = list(buf_l),
            word_onsets = list(buf_o),
            word_tokens = tokens,
            lengths     = list(buf_ln),
        )

    for seg in segs_sorted:
        gap = seg.onset - prev_onset
        if gap > sentence_gap and buf_texts:
            # Flush current sentence
            s = _flush(buf_texts, buf_labels, buf_onsets,
                       buf_feats, buf_lengths, sent_id)
            if s is not None:
                sentences.append(s)
                sent_id += 1
            buf_texts, buf_labels, buf_onsets = [], [], []
            buf_feats, buf_lengths = [], []

        prev_onset = seg.onset

        # Pad/truncate word features to (n_features, max_frames)
        feat = seg.features                          # (T, n_features)
        T    = feat.shape[0]
        t    = min(T, max_frames)
        padded = torch.zeros(max_frames, n_features, dtype=torch.float32)
        if t > 0:
            padded[:t] = torch.tensor(feat[:t], dtype=torch.float32)
        # Transpose → (n_features, max_frames) to match CNN/transformer input
        padded = padded.transpose(0, 1)

        buf_texts.append(seg.text)
        buf_labels.append(word2idx[seg.text])
        buf_onsets.append(seg.onset)
        buf_feats.append(padded)
        buf_lengths.append(t)

    # Flush last sentence
    s = _flush(buf_texts, buf_labels, buf_onsets,
               buf_feats, buf_lengths, sent_id)
    if s is not None:
        sentences.append(s)

    return sentences


# ─────────────────────────────────────────────────────────────────────────────
# PYTORCH DATASET
# ─────────────────────────────────────────────────────────────────────────────

class SentenceDataset(Dataset):
    """
    One item = one Sentence (variable length L).
    Collation handles padding across the batch.
    """

    def __init__(self, sentences: List[Sentence]):
        self.sentences = sentences

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, idx: int) -> Sentence:
        return self.sentences[idx]


def collate_sentences(batch: List[Sentence], pad_label: int = 0) -> Dict:
    """
    Pad a list of Sentences to the same sentence length.

    Returns a dict with:
        tokens      : (B, max_L, n_features, max_frames)
        labels      : (B, max_L)   — pad positions filled with pad_label
        subject_idx : (B,)
        sent_lengths: (B,)         — true word count per sentence
        key_pad_mask: (B, max_L)   — True where position is padding
    """
    max_L = max(len(s.word_labels) for s in batch)

    tokens_list      = []
    labels_list      = []
    subject_idx_list = []
    sent_lengths     = []

    for sent in batch:
        L = len(sent.word_labels)
        n_features, max_frames = sent.word_tokens.shape[1], sent.word_tokens.shape[2]

        # Pad sentence to max_L with zero tokens
        pad_count = max_L - L
        if pad_count > 0:
            zeros = torch.zeros(pad_count, n_features, max_frames,
                                dtype=torch.float32)
            tok = torch.cat([sent.word_tokens, zeros], dim=0)
        else:
            tok = sent.word_tokens

        lbl = torch.tensor(
            sent.word_labels + [pad_label] * pad_count,
            dtype=torch.long
        )

        tokens_list.append(tok)
        labels_list.append(lbl)
        subject_idx_list.append(sent.subject_idx)
        sent_lengths.append(L)

    key_pad_mask = torch.zeros(len(batch), max_L, dtype=torch.bool)
    for i, L in enumerate(sent_lengths):
        key_pad_mask[i, L:] = True          # True = ignore this position

    return {
        'tokens'      : torch.stack(tokens_list,     dim=0),   # (B,L,F,T)
        'labels'      : torch.stack(labels_list,     dim=0),   # (B,L)
        'subject_idx' : torch.tensor(subject_idx_list, dtype=torch.long),
        'sent_lengths': torch.tensor(sent_lengths,    dtype=torch.long),
        'key_pad_mask': key_pad_mask,                           # (B,L)
    }


# ─────────────────────────────────────────────────────────────────────────────
# MODEL COMPONENTS
# ─────────────────────────────────────────────────────────────────────────────

class iEEGWordEncoder(nn.Module):
    """
    Encodes one word's iEEG frame sequence into a single d_model vector.

    Input : (B*L, n_features, max_frames)  — flattened batch×sentence
    Output: (B*L, d_model)

    Architecture: Conv1d → BN → ReLU → AdaptiveAvgPool → Linear
    The adaptive average pool (not max!) averages across all frames,
    preserving the mean spectral profile.  This makes the encoder
    differentiable and less sensitive to single-frame artifacts.
    """

    def __init__(self, n_features: int, hidden_dim: int, d_model: int,
                 dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),           # → (B*L, hidden_dim, 1)
        )
        self.proj = nn.Sequential(
            nn.Flatten(),                       # → (B*L, hidden_dim)
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B*L, n_features, max_frames)"""
        return self.proj(self.encoder(x))



class CausalWordTransformer(nn.Module):
    """
    Causal transformer over a sentence's word tokens.

    Each position i attends to positions 0 … i (itself + all preceding
    words).  This implements:

        logits_i = f(iEEG_0, iEEG_1, …, iEEG_i)

    so every word prediction benefits from the neural context of
    everything the brain processed earlier in the sentence.

    Parameters
    ----------
    n_features    : feature dimension of each word's iEEG frames
    vocab_size    : number of output classes (including <pad>, <unk>)
    n_subjects    : number of unique subjects (for subject embedding)
    config        : SeqConfig
    """

    def __init__(
        self,
        n_features: int,
        vocab_size: int,
        n_subjects: int,
        config:     SeqConfig,
    ):
        super().__init__()
        self.config    = config
        self.d_model   = config.d_model
        self.vocab_size = vocab_size

        # ── Word encoder: frames → single token ──────────────────────────────
        self.word_encoder = iEEGWordEncoder(
            n_features = n_features,
            hidden_dim = config.word_encoder_dim,
            d_model    = config.d_model,
            dropout    = config.dropout,
        )

        # ── Subject embedding ─────────────────────────────────────────────────
        self.subject_emb = (
            nn.Embedding(n_subjects, config.d_model)
            if config.use_subject_embedding else None
        )

        # ── Causal transformer encoder ────────────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = config.d_model,
            nhead           = config.n_heads,
            dim_feedforward = config.dim_feedforward,
            dropout         = config.dropout,
            batch_first     = True,
            norm_first      = True,     # Pre-LN: more stable on small datasets
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers = config.n_layers,
            enable_nested_tensor = False,
        )

        # ── Output classifier ─────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, vocab_size),
        )

    @staticmethod
    def _causal_mask(L: int, device: torch.device) -> torch.Tensor:
        """
        Upper-triangular mask so position i only attends to 0 … i.
        Shape (L, L), dtype float,  -inf where masked.
        """
        mask = torch.triu(
            torch.full((L, L), float('-inf'), device=device), diagonal=1
        )
        return mask

    def forward(
        self,
        tokens:       torch.Tensor,   # (B, L, n_features, max_frames)
        subject_idx:  torch.Tensor,   # (B,)
        key_pad_mask: torch.Tensor,   # (B, L)  True = padding
    ) -> torch.Tensor:
        """
        Returns
        -------
        logits : (B, L, vocab_size)
        """
        B, L, F, T = tokens.shape

        # ── Encode each word independently: (B*L, F, T) → (B*L, d_model) ─────
        flat_tokens   = tokens.view(B * L, F, T)
        word_repr     = self.word_encoder(flat_tokens)      # (B*L, d_model)
        word_repr     = word_repr.view(B, L, self.d_model)  # (B, L, d_model)

        # ── Add subject embedding ─────────────────────────────────────────────
        if self.subject_emb is not None:
            subj = self.subject_emb(subject_idx)            # (B, d_model)
            word_repr = word_repr + subj.unsqueeze(1)       # broadcast over L

        # (No positional encoding — position is not a valid signal when all
        #  subjects hear the same fixed-order stimulus.)

        # ── Causal mask + padding mask ────────────────────────────────────────
        causal = self._causal_mask(L, tokens.device)        # (L, L)

        # TransformerEncoder expects:
        #   src_mask          : (L, L)       or (B*n_heads, L, L)
        #   src_key_padding_mask : (B, L)   True = ignore
        context = self.transformer(
            word_repr,
            mask                 = causal,
            src_key_padding_mask = key_pad_mask,
        )                                                   # (B, L, d_model)

        return self.classifier(context)                     # (B, L, vocab_size)


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def _train_one_epoch(
    model:       CausalWordTransformer,
    loader:      DataLoader,
    optimizer:   optim.Optimizer,
    criterion:   nn.Module,
    device:      str,
    pad_label:   int = 0,
):
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for batch in loader:
        tokens      = batch['tokens'].to(device)         # (B, L, F, T)
        labels      = batch['labels'].to(device)         # (B, L)
        subject_idx = batch['subject_idx'].to(device)
        key_pad     = batch['key_pad_mask'].to(device)

        logits = model(tokens, subject_idx, key_pad)     # (B, L, V)

        # Flatten and mask out padding positions
        B, L, V = logits.shape
        logits_flat = logits.view(B * L, V)
        labels_flat = labels.view(B * L)
        active      = labels_flat != pad_label           # non-pad positions

        loss = criterion(logits_flat[active], labels_flat[active])

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def _evaluate(
    model:     CausalWordTransformer,
    loader:    DataLoader,
    device:    str,
    vocab_size: int,
    pad_label: int = 0,
) -> Tuple[float, float, float, List[int], List[int], np.ndarray]:
    """
    Returns
    -------
    top1_acc, top5_acc, macro_f1, y_true, y_pred, logits_all (N, vocab_size)
    """
    model.eval()
    all_true   = []
    all_pred   = []
    all_logits = []

    for batch in loader:
        tokens      = batch['tokens'].to(device)
        labels      = batch['labels'].to(device)
        subject_idx = batch['subject_idx'].to(device)
        key_pad     = batch['key_pad_mask'].to(device)

        logits   = model(tokens, subject_idx, key_pad)   # (B, L, V)
        B, L, V  = logits.shape

        logits_f = logits.view(B * L, V)
        labels_f = labels.view(B * L)
        active   = labels_f != pad_label

        lf_active = logits_f[active]
        ll_active = labels_f[active]

        pred = lf_active.argmax(dim=1)
        all_true.extend(ll_active.cpu().tolist())
        all_pred.extend(pred.cpu().tolist())
        all_logits.append(lf_active.cpu().numpy())

    logits_np  = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, vocab_size))
    y_true_arr = np.array(all_true)
    y_pred_arr = np.array(all_pred)

    if len(y_true_arr) == 0:
        return 0.0, 0.0, 0.0, [], [], logits_np

    top1 = (y_pred_arr == y_true_arr).mean()

    k         = min(5, vocab_size)
    top5_hits = 0
    for i, lt in enumerate(all_true):
        if len(all_logits) > 0:
            top5_idx = np.argsort(logits_np[i])[::-1][:k]
            if lt in top5_idx:
                top5_hits += 1
    top5 = top5_hits / max(len(all_true), 1)

    macro_f1 = f1_score(all_true, all_pred, average='macro', zero_division=0)

    return top1, top5, macro_f1, all_true, all_pred, logits_np


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

class SequentialWordDecoder:
    """
    End-to-end sequential word decoding with GroupKFold CV.

    Uses the already-built MultiSubjectWordPooler's vocabulary and
    filtered segments — no duplicate preprocessing.

    Parameters
    ----------
    pooler  : fitted MultiSubjectWordPooler  (after build_dataset())
    config  : SeqConfig
    verbose : int

    Usage
    -----
        decoder = SequentialWordDecoder(pooler, config=SeqConfig())
        results = decoder.run_cv()
        decoder.plot_results(results)
    """

    def __init__(self, pooler, config: Optional[SeqConfig] = None,
                 verbose: int = 1):
        if not pooler.all_segments:
            raise RuntimeError(
                "pooler.build_dataset() must be called before "
                "SequentialWordDecoder."
            )

        self.pooler   = pooler
        self.config   = config or SeqConfig()
        self.verbose  = verbose
        self.vocab    = pooler.vocab
        self.word2idx = pooler.word2idx
        self.idx2word = pooler.idx2word

        # Subject → integer index mapping
        all_sids        = sorted(pooler._subject_segments.keys())
        self.subject2idx = {sid: i for i, sid in enumerate(all_sids)}
        self.n_subjects  = len(all_sids)

        # Resolve feature dimension — use pooler.n_features which is set by
        # build_dataset() AFTER channel pooling.  Never read from seg.features
        # directly here because (a) pooler.n_features is always correct and
        # (b) if build_dataset() hasn't been called yet it will raise a clear error.
        if not hasattr(pooler, 'n_features') or pooler.n_features == 0:
            raise RuntimeError(
                "pooler.n_features is 0 — call pooler.build_dataset() before "
                "creating SequentialWordDecoder."
            )
        self.n_features = pooler.n_features

        # Build sentences (done once, all subjects)
        self.sentences: List[Sentence] = []
        self._build_sentences()

        self._log(f"\n✓ SequentialWordDecoder ready")
        self._log(f"  Sentences : {len(self.sentences)}")
        self._log(f"  Subjects  : {self.n_subjects}")
        self._log(f"  Vocab     : {len(self.vocab)}")
        self._log(f"  n_features: {self.n_features}")

    # ─────────────────────────────────────────────────────────────────────────
    # SENTENCE CONSTRUCTION
    # ─────────────────────────────────────────────────────────────────────────

    def _build_sentences(self):
        """
        Group each subject's filtered segments into sentences.

        Segments are already filtered and channel-pooled by the
        MultiSubjectWordPooler.  We rely on the onset timestamps to
        determine sentence boundaries.
        """
        self._log("\n  Building sentence sequences ...")

        sent_id   = 0
        all_sents = []

        # Group pooler.all_segments by subject_id
        from collections import defaultdict
        by_subject = defaultdict(list)
        for seg in self.pooler.all_segments:
            by_subject[seg.subject_id].append(seg)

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
            all_sents.extend(sents)
            sent_id += len(sents)
            self._log(f"    sub-{sid}  →  {len(sents)} sentences  "
                      f"({sum(len(s.word_labels) for s in sents)} words)")

        self.sentences = all_sents

        # Statistics
        lengths = [len(s.word_labels) for s in self.sentences]
        self._log(f"  Total sentences : {len(self.sentences)}")
        self._log(f"  Words per sent  : "
                  f"mean={np.mean(lengths):.1f}  "
                  f"min={min(lengths)}  max={max(lengths)}")

    # ─────────────────────────────────────────────────────────────────────────
    # CROSS-VALIDATION
    # ─────────────────────────────────────────────────────────────────────────

    def run_cv(self) -> SeqResults:
        """
        GroupKFold cross-validation over sentences.
        Groups = subject_id  →  no sentence from a held-out subject
        appears in training.

        Returns
        -------
        SeqResults
        """
        self._log("\n" + "=" * 65)
        self._log("SEQUENTIAL TRANSFORMER — GroupKFold CV")
        self._log("=" * 65)

        vocab_size = len(self.vocab)
        chance     = 1.0 / vocab_size
        cfg        = self.config

        self._log(f"  Vocab size         : {vocab_size}")
        self._log(f"  Chance level       : {chance*100:.2f}%")
        self._log(f"  Sentences          : {len(self.sentences)}")
        self._log(f"  d_model            : {cfg.d_model}")
        self._log(f"  n_layers           : {cfg.n_layers}")
        self._log(f"  n_heads            : {cfg.n_heads}")
        self._log(f"  sentence_gap_sec   : {cfg.sentence_gap_sec}")
        self._log(f"  max_sentence_len   : {cfg.max_sentence_len}")
        self._log(f"  subject_embedding  : {cfg.use_subject_embedding}")

        # Build group array (one entry per sentence = subject integer index)
        sent_subjects = np.array([s.subject_idx for s in self.sentences])

        n_unique = len(np.unique(sent_subjects))
        n_splits = min(cfg.n_cv_folds, n_unique)
        if n_splits < cfg.n_cv_folds:
            self._log(f"  ⚠  n_cv_folds reduced to {n_splits}")

        gkf = GroupKFold(n_splits=n_splits)

        fold_f1s, fold_accs, fold_top5s = [], [], []
        all_true, all_pred = [], []

        for fold_idx, (train_sent_idx, val_sent_idx) in enumerate(
            gkf.split(sent_subjects, sent_subjects, groups=sent_subjects),
            start=1
        ):
            val_subj = np.unique(sent_subjects[val_sent_idx])
            self._log(f"\n  Fold {fold_idx}/{n_splits}  "
                      f"— val subjects: {list(val_subj)}")
            self._log(f"    train sentences={len(train_sent_idx)}  "
                      f"val sentences={len(val_sent_idx)}")

            train_sents = [self.sentences[i] for i in train_sent_idx]
            val_sents   = [self.sentences[i] for i in val_sent_idx]

            # ── Class weights from training fold ──────────────────────────────
            train_labels = [lbl for s in train_sents for lbl in s.word_labels]
            if cfg.use_class_weights and len(set(train_labels)) > 1:
                classes = np.unique(train_labels)
                cw = compute_class_weight(
                    'balanced', classes=classes, y=np.array(train_labels)
                )
                weight_tensor = torch.zeros(vocab_size, dtype=torch.float32)
                weight_tensor[classes] = torch.tensor(cw, dtype=torch.float32)
                weight_tensor = weight_tensor.to(cfg.device)
            else:
                weight_tensor = None

            criterion = nn.CrossEntropyLoss(
                weight=weight_tensor, ignore_index=0   # ignore <pad>
            )

            # ── DataLoaders ───────────────────────────────────────────────────
            train_loader = DataLoader(
                SentenceDataset(train_sents),
                batch_size  = cfg.batch_size,
                shuffle     = True,
                collate_fn  = collate_sentences,
                num_workers = 0,
            )
            val_loader = DataLoader(
                SentenceDataset(val_sents),
                batch_size  = cfg.batch_size,
                shuffle     = False,
                collate_fn  = collate_sentences,
                num_workers = 0,
            )

            # ── Model + optimiser ─────────────────────────────────────────────
            model = CausalWordTransformer(
                n_features = self.n_features,
                vocab_size = vocab_size,
                n_subjects = self.n_subjects,
                config     = cfg,
            ).to(cfg.device)

            optimizer = optim.AdamW(
                model.parameters(),
                lr           = cfg.learning_rate,
                weight_decay = cfg.weight_decay,
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cfg.num_epochs, eta_min=1e-5
            )

            # ── Training ──────────────────────────────────────────────────────
            best_f1    = 0.0
            best_state = None

            for epoch in range(1, cfg.num_epochs + 1):
                loss = _train_one_epoch(
                    model, train_loader, optimizer, criterion, cfg.device
                )
                scheduler.step()

                if epoch % 5 == 0 or epoch == cfg.num_epochs:
                    t1, t5, f1, _, _, _ = _evaluate(
                        model, val_loader, cfg.device, vocab_size
                    )
                    self._log(f"    ep{epoch:02d}  loss={loss:.4f}  "
                              f"acc={t1*100:.1f}%  macro-F1={f1*100:.1f}%")
                    if f1 > best_f1:
                        best_f1    = f1
                        best_state = {k: v.cpu().clone()
                                      for k, v in model.state_dict().items()}

            # ── Evaluation with best checkpoint ───────────────────────────────
            if best_state is not None:
                model.load_state_dict(
                    {k: v.to(cfg.device) for k, v in best_state.items()}
                )

            top1, top5, macro_f1, fold_true, fold_pred, _ = _evaluate(
                model, val_loader, cfg.device, vocab_size
            )

            fold_f1s.append(macro_f1)
            fold_accs.append(top1)
            fold_top5s.append(top5)
            all_true.extend(fold_true)
            all_pred.extend(fold_pred)

            self._log(f"  → Fold {fold_idx} final  "
                      f"acc={top1*100:.2f}%  "
                      f"macro-F1={macro_f1*100:.2f}%  "
                      f"top-5={top5*100:.2f}%")

        results = SeqResults(
            fold_f1s  = fold_f1s,
            fold_accs = fold_accs,
            fold_top5s= fold_top5s,
            y_true    = all_true,
            y_pred    = all_pred,
            idx2word  = self.idx2word,
        )
        results.summary(chance)
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # VISUALISATION
    # ─────────────────────────────────────────────────────────────────────────

    def plot_results(
        self,
        results: SeqResults,
        comparison_results=None,   # optional ComparisonResults from strategies
        top_n_words: int = 20,     # how many best/worst words to show
        save_path: Optional[str] = None,
    ):
        """
        Two-row, five-panel figure — readable at any vocabulary size.

        Row 1 (top):
          [A] Per-fold macro-F1 curves  (SeqTransformer + baselines)
          [B] Per-fold top-1 / top-5 accuracy
          [C] Summary bar chart  (macro-F1 mean ± SD, all models)

        Row 2 (bottom):
          [D] Top-N best decoded words  (highest per-word F1)
          [E] Top-N worst decoded words (lowest per-word F1)

        Parameters
        ----------
        top_n_words : int
            Number of words to show in each of panels D and E.
            Default 20 — keeps labels readable regardless of vocab size.
        """
        chance     = 1.0 / len(self.vocab)
        folds      = np.arange(1, len(results.fold_f1s) + 1)
        pw         = results.per_word_f1()          # sorted best → worst
        colors_bl  = {
            'CNN (class-weighted)': 'steelblue',
            'LR (balanced)'       : 'mediumseagreen',
            'Late Fusion'         : 'mediumpurple',
        }

        fig = plt.figure(figsize=(22, 11))
        fig.suptitle(
            f"Sequential Transformer — Causal Context Decoding\n"
            f"d_model={self.config.d_model}  layers={self.config.n_layers}  "
            f"heads={self.config.n_heads}  gap={self.config.sentence_gap_sec}s  "
            f"max_ctx={self.config.max_sentence_len} words  |  "
            f"vocab={len(self.vocab)-2}  chance={chance*100:.2f}%",
            fontsize=13, fontweight='bold',
        )

        gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
        ax_f1   = fig.add_subplot(gs[0, 0])
        ax_acc  = fig.add_subplot(gs[0, 1])
        ax_bar  = fig.add_subplot(gs[0, 2])
        ax_best = fig.add_subplot(gs[1, 0:2])   # wide panel for best words
        ax_wrst = fig.add_subplot(gs[1, 2])     # worst words

        # ── Panel A: per-fold macro-F1 ────────────────────────────────────────
        ax_f1.plot(folds, np.array(results.fold_f1s) * 100,
                   'o-', color='darkorange', linewidth=2.2, markersize=7,
                   label=f'SeqTransformer  {results.macro_f1_mean*100:.1f}%')

        if comparison_results is not None:
            for res in [comparison_results.baseline_cnn,
                        comparison_results.baseline_lr]:
                if res and len(res.fold_f1s) == len(folds):
                    col = colors_bl.get(res.name, 'grey')
                    ax_f1.plot(folds, np.array(res.fold_f1s) * 100,
                               '--', linewidth=1.5, color=col, alpha=0.75,
                               label=f'{res.name}  {res.macro_f1_mean*100:.1f}%')

        ax_f1.axhline(chance * 100, color='grey', linestyle=':', linewidth=1.2,
                      label=f'Chance {chance*100:.2f}%')
        ax_f1.set_xlabel('Fold (held-out subjects)')
        ax_f1.set_ylabel('Macro-F1 (%)')
        ax_f1.set_title('Per-fold Macro-F1', fontweight='bold')
        ax_f1.legend(fontsize=8, loc='upper left')
        ax_f1.grid(alpha=0.3)
        ax_f1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

        # ── Panel B: per-fold top-1 + top-5 accuracy ─────────────────────────
        ax_acc.plot(folds, np.array(results.fold_accs)  * 100,
                    'o-', color='darkorange', linewidth=2.2, markersize=7,
                    label=f'Top-1  {results.acc_mean*100:.1f}%')
        ax_acc.plot(folds, np.array(results.fold_top5s) * 100,
                    's--', color='darkorange', linewidth=1.6, markersize=5,
                    alpha=0.6, label=f'Top-5  {results.top5_mean*100:.1f}%')
        ax_acc.axhline(chance * 100, color='grey', linestyle=':', linewidth=1.2,
                       label=f'Chance {chance*100:.2f}%')
        ax_acc.set_xlabel('Fold')
        ax_acc.set_ylabel('Accuracy (%)')
        ax_acc.set_title('Per-fold Accuracy', fontweight='bold')
        ax_acc.legend(fontsize=8)
        ax_acc.grid(alpha=0.3)
        ax_acc.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

        # ── Panel C: summary bar chart ────────────────────────────────────────
        model_names = ['SeqTransformer']
        bar_means   = [results.macro_f1_mean * 100]
        bar_stds    = [results.macro_f1_std  * 100]
        bar_colors  = ['darkorange']

        if comparison_results is not None:
            for res in [comparison_results.baseline_lr,
                        comparison_results.baseline_cnn,
                        comparison_results.late_fusion]:
                if res is not None:
                    short = (res.name.replace('(class-weighted)', '')
                                     .replace('(balanced)', '')
                                     .replace('Late Fusion', 'LateFusion')
                                     .strip())
                    model_names.append(short)
                    bar_means.append(res.macro_f1_mean * 100)
                    bar_stds.append(res.macro_f1_std   * 100)
                    bar_colors.append(colors_bl.get(res.name, 'mediumpurple'))

        x    = np.arange(len(model_names))
        bars = ax_bar.bar(x, bar_means, 0.65, yerr=bar_stds, capsize=7,
                          color=bar_colors, edgecolor='black', alpha=0.88)
        ax_bar.axhline(chance * 100, color='grey', linestyle='--', linewidth=1.2,
                       label=f'Chance ({chance*100:.2f}%)')
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(model_names, rotation=25, ha='right', fontsize=9)
        ax_bar.set_ylabel('Macro-F1 (%)')
        ax_bar.set_title('Macro-F1 — All Models', fontweight='bold')
        ax_bar.legend(fontsize=8)
        ax_bar.grid(alpha=0.3, axis='y')
        for bar, m, s in zip(bars, bar_means, bar_stds):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, m + s + 0.2,
                        f'{m:.1f}%', ha='center', va='bottom',
                        fontsize=8, fontweight='bold')

        # ── Panel D: top-N best decoded words ─────────────────────────────────
        n_show   = min(top_n_words, len(pw))
        best     = pw.head(n_show)
        norm     = plt.Normalize(vmin=0, vmax=max(pw.values) or 1)
        cmap     = plt.cm.RdYlGn

        bar_h = ax_best.barh(
            best.index[::-1], best.values[::-1] * 100,
            color=[cmap(norm(v)) for v in best.values[::-1]],
            edgecolor='white', linewidth=0.4,
        )
        ax_best.axvline(chance * 100, color='crimson', linestyle='--',
                        linewidth=1.4, label=f'Chance ({chance*100:.2f}%)')
        # Annotate each bar with its F1 value
        for i, (word, val) in enumerate(zip(best.index[::-1], best.values[::-1])):
            ax_best.text(val * 100 + 0.3, i, f'{val*100:.1f}%',
                         va='center', fontsize=8)
        ax_best.set_xlabel('F1 (%)', fontsize=10)
        ax_best.set_title(f'Top-{n_show} best decoded words', fontweight='bold')
        ax_best.tick_params(axis='y', labelsize=9)
        ax_best.legend(fontsize=8)
        ax_best.grid(alpha=0.3, axis='x')
        ax_best.set_xlim(0, max(best.values) * 120)

        # ── Panel E: top-N worst decoded words ────────────────────────────────
        worst  = pw.tail(n_show).sort_values()
        bar_hw = ax_wrst.barh(
            worst.index[::-1], worst.values[::-1] * 100,
            color=[cmap(norm(v)) for v in worst.values[::-1]],
            edgecolor='white', linewidth=0.4,
        )
        ax_wrst.axvline(chance * 100, color='crimson', linestyle='--',
                        linewidth=1.4, label=f'Chance ({chance*100:.2f}%)')
        for i, (word, val) in enumerate(zip(worst.index[::-1], worst.values[::-1])):
            ax_wrst.text(val * 100 + 0.1, i, f'{val*100:.1f}%',
                         va='center', fontsize=8)
        ax_wrst.set_xlabel('F1 (%)', fontsize=10)
        ax_wrst.set_title(f'Top-{n_show} worst decoded words', fontweight='bold')
        ax_wrst.tick_params(axis='y', labelsize=9)
        ax_wrst.legend(fontsize=8)
        ax_wrst.grid(alpha=0.3, axis='x')
        ax_wrst.set_xlim(0, max(best.values) * 120)   # same scale as best panel

        # Add a shared colorbar for the word panels
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=[ax_best, ax_wrst],
                            fraction=0.015, pad=0.01)
        cbar.set_label('Per-word F1', fontsize=9)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Figure saved → {save_path}")
        plt.show()

    def plot_confusion_matrix(
        self,
        results:   SeqResults,
        max_words: int = 30,
        save_path: Optional[str] = None,
    ):
        """
        Confusion matrix for the sequential transformer.

        Shows the top ``max_words`` most active classes (row + column
        activity), row-normalised so each cell = recall for that class.

        Parameters
        ----------
        max_words : int   — maximum words to display (default 30)
        save_path : str or None
        """
        from collections import Counter
        from sklearn.metrics import confusion_matrix as sk_cm

        if not results.y_true:
            print("⚠  No predictions — run run_cv() first.")
            return

        # Select top-N most active labels
        counts     = Counter(results.y_true)
        top_labels = [lab for lab, _ in counts.most_common(max_words)]
        top_labels = sorted(top_labels)
        label_names = [self.idx2word.get(i, str(i)) for i in top_labels]
        n_show      = len(top_labels)

        cm = sk_cm(results.y_true, results.y_pred, labels=top_labels)

        # Row-normalise
        cm_norm  = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm /= row_sums

        cell = max(5.0, n_show * 0.22)
        fig, ax = plt.subplots(figsize=(cell + 1, cell))
        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1,
                       interpolation='nearest', aspect='auto')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Recall')

        fs = max(5, min(9, 200 // n_show))
        ax.set_xticks(range(n_show))
        ax.set_xticklabels(label_names, rotation=90, fontsize=fs)
        ax.set_yticks(range(n_show))
        ax.set_yticklabels(label_names, fontsize=fs)
        ax.set_xlabel('Predicted', fontsize=10)
        ax.set_ylabel('True',      fontsize=10)
        ax.set_title(
            f"Confusion Matrix — Sequential Transformer\n"
            f"macro-F1={results.macro_f1_mean*100:.1f}%  "
            f"acc={results.acc_mean*100:.1f}%  "
            f"top-{n_show} of {len(self.vocab)-2} words",
            fontweight='bold', fontsize=12,
        )

        if n_show <= 20:
            for i in range(n_show):
                val = cm_norm[i, i]
                ax.text(i, i, f'{val:.0%}',
                        ha='center', va='center', fontsize=6,
                        color='white' if val > 0.5 else 'black',
                        fontweight='bold')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Confusion matrix saved → {save_path}")
        plt.show()

    def plot_sentence_statistics(self, save_path: Optional[str] = None):
        """
        Shows sentence length distribution and words-per-subject breakdown.
        Useful for understanding what context the transformer actually sees.
        """
        lengths     = [len(s.word_labels) for s in self.sentences]
        subj_counts = {}
        for s in self.sentences:
            subj_counts[s.subject_id] = subj_counts.get(s.subject_id, 0) + 1

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Sentence Structure — Sequential Decoder Input',
                     fontsize=13, fontweight='bold')

        # Sentence length distribution
        ax = axes[0]
        ax.hist(lengths, bins=range(1, max(lengths) + 2),
                color='darkorange', edgecolor='white', alpha=0.85)
        ax.axvline(np.mean(lengths), color='crimson', linestyle='--',
                   linewidth=1.8,
                   label=f'mean={np.mean(lengths):.1f} words')
        ax.set_xlabel('Words per sentence')
        ax.set_ylabel('# sentences')
        ax.set_title('Sentence length distribution')
        ax.legend();  ax.grid(alpha=0.3)

        # Sentences per subject
        ax = axes[1]
        sids = sorted(subj_counts.keys())
        ax.bar(sids, [subj_counts[s] for s in sids],
               color='steelblue', edgecolor='white')
        ax.set_xlabel('Subject')
        ax.set_ylabel('# sentences')
        ax.set_title('Sentences per subject')
        ax.tick_params(axis='x', rotation=90)
        ax.grid(alpha=0.3, axis='y')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Sentence stats saved → {save_path}")
        plt.show()

    # ─────────────────────────────────────────────────────────────────────────
    def _log(self, msg: str):
        if self.verbose >= 1:
            print(msg)


# ─────────────────────────────────────────────────────────────────────────────
