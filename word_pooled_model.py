"""
Multi-Subject Pooled Word Model — Strategy (cross-subject)
=============================================================

*** This python file was checked and commented using Generative AI and code assistance ***

Extends word_by_word_model.py to:
  1. Extract word segments from ALL subjects independently.
  2. Filter rare words **per subject** (MIN_WORD_FREQ_PER_SUBJECT).
  3. Pool all subjects' segments into a single dataset.
  4. Filter the global vocabulary (MIN_WORD_FREQ_GLOBAL).
  5. Train ONE shared LR + SimpleCNN model with GroupKFold where
     groups = subject_id  →  no subject leaks across folds.

Key configurable knobs (top-level constants and MultiSubjectConfig):
    MIN_WORD_FREQ_PER_SUBJECT : int  — default 3
        Words that appear < N times in a single subject's data are
        dropped BEFORE pooling.  Set to 1 to keep everything.
    MIN_WORD_FREQ_GLOBAL : int  — default 5
        Words that appear < N times across ALL subjects combined are
        dropped AFTER pooling.  Set to 1 to keep everything.

Usage
-----
    from word_pooled_model import MultiSubjectWordPooler, MultiSubjectConfig

    config = MultiSubjectConfig(
        min_word_freq_per_subject=3,   # ← the main knob
        min_word_freq_global=5,
    )
    pooler = MultiSubjectWordPooler(config=config)

    for subject in subjects:
        pooler.add_subject(
            subject_id=subject,
            word_segments=segments,   # list[WordSegment]
        )

    X, y, groups = pooler.build_dataset()
    results = pooler.run_strategy_a(X, y, groups)
    pooler.plot_results(results)
"""

# ── Standard library ──────────────────────────────────────────────────────────
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

warnings.filterwarnings('ignore')

# ── Scientific stack ──────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── ML ────────────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# ── Re-use single-subject building blocks ─────────────────────────────────────
from word_by_word_model import (
    DUTCH_STOPWORDS,
    ModelConfig,
    SimpleCNN,
    StrategyAResults,
    WordDataset,
    WordSegment,
)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURABLE FREQUENCY THRESHOLDS  — change these two lines to experiment
# ─────────────────────────────────────────────────────────────────────────────
MIN_WORD_FREQ_PER_SUBJECT: int = 3   # drop if word appears < N times per subject
MIN_WORD_FREQ_GLOBAL: int = 5        # drop if word appears < N times globally


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MultiSubjectConfig(ModelConfig):
    """
    Extends ModelConfig with multi-subject frequency filtering and
    cross-subject feature normalisation.

    Attributes
    ----------
    min_word_freq_per_subject : int
        A word is dropped from a subject's contribution if it appears
        fewer than this many times in *that subject's* word list.
        Default: 3.  Set to 1 to disable per-subject filtering.

    min_word_freq_global : int
        After pooling all subjects, a word is dropped from the shared
        vocabulary if it appears fewer than this many times in the
        combined dataset.
        Default: 5.  Set to 1 to disable global filtering.

    n_cv_folds : int
        Number of GroupKFold folds (groups = subjects).
        Default: 5.

    channel_pool_mode : str
        Strategy for handling variable channel counts across subjects.
        'mean'  — average across channels  (default, recommended)
        'max'   — take max across channels
        'none'  — raise an error if dims differ (original behaviour)

    n_context_features : int
        Number of temporal context features per channel produced by
        stackFeatures, i.e.  2 * modelOrder + 1.
        Default: 9  (modelOrder=4 → 2×4+1 = 9).
        Used when channel_pool_mode != 'none' to reshape the feature
        matrix before pooling.  If None, it is inferred automatically
        as the GCD of all subjects' feature dimensions.

    use_class_weights : bool
        If True, compute per-class inverse-frequency weights from the
        training fold and pass them to CrossEntropyLoss.
        Default: True.

    remove_stopwords : bool
        If True (default), remove Dutch function words from each
        subject's segments before frequency filtering.
        Mirrors Stage 2 of the original iEEG2WordModel pipeline.

    extra_stopwords : set or None
        Additional words to treat as stopwords on top of the built-in
        DUTCH_STOPWORDS list.  E.g. {'pippi', 'annika'} to remove
        proper nouns specific to your stimulus.
    """
    min_word_freq_per_subject: int = MIN_WORD_FREQ_PER_SUBJECT
    min_word_freq_global: int      = MIN_WORD_FREQ_GLOBAL
    n_cv_folds: int                = 5
    channel_pool_mode: str         = 'mean'   # 'mean' | 'max' | 'none'
    n_context_features: int        = 9        # 2*modelOrder+1; None → auto
    use_class_weights: bool        = True     # weighted CrossEntropyLoss for CNN
    remove_stopwords: bool         = True     # Stage 0: Dutch stopword removal
    extra_stopwords: Optional[set] = None     # additional words to treat as stopwords


# ─────────────────────────────────────────────────────────────────────────────
# EXTENDED WORD SEGMENT WITH SUBJECT METADATA
# ─────────────────────────────────────────────────────────────────────────────

class SubjectWordSegment(WordSegment):
    """WordSegment decorated with subject_id."""

    def __init__(self, subject_id: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.subject_id = subject_id

    def __repr__(self):
        return (f"SubjectWordSegment(sub={self.subject_id}, "
                f"'{self.text}', {self.onset:.2f}s–{self.offset:.2f}s, "
                f"{self.n_frames} frames)")


# ─────────────────────────────────────────────────────────────────────────────
# per-subject word-frequency filter
# ─────────────────────────────────────────────────────────────────────────────

def filter_segments_by_subject_freq(
    segments: List[WordSegment],
    min_freq: int,
    subject_id: str = "?",
    verbose: bool = True,
) -> List[WordSegment]:
    """
    Drop segments whose word appears fewer than `min_freq` times
    within this subject's list.

    Parameters
    ----------
    segments  : list of WordSegment from ONE subject
    min_freq  : minimum occurrences required (per subject)
    subject_id: label for logging
    verbose   : print statistics

    Returns
    -------
    filtered list of WordSegment
    """
    if min_freq <= 1:
        return segments                                 # no filtering

    counts  = pd.Series([s.text for s in segments]).value_counts()
    keep    = set(counts[counts >= min_freq].index)
    kept    = [s for s in segments if s.text in keep]
    dropped = len(segments) - len(kept)

    if verbose:
        print(f"  sub-{subject_id}  |  per-subject freq≥{min_freq}  :  "
              f"{len(segments)} → {len(kept)} segs  "
              f"(-{dropped} segs,  -{len(set(counts.index)-keep)} unique words)")
    return kept



# ─────────────────────────────────────────────────────────────────────────────
# Dutch stopword removal — mirrors Stage 2 of iEEG2WordModel pipeline
# ─────────────────────────────────────────────────────────────────────────────

def filter_segments_by_stopwords(
    segments: List[WordSegment],
    extra_stopwords: Optional[set] = None,
    subject_id: str = "?",
    verbose: bool = True,
) -> List[WordSegment]:
    """
    Remove segments whose word text is a Dutch stopword.

    Mirrors ``iEEG2WordModel.remove_dutch_stopwords()`` exactly, but
    operates on a list of WordSegment objects instead of a DataFrame.

    Parameters
    ----------
    segments        : list of WordSegment from ONE subject
    extra_stopwords : optional additional words to treat as stopwords
    subject_id      : label for logging
    verbose         : print statistics

    Returns
    -------
    filtered list of WordSegment (stopword segments removed)
    """
    stopwords = DUTCH_STOPWORDS.copy()
    if extra_stopwords:
        stopwords |= {w.lower() for w in extra_stopwords}

    kept          = [s for s in segments if s.text.lower() not in stopwords]
    removed_segs  = len(segments) - len(kept)
    removed_types = {s.text for s in segments if s.text.lower() in stopwords}

    if verbose:
        print(f"  sub-{subject_id}  |  stopword removal          :  "
              f"{len(segments)} → {len(kept)} segs  "
              f"(-{removed_segs} segs,  -{len(removed_types)} unique stopwords removed: "
              f"{sorted(removed_types)[:8]}"
              f"{'…' if len(removed_types) > 8 else ''})")
    return kept



def _infer_n_context(feat_dims: set) -> int:
    """

    For stackFeatures(modelOrder=4, stepSize=5):
        n_features = n_channels × (2×4+1) = n_channels × 9
        GCD({n_ch_A×9, n_ch_B×9, ...}) = 9 
    """
    from math import gcd
    from functools import reduce
    g = reduce(gcd, feat_dims)
    return g


def channel_pool_features(
    features: np.ndarray,
    n_context: int,
    mode: str = 'mean',
) -> np.ndarray:
    """
    Collapse the channel dimension of a stacked-feature matrix.

    stackFeatures produces shape  (n_frames, n_channels × n_context)
    where n_context = 2 × modelOrder + 1.

    This function reshapes to  (n_frames, n_channels, n_context)
    and pools across the channel axis, returning  (n_frames, n_context).

    Parameters
    ----------
    features  : ndarray  (n_frames, n_channels × n_context)
    n_context : int      number of temporal-context features per channel
                         = 2 × modelOrder + 1   (default modelOrder=4 → 9)
    mode      : 'mean' | 'max'

    Returns
    -------
    ndarray  (n_frames, n_context)

    Raises
    ------
    ValueError if features.shape[1] is not divisible by n_context.
    """
    n_frames, total = features.shape
    if total % n_context != 0:
        raise ValueError(
            f"feature dim {total} is not divisible by n_context={n_context}. "
            f"Check that n_context_features matches your stackFeatures settings "
            f"(n_context = 2 × modelOrder + 1)."
        )
    n_channels = total // n_context
    reshaped   = features.reshape(n_frames, n_channels, n_context)
    if mode == 'mean':
        return reshaped.mean(axis=1)          # (n_frames, n_context)
    elif mode == 'max':
        return reshaped.max(axis=1)
    else:
        raise ValueError(f"Unknown channel_pool_mode '{mode}'. Use 'mean' or 'max'.")



class MultiSubjectWordPooler:
    """
    Pools word segments from multiple subjects and trains a single
    LR + SimpleCNN model with leave-one-subject-out cross-validation.

    Workflow
    --------
    1. Call ``add_subject()`` for every subject.
    2. Call ``build_dataset()``  →  X, y, groups, label_encoder.
    3. Call ``run_strategy_a()``  →  StrategyAResults.
    4. Call ``plot_results()``   →  figures.

    Frequency filtering
    -------------------
    Three-stage filtering mirrors iEEG2WordModel.load_word_annotations():

      Stage 0 (per-subject) — ``remove_stopwords`` / ``extra_stopwords``
          Removes Dutch function words before anything else.
          Applied inside ``add_subject()``.

      Stage A (per-subject) — ``min_word_freq_per_subject``
          Drops words that appear < N times in a single subject's data.
          Applied inside ``add_subject()`` after stopword removal.

      Stage B (global) — ``min_word_freq_global``
          Drops words that appear < N times across ALL subjects combined.
          Applied inside ``build_dataset()``.
    """

    def __init__(self, config: Optional[MultiSubjectConfig] = None,
                 verbose: int = 1):
        self.config  = config or MultiSubjectConfig()
        self.verbose = verbose

        # Raw storage — populated by add_subject()
        self._subject_segments: Dict[str, List[SubjectWordSegment]] = {}

        # Per-subject filtering stats — populated by add_subject()
        # Each entry: {'raw': [...texts], 'after_stop': [...texts], 'after_freq': [...texts]}
        self._filter_stats: Dict[str, Dict[str, List[str]]] = {}

        # Built by build_dataset()
        self.all_segments:  List[SubjectWordSegment] = []
        self.vocab:         List[str]                = []
        self.word2idx:      Dict[str, int]           = {}
        self.idx2word:      Dict[int, str]           = {}
        self.label_encoder: Optional[LabelEncoder]  = None
        self.n_features:    int                      = 0   # set by build_dataset()

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC: add one subject
    # ─────────────────────────────────────────────────────────────────────────

    def add_subject(
        self,
        subject_id: str,
        word_segments: List[WordSegment],
    ) -> int:
        """
        Register word segments from one subject.

        Three-stage filtering mirrors iEEG2WordModel.load_word_annotations():

          Stage 0 — Dutch stopword removal  (if config.remove_stopwords=True)
              Removes function words, determiners, auxiliaries, etc.
              Uses DUTCH_STOPWORDS + config.extra_stopwords.

          Stage A — per-subject frequency filter
              Words appearing < config.min_word_freq_per_subject times
              in THIS subject's list are discarded.

        Stage B (global) runs later in build_dataset().

        Parameters
        ----------
        subject_id    : str  — unique identifier, e.g. '01'
        word_segments : list[WordSegment]  — from iEEG2WordModel

        Returns
        -------
        int  — number of segments kept after both per-subject filters
        """
        if self.verbose >= 1:
            print(f"\n  [add_subject] sub-{subject_id}  "
                  f"({len(word_segments)} raw segs  |  "
                  f"{pd.Series([s.text for s in word_segments]).nunique()} unique words)")

        raw_texts = [s.text for s in word_segments]

        # ── Stage 1 → 2: Dutch stopword removal ──────────────────────────────
        if self.config.remove_stopwords:
            after_stop = filter_segments_by_stopwords(
                word_segments,
                extra_stopwords=self.config.extra_stopwords,
                subject_id=subject_id,
                verbose=self.verbose >= 1,
            )
        else:
            after_stop = word_segments
            if self.verbose >= 1:
                print(f"  sub-{subject_id}  |  stopword removal : skipped "
                      f"(remove_stopwords=False)")

        after_stop_texts = [s.text for s in after_stop]

        # ── Stage 2 → 3: per-subject frequency filter ─────────────────────────
        kept = filter_segments_by_subject_freq(
            after_stop,
            min_freq=self.config.min_word_freq_per_subject,
            subject_id=subject_id,
            verbose=self.verbose >= 1,
        )
        after_freq_texts = [s.text for s in kept]

        if self.verbose >= 1:
            print(f"  sub-{subject_id}  |  ✓ kept "
                  f"{len(kept)} segs  |  "
                  f"{len(set(after_freq_texts))} unique words")

        # ── Store filtering stats for plot_word_frequency_histograms() ────────
        self._filter_stats[subject_id] = {
            'raw':        raw_texts,
            'after_stop': after_stop_texts,
            'after_freq': after_freq_texts,
        }

        # Wrap in SubjectWordSegment
        wrapped = [
            SubjectWordSegment(
                subject_id=subject_id,
                text=s.text,
                onset=s.onset,
                offset=s.offset,
                features=s.features,
                audio=getattr(s, 'audio', None),
            )
            for s in kept
        ]

        self._subject_segments[subject_id] = wrapped
        return len(wrapped)

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC: build pooled dataset
    # ─────────────────────────────────────────────────────────────────────────

    def build_dataset(self) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """
        Pool all subjects, apply global frequency filter (Stage B),
        build shared vocabulary, and return padded tensors.

        Returns
        -------
        X      : torch.Tensor  (N, n_features, max_seq_length)  — for CNN
        y      : np.ndarray    (N,)  int64  — class indices
        groups : np.ndarray    (N,)  int64  — subject index (for GroupKFold)
        """
        self._log("\n" + "=" * 70)
        self._log("BUILD POOLED DATASET")
        self._log("=" * 70)

        if not self._subject_segments:
            raise RuntimeError("No subjects added — call add_subject() first.")

        # ── Pool all subjects ─────────────────────────────────────────────────
        all_segs: List[SubjectWordSegment] = []
        for sid, segs in self._subject_segments.items():
            all_segs.extend(segs)
        self._log(f"  Pooled: {len(all_segs)} segments  "
                  f"from {len(self._subject_segments)} subjects")

        # ── Stage B: global frequency filter ─────────────────────────────────
        global_counts = pd.Series([s.text for s in all_segs]).value_counts()
        min_g         = self.config.min_word_freq_global
        keep_words    = set(global_counts[global_counts >= min_g].index)

        filtered = [s for s in all_segs if s.text in keep_words]
        self._log(f"  Stage B — global freq ≥{min_g}  :  "
                  f"{len(all_segs)} → {len(filtered)} segs  "
                  f"({global_counts.shape[0]} → {len(keep_words)} unique words)")

        if len(filtered) == 0:
            raise ValueError(
                f"No segments survive global freq≥{min_g} filter. "
                f"Lower min_word_freq_global or min_word_freq_per_subject."
            )

        self.all_segments = filtered

        # ── Build vocabulary ──────────────────────────────────────────────────
        texts      = [s.text for s in self.all_segments]
        self.vocab = ['<pad>', '<unk>'] + sorted(set(texts))
        self.word2idx = {w: i for i, w in enumerate(self.vocab)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        vocab_size    = len(self.vocab)
        self._log(f"  Vocabulary: {vocab_size} tokens  "
                  f"(including <pad> and <unk>)")

        # ── Handle variable channel counts across subjects ────────────────────
        feat_dims = {s.features.shape[1] for s in self.all_segments
                     if s.features.ndim == 2 and s.features.shape[0] > 0}

        pool_mode = self.config.channel_pool_mode

        if len(feat_dims) > 1:
            if pool_mode == 'none':
                raise ValueError(
                    f"Inconsistent feature dimensions across subjects: {feat_dims}.\n"
                    f"Set channel_pool_mode='mean' or 'max' in MultiSubjectConfig "
                    f"to automatically pool across channels."
                )

            # Infer or use configured n_context
            n_context = self.config.n_context_features
            if n_context is None:
                n_context = _infer_n_context(feat_dims)
                self._log(f"  ⚠  Variable channel counts detected: {sorted(feat_dims)}")
                self._log(f"     Inferred n_context_features = {n_context}  "
                          f"(GCD of all dims)")
            else:
                self._log(f"  ⚠  Variable channel counts detected: {sorted(feat_dims)}")
                self._log(f"     Applying channel pooling  "
                          f"(mode='{pool_mode}',  n_context={n_context})")

            # Pool each segment's features in-place (modifies the ndarray, not the object)
            pooled_features = []
            for s in self.all_segments:
                if s.features.ndim == 2 and s.features.shape[0] > 0:
                    pf = channel_pool_features(s.features, n_context, mode=pool_mode)
                else:
                    pf = np.zeros((0, n_context), dtype=np.float32)
                pooled_features.append(pf)

            n_features = n_context
            self._log(f"     Features after pooling: (n_frames, {n_features})")

            # ── Write pooled features back into segment objects ────────────────
            # This ensures all downstream code (sequential model, etc.) reads
            # the correct, already-pooled feature dimension from seg.features.
            for s, pf in zip(self.all_segments, pooled_features):
                s.features = pf
                s.n_frames = len(pf)

        else:
            # All subjects already have the same dim — no pooling needed
            pool_mode      = 'none'
            pooled_features = [s.features for s in self.all_segments]
            n_features      = next(iter(feat_dims))
            self._log(f"  Feature dim uniform across subjects: {n_features}")

        # ── Store resolved feature dim on the pooler ──────────────────────────
        self.n_features = n_features

        # ── Build padded tensor ───────────────────────────────────────────────
        max_len = self.config.max_seq_length
        N       = len(self.all_segments)

        X = torch.zeros((N, max_len, n_features), dtype=torch.float32)
        for i, feat in enumerate(pooled_features):
            t = min(len(feat), max_len)
            if t > 0:
                X[i, :t, :] = torch.tensor(feat[:t], dtype=torch.float32)

        # Transpose → (N, n_features, max_len) for Conv1D
        X = X.transpose(1, 2)

        # ── Labels ───────────────────────────────────────────────────────────
        y = np.array([self.word2idx[s.text] for s in self.all_segments],
                     dtype=np.int64)

        # ── Groups (subject → integer index) ─────────────────────────────────
        subject_ids   = [s.subject_id for s in self.all_segments]
        subject_order = {sid: i for i, sid in
                         enumerate(dict.fromkeys(subject_ids))}
        groups        = np.array([subject_order[sid] for sid in subject_ids],
                                 dtype=np.int64)

        self._log(f"\n  Tensor shape : {tuple(X.shape)}")
        self._log(f"  Labels       : {len(np.unique(y))} unique classes")
        self._log(f"  Groups       : {len(np.unique(groups))} subjects")

        # ── Per-subject breakdown ─────────────────────────────────────────────
        self._log("\n  Per-subject segment counts (after both filters):")
        for sid, grp_idx in subject_order.items():
            n = (groups == grp_idx).sum()
            words = {s.text for s in self.all_segments
                     if s.subject_id == sid}
            self._log(f"    sub-{sid:>3s} : {n:4d} segs | "
                      f"{len(words):3d} unique words")

        return X, y, groups

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC: run cross-validated training
    # ─────────────────────────────────────────────────────────────────────────

    def run_strategy_a(
        self,
        X: torch.Tensor,
        y: np.ndarray,
        groups: np.ndarray,
    ) -> StrategyAResults:
        """
        GroupKFold cross-validation on the pooled dataset.
        Groups = subject_id  →  each fold tests on a held-out subject.

        Parameters
        ----------
        X      : (N, n_features, max_len) float32 tensor
        y      : (N,)  int64  class indices
        groups : (N,)  int64  subject indices

        Returns
        -------
        StrategyAResults  (with .cnn_logits and .lr_log_probs for downstream use)
        """
        self._log("\n" + "=" * 70)
        self._log("STRATEGY A — GroupKFold (leave-subject(s)-out)")
        self._log("=" * 70)

        n_unique_groups = len(np.unique(groups))
        n_splits = min(self.config.n_cv_folds, n_unique_groups)
        if n_splits < self.config.n_cv_folds:
            self._log(f"  ⚠ n_cv_folds reduced to {n_splits} "
                      f"(only {n_unique_groups} subjects)")

        vocab_size = len(self.vocab)
        n_features = X.shape[1]
        chance     = 1.0 / vocab_size
        self._log(f"  Vocab size      : {vocab_size}")
        self._log(f"  Chance level    : {chance*100:.2f}%")
        self._log(f"  CV folds        : {n_splits}")
        self._log(f"  Class weights   : {self.config.use_class_weights}")

        # Mean-pooled features for LR: (N, n_features)
        X_lr = X.mean(dim=2).numpy()

        gkf = GroupKFold(n_splits=n_splits)

        lr_accs,  cnn_accs,  cnn_top5_accs  = [], [], []
        lr_f1s,   cnn_f1s                    = [], []
        all_true_lr,  all_pred_lr            = [], []
        all_true_cnn, all_pred_cnn           = [], []
        # Logits / log-probs stored for downstream rescoring
        all_cnn_logits:   List[np.ndarray]   = []   # per fold (n_val, vocab)
        all_lr_log_probs: List[np.ndarray]   = []   # per fold (n_val, vocab)
        fold_val_indices: List[np.ndarray]   = []   # original indices in X

        for fold_idx, (train_idx, val_idx) in enumerate(
            gkf.split(X_lr, y, groups=groups), start=1
        ):
            val_subjects = np.unique(groups[val_idx])
            self._log(f"\n  Fold {fold_idx}/{n_splits}  "
                      f"— val subjects: {list(val_subjects)}")

            y_train = y[train_idx]

            # ── Class weights from training fold ──────────────────────────────
            if self.config.use_class_weights:
                classes = np.unique(y_train)
                cw = compute_class_weight('balanced', classes=classes, y=y_train)
                class_weight_tensor = torch.zeros(vocab_size, dtype=torch.float32)
                class_weight_tensor[classes] = torch.tensor(cw, dtype=torch.float32)
            else:
                class_weight_tensor = None

            # ── Logistic Regression ───────────────────────────────────────────
            scaler  = StandardScaler()
            X_tr_lr = scaler.fit_transform(X_lr[train_idx])
            X_va_lr = scaler.transform(X_lr[val_idx])

            lr = LogisticRegression(
                C            = self.config.lr_C,
                class_weight = 'balanced',    # LR always balanced
                max_iter     = self.config.lr_max_iter,
                solver       = 'saga',
                random_state = self.config.random_state,
            )
            lr.fit(X_tr_lr, y_train)
            lr_pred = lr.predict(X_va_lr)
            lr_acc  = (lr_pred == y[val_idx]).mean()
            lr_f1   = f1_score(y[val_idx], lr_pred, average='macro', zero_division=0)
            lr_accs.append(lr_acc)
            lr_f1s.append(lr_f1)
            all_pred_lr.extend(lr_pred.tolist())
            all_true_lr.extend(y[val_idx].tolist())

            # LR log-probs over full vocab (classes not seen in train → -inf)
            lr_lp = np.full((len(val_idx), vocab_size), -1e9, dtype=np.float32)
            for ci, cls_idx in enumerate(lr.classes_):
                lr_lp[:, cls_idx] = lr.predict_log_proba(X_va_lr)[:, ci]
            all_lr_log_probs.append(lr_lp)

            # ── CNN with class-weighted loss ──────────────────────────────────
            cnn_acc, cnn_top5, cnn_f1, cnn_true, cnn_pred, cnn_logits = \
                self._train_eval_cnn(
                    X, torch.tensor(y, dtype=torch.long),
                    train_idx, val_idx,
                    n_features, vocab_size,
                    class_weight_tensor,
                )
            cnn_accs.append(cnn_acc)
            cnn_top5_accs.append(cnn_top5)
            cnn_f1s.append(cnn_f1)
            all_true_cnn.extend(cnn_true)
            all_pred_cnn.extend(cnn_pred)
            all_cnn_logits.append(cnn_logits)
            fold_val_indices.append(val_idx)

            self._log(f"    LR : acc={lr_acc*100:.1f}%  macro-F1={lr_f1*100:.1f}%")
            self._log(f"    CNN: acc={cnn_acc*100:.1f}%  macro-F1={cnn_f1*100:.1f}%"
                      f"  top-5={cnn_top5*100:.1f}%")

        results = StrategyAResults(
            lr_accs       = lr_accs,
            cnn_accs      = cnn_accs,
            cnn_top5_accs = cnn_top5_accs,
            lr_y_true     = all_true_lr,
            lr_y_pred     = all_pred_lr,
            cnn_y_true    = all_true_cnn,
            cnn_y_pred    = all_pred_cnn,
            idx2word      = self.idx2word,
        )
        # Attach extra fields for downstream rescoring strategies
        results.lr_f1s          = lr_f1s
        results.cnn_f1s         = cnn_f1s
        results.cnn_logits      = all_cnn_logits      # list of (n_val, vocab) arrays
        results.lr_log_probs    = all_lr_log_probs    # list of (n_val, vocab) arrays
        results.fold_val_indices= fold_val_indices    # list of index arrays into X/y

        self._log("\n── Macro-F1 summary ──────────────────────────────────────────")
        self._log(f"  LR  macro-F1 : {np.mean(lr_f1s)*100:.2f}% ± {np.std(lr_f1s)*100:.2f}%")
        self._log(f"  CNN macro-F1 : {np.mean(cnn_f1s)*100:.2f}% ± {np.std(cnn_f1s)*100:.2f}%")
        results.summary(chance_level=chance)
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # train + evaluate one CNN fold
    # ─────────────────────────────────────────────────────────────────────────

    def _train_eval_cnn(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        n_features: int,
        vocab_size: int,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float, float, list, list, np.ndarray]:
        """
        Train SimpleCNN on one fold.

        Returns
        -------
        top1_acc, top5_acc, macro_f1, y_true, y_pred, logits (n_val, vocab)
        """
        device = self.config.device

        train_ds = WordDataset(X[train_idx], y[train_idx])
        val_ds   = WordDataset(X[val_idx],   y[val_idx])

        train_loader = DataLoader(
            train_ds, batch_size=self.config.batch_size,
            shuffle=True,  drop_last=False, num_workers=0,
        )
        val_loader = DataLoader(
            val_ds,   batch_size=self.config.batch_size,
            shuffle=False, drop_last=False, num_workers=0,
        )

        model = SimpleCNN(
            n_features = n_features,
            hidden_dim = self.config.hidden_dim,
            vocab_size = vocab_size,
            dropout    = self.config.dropout,
        ).to(device)

        # ── Weighted or plain CrossEntropyLoss ────────────────────────────────
        w = class_weights.to(device) if class_weights is not None else None
        criterion = nn.CrossEntropyLoss(weight=w)

        optimizer = optim.Adam(
            model.parameters(),
            lr           = self.config.learning_rate,
            weight_decay = 1e-4,
        )

        for _ in range(self.config.num_epochs):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                criterion(model(xb), yb).backward()
                optimizer.step()

        model.eval()
        correct, correct_top5, total = 0, 0, 0
        fold_true, fold_pred         = [], []
        all_logits                   = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits  = model(xb)
                pred    = logits.argmax(dim=1)
                correct += (pred == yb).sum().item()
                fold_true.extend(yb.cpu().tolist())
                fold_pred.extend(pred.cpu().tolist())
                all_logits.append(logits.cpu().numpy())

                k    = min(5, vocab_size)
                top5 = logits.topk(k, dim=1).indices
                correct_top5 += (top5 == yb.unsqueeze(1)).any(dim=1).sum().item()
                total += len(yb)

        logits_np = np.concatenate(all_logits, axis=0)   # (n_val, vocab)
        macro_f1  = f1_score(fold_true, fold_pred, average='macro', zero_division=0)

        return (correct / total, correct_top5 / total, macro_f1,
                fold_true, fold_pred, logits_np)

    # ─────────────────────────────────────────────────────────────────────────
    # VISUALISATION
    # ─────────────────────────────────────────────────────────────────────────

    def plot_vocab_overview(self, save_path: Optional[str] = None):
        """
        3-panel figure:
          1. Global word frequency histogram (after both filters)
          2. Per-subject segment count bar chart
          3. Top-30 most frequent words across all subjects
        """
        if not self.all_segments:
            print("⚠  Call build_dataset() first.")
            return

        texts   = [s.text for s in self.all_segments]
        counts  = pd.Series(texts).value_counts()
        sub_ids = [s.subject_id for s in self.all_segments]
        sub_cnt = pd.Series(sub_ids).value_counts().sort_index()

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        fig.suptitle(
            f"Pooled vocabulary  |  "
            f"{len(self.vocab)-2} words  |  "
            f"{len(self.all_segments)} segments  |  "
            f"{len(self._subject_segments)} subjects  |  "
            f"per-subj≥{self.config.min_word_freq_per_subject}  "
            f"global≥{self.config.min_word_freq_global}",
            fontsize=13, fontweight='bold',
        )

        # 1. Frequency histogram
        ax = axes[0]
        ax.hist(counts.values, bins=30, color='steelblue',
                edgecolor='white', linewidth=0.4, alpha=0.85)
        ax.axvline(self.config.min_word_freq_global - 0.5,
                   color='crimson', linestyle='--', linewidth=1.8,
                   label=f'global threshold ({self.config.min_word_freq_global})')
        ax.set_xlabel('Occurrences (global)')
        ax.set_ylabel('Unique words')
        ax.set_title('Global word frequency distribution')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        # 2. Per-subject segment counts
        ax = axes[1]
        ax.bar(sub_cnt.index, sub_cnt.values,
               color='mediumseagreen', edgecolor='white', linewidth=0.4)
        ax.axhline(sub_cnt.mean(), color='crimson', linestyle='--',
                   linewidth=1.4, label=f'mean={sub_cnt.mean():.0f}')
        ax.set_xlabel('Subject')
        ax.set_ylabel('Segments (after filtering)')
        ax.set_title('Segments per subject')
        ax.tick_params(axis='x', rotation=90)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis='y')

        # 3. Top-30 words
        ax = axes[2]
        top30 = counts.head(30)
        ax.barh(top30.index[::-1], top30.values[::-1],
                color='steelblue', edgecolor='white', linewidth=0.3)
        ax.set_xlabel('Count')
        ax.set_title('Top-30 most frequent words (global)')
        ax.grid(alpha=0.3, axis='x')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Vocab overview saved → {save_path}")
        plt.show()

    def plot_word_frequency_histograms(
        self,
        subject_id: Optional[str] = None,
        save_path: Optional[str] = None,
    ):
        """
        3-column figure replicating iEEG2WordModel.plot_word_frequency_histograms()
        but operating on the pooled multi-subject data.

        Each column = one filtering stage:
          Stage 1 │ Raw tokens
          Stage 2 │ After Dutch stopword removal
          Stage 3 │ After per-subject freq ≥ N  +  global freq ≥ M

        Each column contains:
          • Top    : frequency histogram (how many unique words appear N times)
          • Bottom : top-30 most frequent words as a horizontal bar chart

        Parameters
        ----------
        subject_id : str or None
            If given, show histograms for that single subject only.
            If None (default), pool all subjects together.
        save_path  : str or None
        """
        if not self._filter_stats:
            print("⚠  Call add_subject() first.")
            return

        if subject_id is not None:
            if subject_id not in self._filter_stats:
                print(f"⚠  Subject '{subject_id}' not found.")
                return
            stats_list = [self._filter_stats[subject_id]]
            title_prefix = f"Subject {subject_id}"
        else:
            stats_list = list(self._filter_stats.values())
            title_prefix = f"All subjects pooled ({len(stats_list)})"

        # Pool texts across all selected subjects
        raw_texts        = [t for s in stats_list for t in s['raw']]
        after_stop_texts = [t for s in stats_list for t in s['after_stop']]
        after_freq_texts = [t for s in stats_list for t in s['after_freq']]

        # Also add Stage 3b: global freq filter (only available after build_dataset)
        if self.all_segments:
            after_global_texts = [s.text for s in self.all_segments
                                  if subject_id is None
                                  or s.subject_id == subject_id]
        else:
            after_global_texts = after_freq_texts   # fallback before build_dataset

        min_freq   = self.config.min_word_freq_per_subject
        min_global = self.config.min_word_freq_global

        stopwords_active = DUTCH_STOPWORDS.copy()
        if self.config.extra_stopwords:
            stopwords_active |= {w.lower() for w in self.config.extra_stopwords}

        raw_ann        = pd.Series(raw_texts,        name='item').to_frame()
        stop_ann       = pd.Series(after_stop_texts, name='item').to_frame()
        freq_ann       = pd.Series(after_freq_texts, name='item').to_frame()
        global_ann     = pd.Series(after_global_texts, name='item').to_frame()

        stages = [
            (raw_ann,    'Stage 1 — Raw',
             'steelblue'),
            (stop_ann,   'Stage 2 — After stopword removal',
             'darkorange'),
            (freq_ann,   f'Stage 3 — After per-subj freq ≥{min_freq}',
             'mediumseagreen'),
        ]
        # Add Stage 4 only if global filter has been applied
        if self.all_segments and min_global > 1:
            stages.append(
                (global_ann,
                 f'Stage 4 — After global freq ≥{min_global}',
                 'mediumpurple')
            )

        n_cols = len(stages)
        fig, axes = plt.subplots(2, n_cols, figsize=(7 * n_cols, 12))
        if n_cols == 1:
            axes = axes.reshape(2, 1)

        # Reduction summary for suptitle
        n_raw   = pd.Series(raw_texts).nunique()
        n_stop  = pd.Series(after_stop_texts).nunique()
        n_freq  = pd.Series(after_freq_texts).nunique()
        n_glob  = pd.Series(after_global_texts).nunique() if self.all_segments else n_freq

        fig.suptitle(
            f'Lexicon Filtering Pipeline — {title_prefix}\n'
            f'{n_raw} unique words  →  '
            f'{n_stop} (−stopwords)  →  '
            f'{n_freq} (−per-subj freq<{min_freq})'
            + (f'  →  {n_glob} (−global freq<{min_global})'
               if self.all_segments and min_global > 1 else ''),
            fontsize=13, fontweight='bold', y=1.01,
        )

        for col, (ann, stage_title, color) in enumerate(stages):
            freq_counts = ann['item'].value_counts()
            n_unique    = len(freq_counts)
            n_tokens    = len(ann)
            max_show    = min(int(freq_counts.max()) if n_unique else 1, 60)

            ax_top = axes[0, col]
            ax_bot = axes[1, col]

            # ── Top: frequency histogram ──────────────────────────────────────
            if col == 0:
                # Mark stopwords (red) vs content words (blue)  — Stage 1
                stop_present = {w for w in freq_counts.index
                                if w.lower() in stopwords_active}
                keep_present = {w for w in freq_counts.index
                                if w.lower() not in stopwords_active}
                bins = np.arange(0.5, max_show + 1.5, 1)
                freq_stop = freq_counts[freq_counts.index.isin(stop_present)]
                freq_keep = freq_counts[freq_counts.index.isin(keep_present)]
                if len(freq_stop):
                    ax_top.hist(np.clip(freq_stop.values, 1, max_show),
                                bins=bins, color='crimson', alpha=0.65,
                                edgecolor='white', linewidth=0.3,
                                label=f'Stopwords ({len(stop_present)})')
                if len(freq_keep):
                    ax_top.hist(np.clip(freq_keep.values, 1, max_show),
                                bins=bins, color=color, alpha=0.75,
                                edgecolor='white', linewidth=0.3,
                                label=f'Content words ({len(keep_present)})')
                ax_top.legend(fontsize=8)

            elif col == 1:
                # Mark words below per-subject threshold (red) — Stage 2
                freq_below = freq_counts[freq_counts < min_freq]
                freq_above = freq_counts[freq_counts >= min_freq]
                bins = np.arange(0.5, max_show + 1.5, 1)
                if len(freq_below):
                    ax_top.hist(np.clip(freq_below.values, 1, max_show),
                                bins=bins, color='crimson', alpha=0.65,
                                edgecolor='white', linewidth=0.3,
                                label=f'freq < {min_freq}  ({len(freq_below)} words)')
                if len(freq_above):
                    ax_top.hist(np.clip(freq_above.values, 1, max_show),
                                bins=bins, color=color, alpha=0.75,
                                edgecolor='white', linewidth=0.3,
                                label=f'freq ≥ {min_freq}  ({len(freq_above)} words)')
                ax_top.axvline(min_freq - 0.5, color='crimson', linestyle='--',
                               linewidth=1.8, label=f'Threshold ({min_freq})')
                ax_top.legend(fontsize=8)

            elif col == 2 and self.all_segments and min_global > 1:
                # Mark words below global threshold (red) — Stage 3
                freq_below = freq_counts[freq_counts < min_global]
                freq_above = freq_counts[freq_counts >= min_global]
                bins = np.arange(0.5, max_show + 1.5, 1)
                if len(freq_below):
                    ax_top.hist(np.clip(freq_below.values, 1, max_show),
                                bins=bins, color='crimson', alpha=0.65,
                                edgecolor='white', linewidth=0.3,
                                label=f'freq < {min_global}  ({len(freq_below)} words)')
                if len(freq_above):
                    ax_top.hist(np.clip(freq_above.values, 1, max_show),
                                bins=bins, color=color, alpha=0.75,
                                edgecolor='white', linewidth=0.3,
                                label=f'freq ≥ {min_global}  ({len(freq_above)} words)')
                ax_top.axvline(min_global - 0.5, color='crimson', linestyle='--',
                               linewidth=1.8, label=f'Global threshold ({min_global})')
                ax_top.legend(fontsize=8)
            else:
                bins = np.arange(0.5, max_show + 1.5, 1)
                ax_top.hist(np.clip(freq_counts.values, 1, max_show),
                            bins=bins, color=color, alpha=0.85,
                            edgecolor='white', linewidth=0.3)

            ax_top.set_xlabel('Occurrences per word', fontsize=10)
            ax_top.set_ylabel('Number of unique words', fontsize=10)
            ax_top.set_title(
                f'{stage_title}\n'
                f'{n_unique} unique words  |  {n_tokens} tokens',
                fontweight='bold', fontsize=11,
            )
            ax_top.grid(alpha=0.3)

            # ── Bottom: top-30 bar chart ──────────────────────────────────────
            top30 = freq_counts.head(30)

            if col == 0:
                bar_colors = ['crimson' if w.lower() in stopwords_active else color
                              for w in top30.index]
                ax_bot.barh(top30.index[::-1], top30.values[::-1],
                            color=bar_colors[::-1],
                            edgecolor='white', linewidth=0.25)
                from matplotlib.patches import Patch
                ax_bot.legend(handles=[
                    Patch(color='crimson', label='Stopword'),
                    Patch(color=color,     label='Content word'),
                ], fontsize=8, loc='lower right')

            elif col == 1:
                bar_colors = ['crimson' if freq_counts[w] < min_freq else color
                              for w in top30.index]
                ax_bot.barh(top30.index[::-1], top30.values[::-1],
                            color=bar_colors[::-1],
                            edgecolor='white', linewidth=0.25)
                from matplotlib.patches import Patch
                ax_bot.legend(handles=[
                    Patch(color='crimson', label=f'freq < {min_freq}'),
                    Patch(color=color,     label=f'freq ≥ {min_freq}'),
                ], fontsize=8, loc='lower right')

            else:
                ax_bot.barh(top30.index[::-1], top30.values[::-1],
                            color=color, edgecolor='white', linewidth=0.25)

            ax_bot.set_xlabel('Count', fontsize=10)
            ax_bot.set_title('Top-30 most frequent words',
                              fontweight='bold', fontsize=10)
            ax_bot.grid(alpha=0.3, axis='x')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ 3-stage word frequency histograms saved → {save_path}")
        plt.show()
        self._log("✓ 3-stage word frequency histograms done.", level=1)


    def plot_results(
        self,
        results: StrategyAResults,
        save_path: Optional[str] = None,
    ):
        """
        4-panel results figure:
          1. Per-fold accuracy (LR vs CNN)
          2. Accuracy distribution
          3. Mean ± SD bar chart
          4. Per-subject accuracy (if groups available)
        """
        if not self.vocab:
            print("⚠  Build dataset first.")
            return

        chance = 1.0 / len(self.vocab)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(
            f"Multi-Subject Pooled Word Model — Strategy A\n"
            f"{len(self._subject_segments)} subjects  |  "
            f"{len(self.vocab)-2} words  |  "
            f"chance {chance*100:.1f}%",
            fontsize=13, fontweight='bold',
        )

        folds = np.arange(1, len(results.lr_accs) + 1)

        # 1. Per-fold accuracy
        ax = axes[0]
        ax.plot(folds, np.array(results.lr_accs)  * 100,
                'o-', label='LR', alpha=0.8, color='steelblue')
        ax.plot(folds, np.array(results.cnn_accs) * 100,
                's-', label='CNN', alpha=0.8, color='coral')
        ax.axhline(chance * 100, color='grey', linestyle='--',
                   label=f'Chance ({chance*100:.1f}%)')
        ax.set_xlabel('Fold (subject group)')
        ax.set_ylabel('Top-1 Accuracy (%)')
        ax.set_title('Per-fold Accuracy')
        ax.legend(); ax.grid(alpha=0.3)

        # 2. Distribution
        ax = axes[1]
        ax.hist(np.array(results.lr_accs)  * 100, bins=10,
                alpha=0.6, label='LR',  color='steelblue')
        ax.hist(np.array(results.cnn_accs) * 100, bins=10,
                alpha=0.6, label='CNN', color='coral')
        ax.axvline(chance * 100, color='grey', linestyle='--')
        ax.set_xlabel('Top-1 Accuracy (%)')
        ax.set_ylabel('Frequency')
        ax.set_title('Accuracy Distribution')
        ax.legend(); ax.grid(alpha=0.3)

        # 3. Summary bar
        ax = axes[2]
        models = ['LR\n(Top-1)', 'CNN\n(Top-1)', 'CNN\n(Top-5)']
        means  = [results.lr_mean  * 100,
                  results.cnn_mean * 100,
                  results.cnn_top5_mean * 100]
        stds   = [results.lr_std   * 100,
                  results.cnn_std  * 100,
                  results.cnn_top5_std * 100]
        colors = ['steelblue', 'coral', 'mediumpurple']

        bars = ax.bar(models, means, yerr=stds, capsize=7,
                      color=colors, edgecolor='black', alpha=0.85)
        ax.axhline(chance * 100, color='grey', linestyle='--',
                   label=f'Chance ({chance*100:.1f}%)')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Mean ± SD Accuracy')
        ax.legend(); ax.grid(alpha=0.3, axis='y')

        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    m + s + 0.3, f'{m:.1f}%',
                    ha='center', fontsize=9, fontweight='bold')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Results plot saved → {save_path}")
        plt.show()

    def plot_confusion_matrix(
        self,
        results: StrategyAResults,
        model: str = 'lr',
        save_path: Optional[str] = None,
    ):
        """Aggregated confusion matrix across all CV folds."""
        y_true = results.lr_y_true  if model == 'lr' else results.cnn_y_true
        y_pred = results.lr_y_pred  if model == 'lr' else results.cnn_y_pred
        title  = 'Logistic Regression' if model == 'lr' else 'Simple CNN'

        if not y_true:
            print("⚠  No predictions stored.")
            return

        labels_idx  = sorted(set(y_true) | set(y_pred))
        label_names = [self.idx2word.get(i, str(i)) for i in labels_idx]
        cm          = confusion_matrix(y_true, y_pred, labels=labels_idx)

        # Cap at top-40 busiest classes for readability
        max_display = 40
        if len(labels_idx) > max_display:
            activity = cm.sum(axis=1) + cm.sum(axis=0)
            top_idx  = sorted(np.argsort(activity)[::-1][:max_display])
            cm          = cm[np.ix_(top_idx, top_idx)]
            label_names = [label_names[i] for i in top_idx]

        # Row-normalise (per-class recall)
        cm_norm  = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm /= row_sums

        sz  = max(10, len(label_names) * 0.35)
        fig, ax = plt.subplots(figsize=(sz, sz * 0.9))
        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label='Recall (row-normalised)')

        fs = max(4, min(9, 180 // len(label_names)))
        ax.set_xticks(range(len(label_names)))
        ax.set_xticklabels(label_names, rotation=90, fontsize=fs)
        ax.set_yticks(range(len(label_names)))
        ax.set_yticklabels(label_names, fontsize=fs)

        ax.set_ylabel('True label');  ax.set_xlabel('Predicted label')
        ax.set_title(
            f'Confusion Matrix — {title}\n'
            f'Multi-subject pooled | {len(self._subject_segments)} subjects',
            fontweight='bold',
        )
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Confusion matrix saved → {save_path}")
        plt.show()

    # ─────────────────────────────────────────────────────────────────────────
    # DIAGNOSTICS
    # ─────────────────────────────────────────────────────────────────────────

    def vocabulary_report(self) -> pd.DataFrame:
        """
        Return a DataFrame with one row per word in the global vocabulary,
        showing total frequency and per-subject counts.

        Useful for inspecting which words drive the model and which subjects
        contribute to each word.
        """
        if not self.all_segments:
            raise RuntimeError("Call build_dataset() first.")

        rows = []
        all_subjects = sorted(self._subject_segments.keys())
        for word in sorted(set(s.text for s in self.all_segments)):
            row = {'word': word}
            total = 0
            for sid in all_subjects:
                cnt = sum(1 for s in self.all_segments
                          if s.subject_id == sid and s.text == word)
                row[f'sub_{sid}'] = cnt
                total += cnt
            row['total'] = total
            rows.append(row)

        df = pd.DataFrame(rows).sort_values('total', ascending=False)
        df = df.reset_index(drop=True)
        return df

    # ─────────────────────────────────────────────────────────────────────────
    # SAVE / LOAD
    # ─────────────────────────────────────────────────────────────────────────

    def save_state(self, path: Union[str, Path]):
        """
        Persist the full pooler state to disk with pickle.

        Saves everything needed to resume from §4 onward without re-running
        the expensive §3 extraction loop:
          - _subject_segments  (per-subject filtered WordSegments with features)
          - _filter_stats      (text counts per filtering stage)
          - all_segments       (pooled + globally filtered, features already pooled)
          - vocab / word2idx / idx2word
          - config
          - n_features

        Usage
        -----
            pooler.save_state('/path/to/pooler.pkl')

            # Later session:
            pooler = MultiSubjectWordPooler.load_state('/path/to/pooler.pkl')
            X, y, groups = pooler.build_dataset()   # fast — skips extraction
        """
        import pickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            '_subject_segments': self._subject_segments,
            '_filter_stats'    : self._filter_stats,
            'all_segments'     : self.all_segments,
            'vocab'            : self.vocab,
            'word2idx'         : self.word2idx,
            'idx2word'         : self.idx2word,
            'n_features'       : self.n_features,
            'config'           : self.config,
            'verbose'          : self.verbose,
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f, protocol=4)
        size_mb = path.stat().st_size / (1024 ** 2)
        print(f"✓ Pooler state saved → {path}  ({size_mb:.1f} MB)")

    @classmethod
    def load_state(cls, path: Union[str, Path]) -> 'MultiSubjectWordPooler':
        """
        Restore a pooler from a file saved with save_state().

        Returns a fully ready pooler — vocab, segments and n_features are
        all populated.  Call build_dataset() to regenerate X, y, groups
        (fast, no extraction needed) or load them from a separate file.

        Usage
        -----
            pooler = MultiSubjectWordPooler.load_state('/path/to/pooler.pkl')
            X, y, groups = pooler.build_dataset()
        """
        import pickle
        path = Path(path)
        with open(path, 'rb') as f:
            state = pickle.load(f)

        pooler = cls(config=state['config'], verbose=state['verbose'])
        pooler._subject_segments = state['_subject_segments']
        pooler._filter_stats     = state['_filter_stats']
        pooler.all_segments      = state['all_segments']
        pooler.vocab             = state['vocab']
        pooler.word2idx          = state['word2idx']
        pooler.idx2word          = state['idx2word']
        pooler.n_features        = state['n_features']

        size_mb = path.stat().st_size / (1024 ** 2)
        print(f"✓ Pooler state loaded ← {path}  ({size_mb:.1f} MB)")
        print(f"  Subjects  : {len(pooler._subject_segments)}")
        print(f"  Segments  : {len(pooler.all_segments)}")
        print(f"  Vocab     : {len(pooler.vocab)} tokens")
        print(f"  n_features: {pooler.n_features}")
        return pooler


    def save_tensors(self, path: Union[str, Path],
                     X: torch.Tensor, y: np.ndarray, groups: np.ndarray):
        """
        Save the X/y/groups tensors produced by build_dataset() to disk.

        Usage
        -----
            pooler.save_tensors('/path/to/tensors.pt', X, y, groups)

            # Later:
            X, y, groups = MultiSubjectWordPooler.load_tensors('/path/to/tensors.pt')
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'X': X, 'y': y, 'groups': groups}, path)
        size_mb = path.stat().st_size / (1024 ** 2)
        print(f"✓ Tensors saved → {path}  ({size_mb:.1f} MB)  "
              f"X={tuple(X.shape)}  y={y.shape}  groups={groups.shape}")

    @staticmethod
    def load_tensors(path: Union[str, Path]) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """Load tensors saved with save_tensors()."""
        path = Path(path)
        data = torch.load(path, map_location='cpu')
        X, y, groups = data['X'], data['y'], data['groups']
        print(f"✓ Tensors loaded ← {path}")
        print(f"  X={tuple(X.shape)}  y={y.shape}  groups={groups.shape}")
        return X, y, groups


    def save_segments_dict(self, path: Union[str, Path],
                           subject_segments_dict: Dict[str, list]):
        """
        Save the raw subject_segments_dict from §3 extraction to disk.

        This is the expensive part — saves the per-subject list of
        WordSegments (with full iEEG feature arrays) so §3 never needs
        to run again.

        Usage
        -----
            pooler.save_segments_dict('/path/to/segments.pkl', subject_segments_dict)

            # Later:
            subject_segments_dict = MultiSubjectWordPooler.load_segments_dict(
                '/path/to/segments.pkl'
            )
        """
        import pickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(subject_segments_dict, f, protocol=4)
        n_subjects = len(subject_segments_dict)
        n_total    = sum(len(v) for v in subject_segments_dict.values())
        size_mb    = path.stat().st_size / (1024 ** 2)
        print(f"✓ Segments dict saved → {path}  ({size_mb:.1f} MB)  "
              f"{n_subjects} subjects  {n_total} segments")

    @staticmethod
    def load_segments_dict(path: Union[str, Path]) -> Dict[str, list]:
        """Load segments dict saved with save_segments_dict()."""
        import pickle
        path = Path(path)
        with open(path, 'rb') as f:
            d = pickle.load(f)
        n_subjects = len(d)
        n_total    = sum(len(v) for v in d.values())
        size_mb    = path.stat().st_size / (1024 ** 2)
        print(f"✓ Segments dict loaded ← {path}  ({size_mb:.1f} MB)  "
              f"{n_subjects} subjects  {n_total} segments")
        return d

    def summary(self):
        """Print a concise summary of the pooler state."""
        print("\n" + "=" * 70)
        print("  MultiSubjectWordPooler — summary")
        print("=" * 70)
        print(f"  Subjects registered : {len(self._subject_segments)}")
        print(f"  Stage 0 — stopwords : {'enabled' if self.config.remove_stopwords else 'disabled'}"
              + (f"  (+{len(self.config.extra_stopwords)} extra)"
                 if self.config.extra_stopwords else ""))
        print(f"  Stage A — per-subj freq ≥ : {self.config.min_word_freq_per_subject}")
        print(f"  Stage B — global   freq ≥ : {self.config.min_word_freq_global}")
        if self.all_segments:
            print(f"  Pooled segments     : {len(self.all_segments)}")
            print(f"  Vocabulary size     : {len(self.vocab)} "
                  f"({len(self.vocab)-2} content words + <pad> <unk>)")
            print(f"  CV folds (GroupKFold): {self.config.n_cv_folds}")
        else:
            print("  Dataset not built yet — call build_dataset()")
        print("=" * 70)

    def _log(self, msg: str, level: int = 1):
        if self.verbose >= level:
            print(msg)


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def run_pooled_word_model(
    subject_segments_dict: Dict[str, List[WordSegment]],
    config: Optional[MultiSubjectConfig] = None,
    verbose: int = 1,
    save_dir: Optional[str] = None,
) -> Tuple["MultiSubjectWordPooler", StrategyAResults]:
    """
    One-call convenience wrapper.

    Parameters
    ----------
    subject_segments_dict : dict  {subject_id: list[WordSegment]}
        Keys are subject IDs (e.g. '01'), values are the word segments
        produced by iEEG2WordModel.create_word_segments() for that subject.

    config : MultiSubjectConfig or None
        Use None for defaults.  Key knobs:
          config.min_word_freq_per_subject  (default 3)
          config.min_word_freq_global       (default 5)

    verbose  : int  — 0=silent, 1=normal, 2=detailed
    save_dir : str or None  — if set, saves figures here

    Returns
    -------
    pooler  : MultiSubjectWordPooler  (holds vocab, segments, etc.)
    results : StrategyAResults
    """
    cfg    = config or MultiSubjectConfig()
    pooler = MultiSubjectWordPooler(config=cfg, verbose=verbose)

    for sid, segs in subject_segments_dict.items():
        pooler.add_subject(sid, segs)

    X, y, groups = pooler.build_dataset()

    vocab_path   = str(Path(save_dir) / 'vocab_overview.png')   if save_dir else None
    results_path = str(Path(save_dir) / 'results.png')          if save_dir else None
    cm_lr_path   = str(Path(save_dir) / 'confusion_lr.png')     if save_dir else None
    cm_cnn_path  = str(Path(save_dir) / 'confusion_cnn.png')    if save_dir else None

    pooler.plot_vocab_overview(save_path=vocab_path)

    results = pooler.run_strategy_a(X, y, groups)

    pooler.plot_results(results, save_path=results_path)
    pooler.plot_confusion_matrix(results, model='lr',  save_path=cm_lr_path)
    pooler.plot_confusion_matrix(results, model='cnn', save_path=cm_cnn_path)

    return pooler, results


# ─────────────────────────────────────────────────────────────────────────────
