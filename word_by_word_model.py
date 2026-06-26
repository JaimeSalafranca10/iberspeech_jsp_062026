"""
Word-by-Word iEEG Prediction Model — Strategy A
=================================================

Strategy A implements:
- Logistic Regression baseline (mean-pooled features, class_weight='balanced')
- Simple CNN (1x Conv1D block + AdaptiveMaxPool + FC, NO LSTM)
- Results reported as mean ± std accuracy across all folds

Author: Neural Decoding Lab
Date: 2025
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass

# Signal processing
import scipy.signal as signal
from scipy.signal import hilbert
import soundfile as sf

# Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset

# ML utilities
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Audio playback
from IPython.display import Audio, display

warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class ModelConfig:
    """Configuration parameters for Strategy A."""

    # ITPC Synchronization
    itpc_freq_range: Tuple[float, float] = (2, 7)   # Hz, speech tracking band
    filter_order: int = 4
    segment_duration: float = 30.0                   # seconds

    # Feature extraction
    bandpass_min: float = 70.0   # Hz
    bandpass_max: float = 170.0  # Hz

    # Temporal alignment
    max_lag_sec: float = 0.5        # Hard cap on detected lag (seconds)
    phase_trim_sec: float = 5.0

    # Strategy A — Cross-validation
    min_word_freq: int = 3          # Keep words with ≥ this many occurrences
    n_splits: int = 2               # 2-fold (only valid split for min_freq=2)
    n_repeats: int = 5              # Repeated CV — reduce for speed (was 20)
    random_state: int = 42

    # Simple CNN
    hidden_dim: int = 32            # Lighter network (was 64)
    batch_size: int = 32            # Larger batches → fewer gradient steps (was 16)
    learning_rate: float = 0.001
    num_epochs: int = 8             # Fewer epochs — dataset is small (was 15)
    dropout: float = 0.5            # Stronger regularisation
    max_seq_length: int = 40        # 90th-percentile from analysis

    # Logistic Regression
    lr_max_iter: int = 300          # saga converges fast on small data (was 2000)
    lr_C: float = 0.1               # Stronger regularisation for small dataset

    # Device
    device: str = 'cpu' if torch.cuda.is_available() else 'cpu'


# ============================================================================
# DATA STRUCTURES
# ============================================================================

class WordSegment:
    """Container for a single word's iEEG feature segment."""

    def __init__(self, text: str, onset: float, offset: float,
                 features: np.ndarray, audio: Optional[np.ndarray] = None):
        self.text     = text.lower()
        self.onset    = onset
        self.offset   = offset
        self.duration = offset - onset
        self.features = features          # (n_frames, n_features)
        self.n_frames = features.shape[0]
        self.audio    = audio

    def __repr__(self):
        return (f"WordSegment('{self.text}', "
                f"{self.onset:.2f}s-{self.offset:.2f}s, "
                f"{self.n_frames} frames)")


# ============================================================================
# STRATEGY A — NEURAL NETWORK (Simple CNN, no LSTM)
# ============================================================================

class SimpleCNN(nn.Module):
    """
    Lightweight 1-D CNN for word classification from iEEG.

    Architecture:
        Conv1D → BN → ReLU → Dropout
        AdaptiveMaxPool → flatten
        FC → ReLU → Dropout → FC (logits)

    No LSTM — dataset is too small for recurrent context.
    """

    def __init__(self, n_features: int, hidden_dim: int = 64,
                 vocab_size: int = 86, dropout: float = 0.5):
        super(SimpleCNN, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveMaxPool1d(1)   # → (batch, hidden_dim, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, x):
        """
        Args:
            x: (batch, n_features, time)
        Returns:
            logits: (batch, vocab_size)
        """
        h = self.encoder(x).squeeze(-1)   # (batch, hidden_dim)
        return self.classifier(h)


class WordDataset(Dataset):
    """PyTorch Dataset — single-input version for SimpleCNN."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================================
# STRATEGY A RESULTS CONTAINER
# ============================================================================

@dataclass
class StrategyAResults:
    """Stores all cross-validation results for Strategy A."""
    lr_accs:  List[float]   # per-fold top-1 accuracy — Logistic Regression
    cnn_accs: List[float]   # per-fold top-1 accuracy — Simple CNN
    cnn_top5_accs: List[float]

    # Raw predictions aggregated across all folds (set by run_strategy_a)
    lr_y_true:  List[int] = None   # ground-truth label indices — LR
    lr_y_pred:  List[int] = None   # predicted label indices  — LR
    cnn_y_true: List[int] = None   # ground-truth label indices — CNN
    cnn_y_pred: List[int] = None   # predicted label indices  — CNN
    # Vocabulary mapping (idx → word) — set by run_strategy_a
    idx2word: Optional[Dict] = None

    # ------------------------------------------------------------------
    # Confusion matrix helpers
    # ------------------------------------------------------------------
    def confusion_matrix(self, model: str = 'lr') -> np.ndarray:
        """
        Return the aggregated confusion matrix as a numpy array.

        Parameters
        ----------
        model : 'lr' | 'cnn'

        Returns
        -------
        cm : np.ndarray, shape (n_classes, n_classes)
            Row = true label, column = predicted label.
            Class order follows sorted label indices.
        """
        from sklearn.metrics import confusion_matrix as _cm
        if model == 'lr':
            true, pred = self.lr_y_true, self.lr_y_pred
        elif model == 'cnn':
            true, pred = self.cnn_y_true, self.cnn_y_pred
        else:
            raise ValueError("model must be 'lr' or 'cnn'")
        if true is None:
            raise RuntimeError("Predictions not stored — re-run run_strategy_a().")
        labels = sorted(set(true) | set(pred))
        return _cm(true, pred, labels=labels)

    def confusion_matrix_df(self, model: str = 'lr') -> 'pd.DataFrame':
        """
        Return the confusion matrix as a labelled pandas DataFrame.
        Rows = true words, columns = predicted words.
        """
        cm  = self.confusion_matrix(model)
        labels = sorted(set(self.lr_y_true if model == 'lr' else self.cnn_y_true)
                      | set(self.lr_y_pred  if model == 'lr' else self.cnn_y_pred))
        names = ([self.idx2word[i] for i in labels]
                 if self.idx2word else [str(i) for i in labels])
        return pd.DataFrame(cm, index=names, columns=names)

    @property
    def lr_mean(self):  return float(np.mean(self.lr_accs))
    @property
    def lr_std(self):   return float(np.std(self.lr_accs))
    @property
    def cnn_mean(self): return float(np.mean(self.cnn_accs))
    @property
    def cnn_std(self):  return float(np.std(self.cnn_accs))
    @property
    def cnn_top5_mean(self): return float(np.mean(self.cnn_top5_accs))
    @property
    def cnn_top5_std(self):  return float(np.std(self.cnn_top5_accs))

    def summary(self, chance_level: float):
        print("\n" + "=" * 60)
        print("  STRATEGY A — RESULTS SUMMARY")
        print("=" * 60)
        print(f"  Chance level:           {chance_level*100:.2f}%")
        print(f"\n  Logistic Regression:")
        print(f"    Top-1:  {self.lr_mean*100:.2f}% ± {self.lr_std*100:.2f}%")
        print(f"\n  Simple CNN (no LSTM):")
        print(f"    Top-1:  {self.cnn_mean*100:.2f}% ± {self.cnn_std*100:.2f}%")
        print(f"    Top-5:  {self.cnn_top5_mean*100:.2f}% ± {self.cnn_top5_std*100:.2f}%")
        print("=" * 60)


# ============================================================================
# DUTCH LEXICAL RESOURCES
# ============================================================================

# Comprehensive Dutch stopword list: determiners, pronouns, prepositions,
# conjunctions, auxiliaries, particles and common function words.
DUTCH_STOPWORDS: set = {
    # Lidwoorden / determiners
    "de", "het", "een", "der", "des", "'t",
    # Aanwijzende vnw / demonstratives
    "dit", "dat", "deze", "die", "diens", "dier",
    # Persoonlijke vnw / personal pronouns
    "ik", "jij", "jou", "je", "u", "hij", "zij", "ze", "het",
    "wij", "we", "jullie", "hen", "hun", "hem", "haar",
    "mij", "me", "zich", "zichzelf",
    # Bezittelijke vnw / possessives
    "mijn", "jouw", "uw", "zijn", "haar", "ons", "onze", "hun",
    # Betrekkelijke vnw / relative pronouns
    "die", "dat", "wat", "wie", "welk", "welke",
    # Vragend vnw / interrogatives
    "wie", "wat", "welk", "welke", "waar", "wanneer", "waarom",
    "hoe", "hoeveel",
    # Voorzetsels / prepositions
    "aan", "af", "al", "als", "bij", "binnen", "boven", "buiten",
    "daar", "door", "gedurende", "geen", "heeft", "hier", "in",
    "langs", "met", "na", "naar", "naast", "noch", "om", "omheen",
    "onder", "op", "over", "rondom", "tegen", "tijdens", "tot",
    "tussen", "uit", "van", "vanuit", "vanaf", "via", "voor",
    "voorbij", "zonder",
    # Voegwoorden / conjunctions
    "als", "dan", "dat", "dus", "en", "hoewel", "maar", "noch",
    "of", "ofschoon", "omdat", "ofwel", "terwijl", "tenzij",
    "totdat", "want", "waarbij", "wanneer", "zoals", "zodat",
    # Hulpwerkwoorden / auxiliaries & copulas
    "ben", "bent", "is", "zijn", "was", "waren", "wees",
    "heb", "hebt", "heeft", "hebben", "had", "hadden",
    "word", "wordt", "worden", "werd", "werden",
    "zal", "zult", "zullen", "zou", "zouden",
    "kan", "kunt", "kunnen", "kon", "konden",
    "mag", "mogen", "mocht", "mochten",
    "moet", "moeten", "moest", "moesten",
    "wil", "wilt", "willen", "wilde", "wilden",
    "ga", "gaat", "gaan", "ging", "gingen",
    "doe", "doet", "doen", "deed", "deden",
    # Bijwoorden / common adverbs
    "al", "al", "alleen", "altijd", "dan", "daar", "daarna",
    "daarbij", "daardoor", "daarin", "daarmee", "daarom",
    "daarvoor", "dicht", "echter", "eerst", "er", "eens",
    "even", "gewoon", "graag", "heel", "hier", "hoe",
    "hierin", "hiermee", "hiervoor", "hierbij", "hierop",
    "hierdoor", "hierna", "inmiddels", "ja", "juist", "lang",
    "later", "meer", "meest", "misschien", "mee", "na",
    "net", "nee", "niet", "niets", "nieuw", "nog", "nu",
    "ook", "pas", "precies", "reeds", "soms", "steeds",
    "toch", "toen", "ook", "vaak", "verder", "weg",
    "weinig", "wel", "weer", "zeker", "zo", "zó", "zeer",
    # Overige functiewoorden / other function words
    "allerlei", "alles", "beiden", "beide", "dit", "doch",
    "doordat", "eigenlijk", "elk", "elke", "enige", "enkel",
    "erdoor", "erin", "erop", "ervan", "ervoor", "eraan",
    "ergens", "ernaast", "ertoe", "geen", "ieder", "iedere",
    "iedereen", "iemand", "iets", "immers", "irgendwie",
    "jezelf", "jijzelf", "juist", "laats", "lange", "later",
    "namelijk", "neem", "net", "niets", "niemand", "nummer",
    "ofwel", "onze", "ons", "overige", "per", "reeds",
    "samen", "tenzij", "toch", "totaal", "trouwens", "uiteindelijk",
    "verder", "vrijwel", "waarbij", "waarna", "waarmee",
    "waarom", "waarbij", "wanneer", "wegens", "welnu",
    "zelf", "zelfs", "zó", "zulk", "zulke", "zulks",
}

# ============================================================================
# MAIN MODEL CLASS
# ============================================================================

class iEEG2WordModel:
    """
    Complete pipeline for word-by-word prediction from iEEG — Strategy A.

    Usage:
        model = iEEG2WordModel(raw, audio_path, annotations_dir, config)
        model.load_audio()
        model.synchronize_audio()
        model.load_word_annotations()
        model.create_word_segments(features, frame_rate)
        results = model.run_strategy_a()
        model.plot_strategy_a_results(results)
    """

    def __init__(self, raw, audio_path: Union[str, Path],
                 annotations_dir: Union[str, Path],
                 config: Optional[ModelConfig] = None,
                 verbose: int = 1):
        self.raw             = raw
        self.audio_path      = Path(audio_path)
        self.annotations_dir = Path(annotations_dir)
        self.config          = config or ModelConfig()
        self.verbose         = verbose

        self.sr_ieeg    = int(raw.info['sfreq'])
        self.n_channels = len(raw.ch_names)

        # Pipeline state
        self.audio_data      = None
        self.sr_audio        = None
        self.offset_sec      = None
        self.word_annotations = None
        self.word_segments   = []
        self.vocab           = None
        self.word2idx        = None
        self.idx2word        = None

        self._log(f"✓ iEEG2WordModel (Strategy A) — "
                  f"{self.n_channels} ch @ {self.sr_ieeg} Hz", level=1)

    # -------------------------------------------------------------------------
    # LOGGING
    # -------------------------------------------------------------------------

    def _log(self, msg: str, level: int = 1):
        if self.verbose >= level:
            print(msg)

    # =========================================================================
    # STEP 1 — AUDIO LOADING
    # =========================================================================

    def load_audio(self):
        self._log("\n" + "=" * 80, level=1)
        self._log("STEP 1: LOADING AUDIO", level=1)
        self._log("=" * 80, level=1)

        self.audio_data, self.sr_audio = sf.read(str(self.audio_path))
        self._log(f"✓ {self.audio_path.name} — "
                  f"{len(self.audio_data)/self.sr_audio:.2f}s @ {self.sr_audio} Hz", level=1)
        return self.audio_data, self.sr_audio

    # =========================================================================
    # STEP 2 — SYNCHRONISATION
    # =========================================================================

    def synchronize_audio(self, visualize: bool = True):
        self._log("\n" + "=" * 80, level=1)
        self._log("STEP 2: AUDIO-iEEG SYNCHRONISATION", level=1)
        self._log("=" * 80, level=1)

        ieeg_data      = self.raw.get_data()
        ieeg_envelope  = np.mean(np.abs(ieeg_data), axis=0)
        audio_envelope = np.abs(hilbert(self.audio_data.reshape(-1, 1))).flatten()

        target_sr = min(self.sr_ieeg, self.sr_audio)
        ieeg_ds   = signal.resample(ieeg_envelope,
                                    int(len(ieeg_envelope) * target_sr / self.sr_ieeg))
        audio_ds  = signal.resample(audio_envelope,
                                    int(len(audio_envelope) * target_sr / self.sr_audio))

        # ── Full cross-correlation → all lags available ───────────────────────
        # mode='full' gives length len(a)+len(b)-1; lag 0 sits at index len(b)-1
        correlation = signal.correlate(ieeg_ds, audio_ds, mode='full')
        lags        = np.arange(-(len(audio_ds) - 1),
                                  len(ieeg_ds)) / target_sr   # lag in seconds

        # ── Hard-restrict search to ±max_lag_sec (default 0.5 s) ─────────────
        max_lag     = self.config.max_lag_sec                  # e.g. 0.5 s
        search_mask = np.abs(lags) <= max_lag
        if not search_mask.any():
            raise ValueError(
                f"max_lag_sec={max_lag}s is too small — no samples fall within "
                f"the search window. Check your sampling rates."
            )

        best_idx        = np.argmax(correlation[search_mask])
        self.offset_sec = float(lags[search_mask][best_idx])

        # ── Safety clip — offset can NEVER exceed ±max_lag_sec ───────────────
        self.offset_sec = float(np.clip(self.offset_sec, -max_lag, max_lag))

        self._log(f"✓ Detected lag : {self.offset_sec:.3f}s  "
                  f"(search window ±{max_lag:.2f}s)", level=1)

        if abs(self.offset_sec) >= max_lag * 0.95:
            self._log(f"  ⚠ Lag is at or near the search boundary — "
                      f"consider raising max_lag_sec if this seems wrong.", level=1)

        if visualize:
            self._visualize_synchronization(ieeg_ds, audio_ds, target_sr,
                                            lags, correlation, search_mask)

        itpc = self._compute_itpc()
        self._log(f"  ITPC validation: {itpc:.4f}", level=1)
        return self.offset_sec

    def _compute_itpc(self) -> float:
        ieeg_data = self.raw.get_data()
        sos = signal.butter(self.config.filter_order,
                            self.config.itpc_freq_range,
                            fs=self.sr_ieeg, btype='band', output='sos')
        filtered = signal.sosfiltfilt(sos, ieeg_data, axis=1)
        phases   = np.angle(hilbert(filtered, axis=1))
        n_samp   = min(100, phases.shape[1] // 100)
        idx      = np.linspace(0, phases.shape[1] - 1, n_samp, dtype=int)
        itpc_ch  = np.abs(np.mean(np.exp(1j * phases[:, idx]), axis=1))
        return float(np.mean(itpc_ch))

    def _visualize_synchronization(self, ieeg_env, audio_env, sr,
                                    lags=None, correlation=None, search_mask=None):
        fig, axes = plt.subplots(3, 1, figsize=(15, 9))
        t = np.arange(min(len(ieeg_env), len(audio_env))) / sr
        n = len(t)

        axes[0].plot(t, ieeg_env[:n], alpha=0.7, label='iEEG envelope')
        axes[0].set_title('iEEG Envelope', fontweight='bold')
        axes[0].legend(); axes[0].grid(alpha=0.3)

        axes[1].plot(t, audio_env[:n], color='orange', alpha=0.7, label='Audio envelope')
        axes[1].set_title('Audio Envelope', fontweight='bold')
        axes[1].legend(); axes[1].grid(alpha=0.3)

        # ── Correlation with search window and detected peak ──────────────────
        if lags is not None and correlation is not None:
            ax = axes[2]
            ax.plot(lags, correlation, color='steelblue', lw=0.8, alpha=0.7,
                    label='Cross-correlation')
            if search_mask is not None:
                ax.axvspan(lags[search_mask][0], lags[search_mask][-1],
                           color='gold', alpha=0.25, label=f'Search window ±{self.config.max_lag_sec:.2f}s')
            ax.axvline(self.offset_sec, color='crimson', lw=1.8, linestyle='--',
                       label=f'Detected lag = {self.offset_sec:.3f}s')
            ax.axvline(0, color='grey', lw=0.8, linestyle=':')
            ax.set_xlabel('Lag (s)'); ax.set_ylabel('Correlation')
            ax.set_title('Cross-correlation — lag search', fontweight='bold')
            ax.legend(); ax.grid(alpha=0.3)
        else:
            axes[2].axis('off')

        plt.tight_layout(); plt.show()

    # =========================================================================
    # STEP 3 — WORD ANNOTATIONS
    # =========================================================================

    def load_word_annotations(self, files=None):
        self._log("\n" + "=" * 80, level=1)
        self._log("STEP 3: LOADING WORD ANNOTATIONS", level=1)
        self._log("=" * 80, level=1)

        if files:
            tsv_files = [self.annotations_dir / f for f in files]
        else:
            tsv_files = sorted(self.annotations_dir.glob("*.tsv"))

        if not tsv_files:
            raise FileNotFoundError(f"No TSV files in {self.annotations_dir}")

        word_dfs = []
        for fp in tsv_files:
            df = pd.read_csv(fp, sep='\t')
            required = {'item', 'onset', 'offset'}
            if not required.issubset(df.columns):
                raise ValueError(f"{fp.name} missing columns: {required}")
            df['item'] = df['item'].astype(str).str.strip()
            df = df[df['item'].str.len() > 0].sort_values('onset').reset_index(drop=True)
            word_dfs.append(df)
            self._log(f"  ✓ {fp.name}: {len(df)} words", level=2)

        # ── Stage 1: raw ──────────────────────────────────────────────────────
        all_ann = pd.concat(word_dfs, ignore_index=True).sort_values('onset').reset_index(drop=True)
        self._log(f"✓ Stage 1 — Raw annotations       : "
                  f"{len(all_ann)} tokens, "
                  f"{all_ann['item'].nunique()} unique words", level=1)

        # ── Stage 2: Dutch stopword removal ───────────────────────────────────
        after_stop = self.remove_dutch_stopwords(all_ann)
        self._log(f"✓ Stage 2 — After stopword removal : "
                  f"{len(after_stop)} tokens, "
                  f"{after_stop['item'].nunique()} unique words  "
                  f"(−{len(all_ann) - len(after_stop)} tokens removed)", level=1)

        # ── Stage 3: minimum frequency filter (≥ min_word_freq) ──────────────
        freq       = after_stop['item'].value_counts()
        keep_words = freq[freq >= self.config.min_word_freq].index
        self.word_annotations = after_stop[after_stop['item'].isin(keep_words)].copy()
        self._log(f"✓ Stage 3 — After freq ≥{self.config.min_word_freq} filter  : "
                  f"{len(self.word_annotations)} tokens, "
                  f"{len(keep_words)} unique words  "
                  f"(−{after_stop['item'].nunique() - len(keep_words)} words removed)", level=1)

        # ── Plot 3-stage histograms ───────────────────────────────────────────
        self.plot_word_frequency_histograms(all_ann, after_stop, self.word_annotations)

        if len(self.word_annotations) == 0:
            self._log("⚠️  No words passed all filters", level=1)

        return self.word_annotations

    # =========================================================================
    # STEP 3b — DUTCH LEXICAL CLEANING
    # =========================================================================

    def remove_dutch_stopwords(self, ann: pd.DataFrame,
                                extra_stopwords: Optional[set] = None) -> pd.DataFrame:
        """
        Remove Dutch determiners, pronouns, prepositions, conjunctions,
        auxiliaries and other function words from annotation DataFrame.

        Parameters
        ----------
        ann : pd.DataFrame
            Annotation table with at least an 'item' column (lowercased).
        extra_stopwords : set, optional
            Any additional words to treat as stopwords on top of the built-in
            DUTCH_STOPWORDS list.

        Returns
        -------
        pd.DataFrame
            Filtered annotation table (reset index).
        """
        stopwords = DUTCH_STOPWORDS.copy()
        if extra_stopwords:
            stopwords |= {w.lower() for w in extra_stopwords}

        mask    = ~ann['item'].str.lower().isin(stopwords)
        cleaned = ann[mask].copy().reset_index(drop=True)

        removed_tokens = (~mask).sum()
        removed_types  = set(ann.loc[~mask, 'item'].str.lower().unique())
        self._log(f"  Stopwords removed : {removed_tokens} tokens  "
                  f"({len(removed_types)} unique types)", level=2)
        if removed_types and self.verbose >= 2:
            self._log(f"  Removed types     : {sorted(removed_types)}", level=2)

        return cleaned

    # =========================================================================
    # STEP 4 — WORD SEGMENTATION
    # =========================================================================

    def create_word_segments(self, features: np.ndarray, frame_rate: float):
        self._log("\n" + "=" * 80, level=1)
        self._log("STEP 4: CREATING WORD SEGMENTS", level=1)
        self._log("=" * 80, level=1)

        if self.word_annotations is None:
            raise ValueError("Call load_word_annotations() first")

        if self.offset_sec is None:
            self._log("⚠ offset_sec not set, using 0.0", level=1)
            self.offset_sec = 0.0

        total_offset      = self.offset_sec + self.config.phase_trim_sec
        self.word_segments = []

        for _, row in self.word_annotations.iterrows():
            onset  = row['onset']
            offset = row['offset']
            adj_on = onset  - total_offset
            adj_of = offset - total_offset

            sf_start = int(adj_on * frame_rate)
            sf_end   = int(adj_of * frame_rate)

            word_features = features[sf_start:sf_end, :]

            audio_seg = None
            if self.audio_data is not None:
                s0 = int(onset  * self.sr_audio)
                s1 = int(offset * self.sr_audio)
                if 0 <= s0 < len(self.audio_data) and s0 < s1 <= len(self.audio_data):
                    audio_seg = self.audio_data[s0:s1]

            self.word_segments.append(
                WordSegment(row['item'], onset, offset, word_features, audio_seg)
            )

        self._log(f"✓ {len(self.word_segments)} segments created", level=1)
        self._log(f"  Avg duration : {np.mean([s.duration for s in self.word_segments]):.3f}s", level=1)
        self._log(f"  Avg frames   : {np.mean([s.n_frames  for s in self.word_segments]):.1f}", level=1)
        return self.word_segments

    # =========================================================================
    # STEP 5 — BUILD VOCABULARY & TENSORS
    # =========================================================================

    def _build_vocab_and_tensors(self):
        """
        Build vocabulary and padded tensors from word_segments.

        Returns:
            X        : (N, n_features, max_len)  float32 tensor
            y        : (N,)                       long tensor
            labels   : (N,)                       np.ndarray of int (for CV stratification)
            vocab_size: int
        """
        texts = [seg.text for seg in self.word_segments]
        self.vocab    = ['<pad>', '<unk>'] + sorted(set(texts))
        self.word2idx = {w: i for i, w in enumerate(self.vocab)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        vocab_size    = len(self.vocab)

        self._log(f"\n✓ Vocabulary: {vocab_size} tokens", level=1)

        max_len    = self.config.max_seq_length
        n_features = self.word_segments[0].features.shape[1]
        N          = len(self.word_segments)

        # Pad and stack
        X = torch.zeros((N, max_len, n_features), dtype=torch.float32)
        for i, seg in enumerate(self.word_segments):
            t = min(seg.n_frames, max_len)
            X[i, :t, :] = torch.tensor(seg.features[:t], dtype=torch.float32)

        # Transpose → (N, n_features, max_len) for Conv1D
        X = X.transpose(1, 2)

        y      = torch.tensor([self.word2idx[s.text] for s in self.word_segments],
                               dtype=torch.long)
        labels = y.numpy()

        return X, y, labels, vocab_size

    # =========================================================================
    # STRATEGY A — REPEATED STRATIFIED 2-FOLD CV
    # =========================================================================

    def run_strategy_a(self) -> StrategyAResults:
        """
        Run Strategy A:
            1. Build tensors from word_segments
            2. Repeated Stratified 2-Fold CV (20 repeats)
            3. Each fold trains both Logistic Regression and Simple CNN
            4. Report mean ± std accuracy

        Returns:
            StrategyAResults
        """
        self._log("\n" + "=" * 80, level=1)
        self._log("STRATEGY A: REPEATED STRATIFIED 2-FOLD CV (20 repeats)", level=1)
        self._log("=" * 80, level=1)

        if len(self.word_segments) == 0:
            raise ValueError("No word segments — call create_word_segments() first")

        X, y, labels, vocab_size = self._build_vocab_and_tensors()
        n_features = X.shape[1]

        # Mean-pooled features for Logistic Regression: (N, n_features)
        X_lr = X.mean(dim=2).numpy()   # average over time axis

        # Cross-validation splitter
        rskf = RepeatedStratifiedKFold(
            n_splits  = self.config.n_splits,
            n_repeats = self.config.n_repeats,
            random_state = self.config.random_state
        )

        lr_accs, cnn_accs, cnn_top5_accs = [], [], []
        all_true_lr, all_pred_lr   = [], []
        all_true_cnn, all_pred_cnn = [], []
        chance = 1.0 / vocab_size

        total_folds = self.config.n_splits * self.config.n_repeats
        fold_num = 0

        for train_idx, val_idx in rskf.split(X_lr, labels):
            fold_num += 1

            # ── Logistic Regression ──────────────────────────────────────────
            scaler  = StandardScaler()
            X_tr_lr = scaler.fit_transform(X_lr[train_idx])
            X_va_lr = scaler.transform(X_lr[val_idx])
            y_tr    = labels[train_idx]
            y_va    = labels[val_idx]

            lr = LogisticRegression(
                C             = self.config.lr_C,
                class_weight  = 'balanced',
                max_iter      = self.config.lr_max_iter,
                solver        = 'saga',
                random_state  = self.config.random_state
            )
            lr.fit(X_tr_lr, y_tr)
            lr_acc = lr.score(X_va_lr, y_va)
            lr_accs.append(lr_acc)
            # Collect predictions for confusion matrix
            all_pred_lr.extend(lr.predict(X_va_lr).tolist())
            all_true_lr.extend(y_va.tolist())

            # ── Simple CNN ───────────────────────────────────────────────────
            cnn_acc, cnn_top5, cnn_true, cnn_pred = self._train_eval_cnn(
                X, y, train_idx, val_idx, n_features, vocab_size
            )
            cnn_accs.append(cnn_acc)
            cnn_top5_accs.append(cnn_top5)
            all_true_cnn.extend(cnn_true)
            all_pred_cnn.extend(cnn_pred)

            if fold_num % 5 == 0 or fold_num == 1:
                self._log(f"  Fold {fold_num:>3}/{total_folds} | "
                          f"LR: {lr_acc*100:.1f}%  "
                          f"CNN top-1: {cnn_acc*100:.1f}%  "
                          f"top-5: {cnn_top5*100:.1f}%", level=1)

        results = StrategyAResults(lr_accs, cnn_accs, cnn_top5_accs,
                                   lr_y_true  = all_true_lr,
                                   lr_y_pred  = all_pred_lr,
                                   cnn_y_true = all_true_cnn,
                                   cnn_y_pred = all_pred_cnn,
                                   idx2word   = self.idx2word)
        results.summary(chance_level=chance)

        # ── Confusion matrices ────────────────────────────────────────────────
        self.plot_confusion_matrix(
            all_true_lr,  all_pred_lr,  title='Logistic Regression')
        self.plot_confusion_matrix(
            all_true_cnn, all_pred_cnn, title='Simple CNN')

        return results

    # -------------------------------------------------------------------------
    # INTERNAL: train + evaluate SimpleCNN on one fold
    # -------------------------------------------------------------------------

    def _train_eval_cnn(self, X, y, train_idx, val_idx,
                        n_features, vocab_size) -> Tuple[float, float, list, list]:
        """Train SimpleCNN on one fold, return (top1_acc, top5_acc, y_true, y_pred)."""
        device = self.config.device

        # Datasets
        train_ds = WordDataset(X[train_idx], y[train_idx])
        val_ds   = WordDataset(X[val_idx],   y[val_idx])

        train_loader = DataLoader(train_ds, batch_size=self.config.batch_size,
                                  shuffle=True,  drop_last=False, num_workers=0,
                                  pin_memory=False)
        val_loader   = DataLoader(val_ds,   batch_size=self.config.batch_size,
                                  shuffle=False, drop_last=False, num_workers=0,
                                  pin_memory=False)

        # Model
        model = SimpleCNN(
            n_features = n_features,
            hidden_dim = self.config.hidden_dim,
            vocab_size = vocab_size,
            dropout    = self.config.dropout
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=self.config.learning_rate,
                               weight_decay=1e-4)

        # Training
        for _ in range(self.config.num_epochs):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

        # Evaluation
        model.eval()
        correct, correct_top5, total = 0, 0, 0
        fold_true, fold_pred = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)

                pred = logits.argmax(dim=1)
                correct += (pred == yb).sum().item()
                fold_true.extend(yb.cpu().tolist())
                fold_pred.extend(pred.cpu().tolist())

                k = min(5, vocab_size)
                top5 = logits.topk(k, dim=1).indices          # (batch, k)
                correct_top5 += (top5 == yb.unsqueeze(1)).any(dim=1).sum().item()

                total += len(yb)

        return correct / total, correct_top5 / total, fold_true, fold_pred

    # =========================================================================
    # CONFUSION MATRIX
    # =========================================================================

    def plot_confusion_matrix(self, y_true: list, y_pred: list, title: str = 'Model'):
        """
        Plot and save a confusion matrix aggregated across all CV folds.

        For large vocabularies (> 30 classes) the matrix is displayed as a
        heat-map without per-cell text annotations (too crowded), and only
        the top-N most-confused classes are shown.
        """
        if self.vocab is None:
            self._log("⚠ Vocabulary not built — cannot plot confusion matrix.", level=1)
            return

        labels_idx  = sorted(set(y_true) | set(y_pred))
        label_names = [self.idx2word.get(i, str(i)) for i in labels_idx]

        cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
        n_classes = len(labels_idx)

        # ── For readability cap at top-40 most-predicted classes ─────────────
        max_display = 40
        if n_classes > max_display:
            # Rank by total activity (row-sum + col-sum) to pick the busiest classes
            activity = cm.sum(axis=1) + cm.sum(axis=0)
            top_idx  = np.argsort(activity)[::-1][:max_display]
            top_idx  = sorted(top_idx)          # keep original order
            cm          = cm[np.ix_(top_idx, top_idx)]
            label_names = [label_names[i] for i in top_idx]
            subtitle = f'(Top {max_display} most active classes shown)'
        else:
            subtitle = f'({n_classes} classes)'

        # ── Normalise rows so colours reflect per-class recall ────────────────
        cm_norm = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1          # avoid divide-by-zero
        cm_norm = cm_norm / row_sums

        fig_size = max(10, len(label_names) * 0.35)
        fig, ax  = plt.subplots(figsize=(fig_size, fig_size * 0.9))

        im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label='Recall (row-normalised)')

        tick_marks = np.arange(len(label_names))
        fontsize   = max(4, min(9, 180 // len(label_names)))
        ax.set_xticks(tick_marks); ax.set_xticklabels(label_names,
                                                       rotation=90, fontsize=fontsize)
        ax.set_yticks(tick_marks); ax.set_yticklabels(label_names, fontsize=fontsize)

        # Annotate cells only when small enough to be readable
        if len(label_names) <= 20:
            thresh = cm_norm.max() / 2.0
            for i in range(len(label_names)):
                for j in range(len(label_names)):
                    ax.text(j, i, f'{cm[i, j]}',
                            ha='center', va='center', fontsize=7,
                            color='white' if cm_norm[i, j] > thresh else 'black')

        ax.set_ylabel('True label', fontsize=11)
        ax.set_xlabel('Predicted label', fontsize=11)
        ax.set_title(
            f'Confusion Matrix — {title}  {subtitle}\n'
            f'Aggregated over all {self.config.n_splits}×{self.config.n_repeats} folds',
            fontweight='bold', fontsize=12
        )

        plt.tight_layout()
        fname = f'/content/drive/MyDrive/Colab Notebooks/Brain-to-Voice/word_model_2/confusion_matrix_{title.lower().replace(" ", "_")}.png'
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.show()
        self._log(f"✓ Confusion matrix saved → {fname}", level=1)

    # =========================================================================
    # VISUALISATION
    # =========================================================================

    def plot_strategy_a_results(self, results: StrategyAResults):
        """
        Plot per-fold accuracy distributions for LR and CNN.
        Also draws chance level for reference.
        """
        if self.vocab is None:
            self._log("⚠ Vocabulary not built — run run_strategy_a() first", level=1)
            return

        chance = 1.0 / len(self.vocab)
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # ── Per-fold accuracies ──────────────────────────────────────────────
        folds = np.arange(1, len(results.lr_accs) + 1)

        ax = axes[0]
        ax.plot(folds, np.array(results.lr_accs)  * 100, 'o-', label='LR', alpha=0.7)
        ax.plot(folds, np.array(results.cnn_accs) * 100, 's-', label='CNN', alpha=0.7)
        ax.axhline(chance * 100, color='grey', linestyle='--', label='Chance')
        ax.set_xlabel('Fold')
        ax.set_ylabel('Top-1 Accuracy (%)')
        ax.set_title('Per-fold Accuracy', fontweight='bold')
        ax.legend(); ax.grid(alpha=0.3)

        # ── Distribution ─────────────────────────────────────────────────────
        ax = axes[1]
        ax.hist(np.array(results.lr_accs)  * 100, bins=15, alpha=0.6, label='LR',  color='steelblue')
        ax.hist(np.array(results.cnn_accs) * 100, bins=15, alpha=0.6, label='CNN', color='coral')
        ax.axvline(chance * 100, color='grey', linestyle='--', label='Chance')
        ax.set_xlabel('Top-1 Accuracy (%)')
        ax.set_ylabel('Frequency')
        ax.set_title('Accuracy Distribution (20 × 2-fold)', fontweight='bold')
        ax.legend(); ax.grid(alpha=0.3)

        # ── Summary bar ──────────────────────────────────────────────────────
        ax = axes[2]
        models = ['LR\n(Top-1)', 'CNN\n(Top-1)', 'CNN\n(Top-5)']
        means  = [results.lr_mean * 100,
                  results.cnn_mean * 100,
                  results.cnn_top5_mean * 100]
        stds   = [results.lr_std * 100,
                  results.cnn_std * 100,
                  results.cnn_top5_std * 100]
        colors = ['steelblue', 'coral', 'mediumpurple']

        bars = ax.bar(models, means, yerr=stds, capsize=6, color=colors,
                      edgecolor='black', alpha=0.85)
        ax.axhline(chance * 100, color='grey', linestyle='--', label=f'Chance ({chance*100:.1f}%)')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Mean ± SD Accuracy', fontweight='bold')
        ax.legend(); ax.grid(alpha=0.3, axis='y')

        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    m + s + 0.3,
                    f'{m:.1f}%', ha='center', fontsize=9, fontweight='bold')

        plt.tight_layout()
        plt.show()

    # =========================================================================
    # WORD FREQUENCY HISTOGRAMS — 3-stage pipeline view
    # =========================================================================

    def plot_word_frequency_histograms(self,
                                        raw_ann:    pd.DataFrame,
                                        stop_ann:   pd.DataFrame,
                                        final_ann:  pd.DataFrame):
        """
        3-column figure showing how the lexicon shrinks through the pipeline:

          Stage 1 │ Stage 2                    │ Stage 3
          Raw     │ After Dutch stopword removal│ After freq ≥ min_word_freq

        Each column contains:
          • Top    : frequency-count histogram (how many unique words appear N times)
          • Bottom : top-30 most frequent words as a horizontal bar chart
        """
        min_freq = self.config.min_word_freq

        stages = [
            (raw_ann,   'Stage 1 — Raw',                   'steelblue'),
            (stop_ann,  'Stage 2 — After stopword removal', 'darkorange'),
            (final_ann, f'Stage 3 — After freq ≥{min_freq}', 'mediumseagreen'),
        ]

        fig, axes = plt.subplots(2, 3, figsize=(22, 12))
        fig.suptitle(
            'Lexicon Filtering Pipeline  |  '
            f'{raw_ann["item"].nunique()} unique words  →  '
            f'{stop_ann["item"].nunique()} (−stopwords)  →  '
            f'{final_ann["item"].nunique()} (−freq<{min_freq})',
            fontsize=14, fontweight='bold', y=1.01
        )

        for col, (ann, stage_title, color) in enumerate(stages):
            freq_counts = ann['item'].value_counts()
            n_unique    = len(freq_counts)
            n_tokens    = len(ann)

            # ── Top row: frequency distribution histogram ────────────────────
            ax_top = axes[0, col]
            max_show = min(int(freq_counts.max()) if n_unique else 1, 60)

            if col == 0:
                # Mark the words that are stopwords (red) vs kept (blue)
                stop_words_present = DUTCH_STOPWORDS & set(freq_counts.index)
                freq_stop  = freq_counts[freq_counts.index.isin(stop_words_present)]
                freq_keep  = freq_counts[~freq_counts.index.isin(stop_words_present)]
                bins = np.arange(0.5, max_show + 1.5, 1)
                if len(freq_stop):
                    ax_top.hist(np.clip(freq_stop.values, 1, max_show),
                                bins=bins, color='crimson', alpha=0.65,
                                edgecolor='white', linewidth=0.3,
                                label=f'Stopwords ({len(freq_stop)})')
                if len(freq_keep):
                    ax_top.hist(np.clip(freq_keep.values, 1, max_show),
                                bins=bins, color=color, alpha=0.75,
                                edgecolor='white', linewidth=0.3,
                                label=f'Content words ({len(freq_keep)})')
                ax_top.legend(fontsize=8)

            elif col == 1:
                # Mark words that will be removed by freq filter (red) vs kept (green)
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

            else:
                bins = np.arange(min_freq - 0.5, max_show + 1.5, 1)
                ax_top.hist(np.clip(freq_counts.values, min_freq, max_show),
                            bins=bins, color=color, alpha=0.85,
                            edgecolor='white', linewidth=0.3)

            ax_top.set_xlabel('Occurrences per word', fontsize=10)
            ax_top.set_ylabel('Number of unique words', fontsize=10)
            ax_top.set_title(
                f'{stage_title}\n{n_unique} unique words  |  {n_tokens} tokens',
                fontweight='bold', fontsize=11
            )
            ax_top.grid(alpha=0.3)

            # ── Bottom row: top-30 bar chart ──────────────────────────────────
            ax_bot = axes[1, col]
            top30  = freq_counts.head(30)

            if col == 0:
                bar_colors = ['crimson' if w in DUTCH_STOPWORDS else color
                              for w in top30.index]
                ax_bot.barh(top30.index[::-1], top30.values[::-1],
                            color=bar_colors[::-1],
                            edgecolor='white', linewidth=0.25)
                # Legend proxy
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
            ax_bot.set_title(f'Top-30 most frequent words', fontweight='bold', fontsize=10)
            ax_bot.grid(alpha=0.3, axis='x')

        # ── Reduction summary bar across the 3 stages ─────────────────────────
        plt.tight_layout(rect=[0, 0, 1, 1])
        plt.savefig('/content/drive/MyDrive/Colab Notebooks/Brain-to-Voice/word_model_2/word_frequency_histograms.png',
                    dpi=150, bbox_inches='tight')
        plt.show()
        self._log("✓ 3-stage word frequency histograms saved.", level=1)

    # =========================================================================
    # WORD SEGMENT VISUALISATION 
    # =========================================================================

    def visualize_data(self, num_examples: int = 5):
        self._log("\n" + "=" * 80, level=1)
        self._log("DATA VISUALISATION", level=1)
        self._log("=" * 80, level=1)

        word_counts = pd.Series([seg.text for seg in self.word_segments]).value_counts()
        fig, axes   = plt.subplots(2, 2, figsize=(16, 10))

        word_counts.head(20).plot(kind='barh', ax=axes[0, 0], color='steelblue')
        axes[0, 0].set_title('Top 20 Most Frequent Words', fontweight='bold')
        axes[0, 0].invert_yaxis()

        axes[0, 1].hist(word_counts.values, bins=30, color='coral', edgecolor='black')
        axes[0, 1].set_title('Word Frequency Distribution', fontweight='bold')
        axes[0, 1].set_yscale('log')

        durs = [seg.duration for seg in self.word_segments]
        axes[1, 0].hist(durs, bins=40, color='mediumseagreen', edgecolor='black')
        axes[1, 0].axvline(np.mean(durs), color='red', linestyle='--',
                           label=f'Mean: {np.mean(durs):.3f}s')
        axes[1, 0].set_title('Word Duration Distribution', fontweight='bold')
        axes[1, 0].legend()

        frames = [seg.n_frames for seg in self.word_segments]
        axes[1, 1].hist(frames, bins=40, color='mediumpurple', edgecolor='black')
        axes[1, 1].axvline(np.mean(frames), color='red', linestyle='--',
                           label=f'Mean: {np.mean(frames):.1f}')
        axes[1, 1].set_title('Frames per Word Distribution', fontweight='bold')
        axes[1, 1].legend()

        plt.tight_layout(); plt.show()

        for i, seg in enumerate(self.word_segments[:num_examples]):
            self._log(f"\n  [{i+1}] '{seg.text}' | "
                      f"{seg.onset:.2f}s–{seg.offset:.2f}s | "
                      f"{seg.n_frames} frames", level=1)
            if seg.audio is not None and self.sr_audio is not None:
                display(Audio(seg.audio, rate=self.sr_audio, autoplay=False))

    # =========================================================================
    # SAVE / LOAD (lightweight — no model weights, CV results only)
    # =========================================================================

    def save_results(self, results: StrategyAResults, path: Union[str, Path]):
        import json
        path = Path(path)
        data = {
            'lr_accs'      : results.lr_accs,
            'cnn_accs'     : results.cnn_accs,
            'cnn_top5_accs': results.cnn_top5_accs,
            'vocab_size'   : len(self.vocab) if self.vocab else None,
            'config'       : {
                'n_splits' : self.config.n_splits,
                'n_repeats': self.config.n_repeats,
                'min_freq' : self.config.min_word_freq,
            }
        }
        path.write_text(json.dumps(data, indent=2))
        self._log(f"✓ Results saved to {path}", level=1)

    # =========================================================================
    # SUMMARY
    # =========================================================================

    def summary(self):
        print("\n" + "=" * 80)
        print(" " * 25 + "iEEG2WordModel — Strategy A")
        print("=" * 80)
        print(f"\n  iEEG   : {self.n_channels} channels @ {self.sr_ieeg} Hz")
        if self.audio_data is not None:
            print(f"  Audio  : {len(self.audio_data)/self.sr_audio:.2f}s @ {self.sr_audio} Hz")
        if self.offset_sec is not None:
            print(f"  Offset : {self.offset_sec:.3f}s")
        print(f"\n  Word segments : {len(self.word_segments)}")
        if self.word_segments:
            print(f"  Avg duration  : {np.mean([s.duration for s in self.word_segments]):.3f}s")
        if self.vocab:
            print(f"\n  Vocabulary    : {len(self.vocab)} tokens")
        print(f"\n  CV strategy   : Repeated Stratified {self.config.n_splits}-Fold "
              f"× {self.config.n_repeats} repeats")
        print(f"  Min word freq : ≥{self.config.min_word_freq}")
        print("=" * 80)
