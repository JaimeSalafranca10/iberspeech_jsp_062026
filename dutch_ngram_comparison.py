"""
dutch_ngram_comparison.py
=========================

*** This python file was checked and commented using Generative AI and code assistance ***

Dutch pre-trained N-gram fusion for iEEG word decoding.


The returned result object is a ``StoryNgramResults`` (same as the oracle
n-gram fusion), so it slots directly into the notebook's ``models`` dict and
comparison figures without any changes to downstream code.

Requirements
------------
    pip install nltk torch scikit-learn numpy
    python -c "import nltk; nltk.download('alpino')"

Quick start
-----------
    from dutch_ngram_comparison import DutchNgramFusion

    # Build from the same pooler used forbeta everything else in the notebook
    dutch_fusion = DutchNgramFusion.from_pooler(pooler, n=3, corpus='alpino')

    # Beta sweep (no retraining needed — reuses stored logits)
    sweep_df = dutch_fusion.beta_sweep(trans_results, trans_decoder)

    # Run with a chosen beta — returns StoryNgramResults
    dutch_results = dutch_fusion.run(trans_results, trans_decoder, beta=0.25)

    # Now plug into the models dict (Section 6)
    models["Dutch N-gram"] = {'results': dutch_results, 'color': 'teal', ...}
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

# ── Import StoryNgramResults from the project ─────────────────────────────────
try:
    from transformer_word_decoder import StoryNgramResults
except ImportError:
    import importlib.util as _ilu
    from pathlib import Path

    _here = Path(__file__).resolve().parent
    for _name in [
        "transformer_word_decoder.py",
    ]:
        _cand = _here / _name
        if _cand.is_file():
            _spec = _ilu.spec_from_file_location("transformer_word_decoder", _cand)
            _twd  = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_twd)
            StoryNgramResults = _twd.StoryNgramResults
            break
    else:
        raise ImportError(
            "Cannot find transformer_word_decoder.py. "
            "Place it in the same directory as this file."
        )


# ═════════════════════════════════════════════════════════════════════════════
# 1. Dutch corpus loader
# ═════════════════════════════════════════════════════════════════════════════

def _ensure_corpus(corpus_name: str) -> None:
    import nltk
    corpus_map = {
        "alpino":       "corpora/alpino",
        "europarl_raw": "corpora/europarl_raw",
    }
    try:
        nltk.data.find(corpus_map[corpus_name])
    except LookupError:
        print(f"  [nltk] Downloading '{corpus_name}' corpus …")
        nltk.download(corpus_name, quiet=True)


def load_dutch_sentences(corpus: str = "alpino") -> List[List[str]]:
    """
    Return tokenised lowercase sentences from a Dutch NLTK corpus.

    Parameters
    ----------
    corpus : 'alpino'       — Alpino Dutch Treebank (~7 k newspaper sentences)
             'europarl_raw' — Europarl Dutch section (~1 M parliamentary sentences)
    """
    _ensure_corpus(corpus)
    import nltk

    if corpus == "alpino":
        from nltk.corpus import alpino
        sents = alpino.sents()
        clean = [[w.lower() for w in s if w.isalpha()] for s in sents]

    elif corpus == "europarl_raw":
        from nltk.corpus import europarl_raw
        raw   = europarl_raw.dutch.raw()
        sents = [s.split() for s in raw.split(".") if s.strip()]
        clean = [[w.lower() for w in s if w.isalpha()] for s in sents]

    else:
        raise ValueError(
            f"Unknown corpus '{corpus}'. Use 'alpino' or 'europarl_raw'."
        )

    return [s for s in clean if s]


# ═════════════════════════════════════════════════════════════════════════════
# 2. Count-based N-gram LM with Laplace smoothing
# ═════════════════════════════════════════════════════════════════════════════

class NgramLM:
    """
    Simple n-gram language model with add-k (Laplace) smoothing.
    Only count tables are stored; log_prob is computed on the fly.
    """

    def __init__(self, n: int = 3, k: float = 1e-3):
        self.n = n
        self.k = k
        self.ctx_counts:  Dict[tuple, float] = defaultdict(float)
        self.word_counts: Dict[tuple, float] = defaultdict(float)
        self.vocab: set = set()

    def train(self, sentences: List[List[str]]) -> "NgramLM":
        for sent in sentences:
            padded = ["<s>"] * (self.n - 1) + sent + ["</s>"]
            for i in range(self.n - 1, len(padded)):
                ctx  = tuple(padded[i - self.n + 1 : i])
                word = padded[i]
                self.ctx_counts[ctx]          += 1
                self.word_counts[(ctx, word)] += 1
                self.vocab.add(word)
        return self

    def log_prob(self, word: str, context: Sequence[str]) -> float:
        """log P(word | context) with Laplace smoothing. Returns ≤ 0."""
        ctx        = tuple(context[-(self.n - 1) :]) if self.n > 1 else ()
        ctx_count  = self.ctx_counts.get(ctx, 0.0)
        word_count = self.word_counts.get((ctx, word), 0.0)
        V          = len(self.vocab) + 1        # +1 for OOV
        p          = (word_count + self.k) / (ctx_count + self.k * V)
        return math.log(max(p, 1e-30))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)


# ═════════════════════════════════════════════════════════════════════════════
# 3. Core per-fold rescoring
# ═════════════════════════════════════════════════════════════════════════════

def _rescore_fold_dutch(
    lm:        NgramLM,
    logits_np: np.ndarray,
    idx2word:  Dict[int, str],
    beta:      float,
    n:         int,
    top_k:     int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Autoregressive fusion of one fold's logits with a Dutch LM.

    logits_np : (n_val, vocab_size) in story order.

    Returns
    -------
    y_pred : (n_val,)
    top5   : (n_val, min(5, vocab_size))
    """
    n_pos, vocab_size = logits_np.shape

    trans_lp = F.log_softmax(
        torch.tensor(logits_np, dtype=torch.float32), dim=-1
    ).numpy()

    pred_words: List[str] = []
    combined = np.full_like(trans_lp, -1e9, dtype=np.float32)

    for i in range(n_pos):
        ctx       = tuple(pred_words[max(0, i - n + 1) : i])
        top_k_idx = np.argsort(trans_lp[i])[::-1][:top_k]

        # Dutch LM log-probs for the top-k candidates
        ng_lps = np.full(vocab_size, -1e9, dtype=np.float32)
        for idx in top_k_idx:
            w = idx2word.get(idx, "")
            if w in ("<pad>", "<unk>", ""):
                continue
            ng_lps[idx] = lm.log_prob(w.lower(), ctx)

        # Normalise within top-k for numerical stability
        # (identical to oracle blind fusion in story_ngram_blind.py)
        top_ng = ng_lps[top_k_idx]
        top_ng = top_ng - top_ng.max()

        combined[i, top_k_idx] = (
            (1.0 - beta) * trans_lp[i, top_k_idx] + beta * top_ng
        )

        pred_i = int(np.argmax(combined[i]))
        w_pred = idx2word.get(pred_i, "")
        pred_words.append(
            w_pred.lower()
            if w_pred not in ("", "<pad>", "<unk>")
            else "<unk>"
        )

    y_pred = combined.argmax(axis=1)
    k      = min(5, vocab_size)
    top5   = np.argsort(combined, axis=1)[:, ::-1][:, :k]
    return y_pred, top5


# ═════════════════════════════════════════════════════════════════════════════
# 4. DutchNgramFusion — public API
# ═════════════════════════════════════════════════════════════════════════════

class DutchNgramFusion:
    """
    Autoregressive n-gram fusion using a generic Dutch corpus LM.

    Build
    -----
        fusion = DutchNgramFusion.from_pooler(pooler, n=3, corpus='alpino')

    Beta sweep (mirrors StoryNgramFusion.beta_sweep)
    -----
        df = fusion.beta_sweep(trans_results, trans_decoder)
        best_beta_dutch = float(df.loc[df.macro_f1_mean.idxmax(), 'beta'])

    Run
    ---
        dutch_results = fusion.run(trans_results, trans_decoder, beta=best_beta_dutch)

    The returned ``StoryNgramResults`` is fully compatible with the notebook's
    ``models`` dict and all comparison / plotting helpers.
    """

    def __init__(
        self,
        lm:     NgramLM,
        n:      int = 3,
        top_k:  int = 50,
        corpus: str = "alpino",
    ):
        self.lm     = lm
        self.n      = n
        self.top_k  = top_k
        self.corpus = corpus

    # ── constructor ───────────────────────────────────────────────────────────

    @classmethod
    def from_pooler(
        cls,
        pooler,                          # accepted for API symmetry; not used
        n:           int   = 3,
        corpus:      str   = "alpino",
        top_k:       int   = 50,
        smoothing_k: float = 1e-3,
        verbose:     bool  = True,
    ) -> "DutchNgramFusion":
        """
        Build a Dutch n-gram LM from a NLTK corpus.

        ``pooler`` is accepted for API symmetry with ``StoryNgramFusion.from_pooler``
        but is not used — the LM is corpus-based, not transcript-based.
        """
        if verbose:
            print(f"\n  Building Dutch {n}-gram LM from '{corpus}' corpus …")

        sents = load_dutch_sentences(corpus)

        if verbose:
            n_tok = sum(len(s) for s in sents)
            print(f"  Loaded {len(sents):,} sentences | {n_tok:,} tokens.")

        lm = NgramLM(n=n, k=smoothing_k).train(sents)

        if verbose:
            print(f"  Vocabulary: {lm.vocab_size:,} types.\n")

        return cls(lm=lm, n=n, top_k=top_k, corpus=corpus)

    # ── beta sweep ────────────────────────────────────────────────────────────

    def beta_sweep(
        self,
        trans_results,
        decoder,
        betas: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Sweep β and return DataFrame['beta', 'macro_f1_mean'].
        API matches ``StoryNgramFusion.beta_sweep`` so the same plot helper works.
        """
        idx2word = decoder.idx2word
        rows = []

        if verbose:
            print(
                f"\n  Beta sweep — Dutch {self.n}-gram "
                f"(corpus='{self.corpus}')"
            )
            print(f"  {'β':>6}  {'Macro-F1':>10}")
            print(f"  {'─'*6}  {'─'*10}")

        for b in betas:
            fold_f1s = []
            for logits_np, y_true in zip(
                trans_results.fold_logits, trans_results.fold_val_ytrue
            ):
                y_pred, _ = _rescore_fold_dutch(
                    self.lm, logits_np, idx2word,
                    beta=b, n=self.n, top_k=self.top_k,
                )
                fold_f1s.append(
                    f1_score(
                        np.asarray(y_true), y_pred,
                        average="macro", zero_division=0,
                    )
                )
            mf1 = float(np.mean(fold_f1s))
            sd1 = float(np.std(fold_f1s))
            rows.append({"beta": b, "macro_f1_mean": mf1, "macro_f1_std": sd1})

            if verbose:
                print(f"  {b:>6.2f}  {mf1*100:>9.2f}%")

        df = pd.DataFrame(rows)

        if verbose:
            best = df.loc[df.macro_f1_mean.idxmax()]
            print(
                f"\n  ★ Best β = {best.beta:.2f}  "
                f"(F1 = {best.macro_f1_mean*100:.2f}%)"
            )

        return df

    # ── main run ──────────────────────────────────────────────────────────────

    def run(
        self,
        trans_results,
        decoder,
        beta:    float = 0.25,
        verbose: int   = 1,
    ) -> StoryNgramResults:
        """
        Run Dutch n-gram fusion over all CV folds.

        Returns ``StoryNgramResults`` — same type as ``StoryNgramFusion.run()``.
        """
        idx2word = decoder.idx2word
        chance   = 1.0 / len(decoder.vocab)

        if verbose:
            print(f"\n{'─'*64}")
            print(
                f"  DUTCH PRE-TRAINED {self.n}-GRAM  "
                f"(corpus='{self.corpus}', β={beta:.2f})"
            )
            print(f"{'─'*64}")

        fold_f1s, fold_accs, fold_top5s = [], [], []
        all_true: List[int] = []
        all_pred: List[int] = []

        for fi, (logits_np, y_true) in enumerate(
            zip(trans_results.fold_logits, trans_results.fold_val_ytrue), start=1
        ):
            y_true = np.asarray(y_true)

            if verbose:
                print(
                    f"  Fold {fi}/{len(trans_results.fold_logits)} "
                    f"({len(y_true)} words) …",
                    end=" ", flush=True,
                )

            y_pred, top5 = _rescore_fold_dutch(
                self.lm, logits_np, idx2word,
                beta=beta, n=self.n, top_k=self.top_k,
            )

            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            ac = float((y_pred == y_true).mean())
            t5 = float(
                np.mean([y_true[i] in top5[i] for i in range(len(y_true))])
            )

            fold_f1s.append(f1)
            fold_accs.append(ac)
            fold_top5s.append(t5)
            all_true.extend(y_true.tolist())
            all_pred.extend(y_pred.tolist())

            if verbose:
                trans_f1 = f1_score(
                    y_true, logits_np.argmax(axis=1),
                    average="macro", zero_division=0,
                )
                print(
                    f"macro-F1={f1*100:.2f}%  "
                    f"Δ={((f1 - trans_f1)*100):+.2f}%"
                )

        results = StoryNgramResults(
            fold_f1s=fold_f1s,
            fold_accs=fold_accs,
            fold_top5s=fold_top5s,
            y_true=all_true,
            y_pred=all_pred,
            idx2word=idx2word,
            beta=beta,
            n=self.n,
        )

        if verbose:
            trans_mean = float(np.mean(trans_results.fold_f1s))
            delta      = (results.macro_f1_mean - trans_mean) * 100
            print(f"\n  Transformer           macro-F1 : {trans_mean*100:.2f}%")
            print(
                f"  + Dutch {self.n}-gram LM     macro-F1 : "
                f"{results.macro_f1_mean*100:.2f}%  (Δ = {delta:+.2f}%)"
            )
            results.summary(chance)

        return results


# ═════════════════════════════════════════════════════════════════════════════
# 5. Printed three-way comparison table
# ═════════════════════════════════════════════════════════════════════════════

def print_three_way_comparison(
    trans_results,
    oracle_results:  StoryNgramResults,
    blind_results:   StoryNgramResults,
    dutch_results:   StoryNgramResults,
    chance_f1:       float,
) -> None:
    """
    Side-by-side table:
      Transformer | Oracle N-gram | Blind Oracle N-gram | Dutch LM
    """
    col = 26
    sep = "─" * 78

    def _row(name, f1s, accs, t5s):
        return (
            f"  {name:<{col}}"
            f"  {np.mean(f1s)*100:>8.2f}%"
            f"  {np.mean(accs)*100:>9.2f}%"
            f"  {np.mean(t5s)*100:>9.2f}%"
        )

    print(f"\n{sep}")
    print("  FULL N-GRAM COMPARISON")
    print(sep)
    print(
        f"  {'Strategy':<{col}}  {'Macro-F1':>9}"
        f"  {'Top-1 Acc':>10}  {'Top-5 Acc':>10}"
    )
    print(f"  {'─'*col}  {'─'*9}  {'─'*9}  {'─'*9}")
    print(_row(
        "Transformer (no LM)",
        trans_results.fold_f1s, trans_results.fold_accs, trans_results.fold_top5s,
    ))
    print(_row(
        "  + Oracle N-gram",
        oracle_results.fold_f1s, oracle_results.fold_accs, oracle_results.fold_top5s,
    ))
    print(_row(
        "  + Blind Oracle N-gram",
        blind_results.fold_f1s, blind_results.fold_accs, blind_results.fold_top5s,
    ))
    print(_row(
        "  + Dutch Pre-trained LM",
        dutch_results.fold_f1s, dutch_results.fold_accs, dutch_results.fold_top5s,
    ))
    print(sep)
    print(f"  Chance: {chance_f1*100:.2f}%")

    base = float(np.mean(trans_results.fold_f1s))
    for label, r in [
        ("Oracle",          oracle_results),
        ("Blind Oracle",    blind_results),
        ("Dutch LM",        dutch_results),
    ]:
        d = (float(np.mean(r.fold_f1s)) - base) * 100
        print(f"  Δ {label:<22}: {d:+.2f}%")

    print(f"{sep}\n")
