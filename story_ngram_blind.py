"""
Blind (autoregressive) story n-gram fusion
==========================================

*** This python file was checked and commented using Generative AI and code assistance ***

The standard ``StoryNgramFusion`` in ``transformer_word_decoder`` builds the
n-gram context at position *i* from **ground-truth** preceding words
(oracle transcript). That is optimistic for reporting and unusable in true
blind decoding where past words are unknown.

This module provides the same n-gram statistics (trained on the stimulus
transcript) but applies fusion with context built from **predicted** words at
positions ``0 … i-1`` only — i.e. autoregressive / greedy decoding.

Usage::

    from transformer_word_decoder import StoryNgramConfig, TransformerResults
    from story_ngram_blind import BlindStoryNgramFusion

    fusion = BlindStoryNgramFusion.from_pooler(pooler, StoryNgramConfig(beta=0.3))
    blind_results = fusion.run_blind(trans_results, decoder, beta=0.3)

Or for a single sentence of logits (true blind inference)::

    from story_ngram_blind import apply_story_ngram_autoregressive
    y_pred, top5 = apply_story_ngram_autoregressive(
        fusion, logits_np, idx2word, beta=0.3
    )

``logits_np`` shape: ``(T, vocab_size)`` in **story order** (same order as
positions along the sentence).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from transformer_word_decoder import (
        StoryNgramConfig,
        StoryNgramFusion,
        StoryNgramResults,
        TransformerResults,
    )
except ImportError:  # local dev: numbered filename
    import importlib.util as _ilu
    from pathlib import Path

    _here = Path(__file__).resolve().parent
    _cand = _here / "transformer_word_decoder (4).py"
    if not _cand.is_file():
        raise ImportError(
            "Install or symlink ``transformer_word_decoder.py`` next to this file."
        )

    _spec = _ilu.spec_from_file_location("transformer_word_decoder", _cand)
    _twd = _ilu.module_from_spec(_spec)
    assert _spec.loader is not None
    _spec.loader.exec_module(_twd)
    StoryNgramConfig = _twd.StoryNgramConfig
    StoryNgramFusion = _twd.StoryNgramFusion
    StoryNgramResults = _twd.StoryNgramResults
    TransformerResults = _twd.TransformerResults

from sklearn.metrics import f1_score


def _safe_word_str(idx2word: Dict[int, str], idx: int) -> str:
    w = idx2word.get(idx, "")
    if w in ("", "<pad>", "<unk>"):
        return "<unk>"
    return w.lower()


def apply_story_ngram_autoregressive(
    fusion: StoryNgramFusion,
    logits_np: np.ndarray,
    idx2word: Dict[int, str],
    beta: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Re-score a **single** sequence of word positions with autoregressive n-gram
    context (predictions only). Suitable for blind inference.

    Parameters
    ----------
    fusion
        A fitted ``StoryNgramFusion`` (same counts as oracle fusion).
    logits_np
        Shape ``(T, vocab_size)``. Row ``i`` = logits for word position ``i``
        in temporal/story order.
    idx2word
        Index → surface form (same as decoder).
    beta
        Overrides ``fusion.cfg.beta`` if not None.

    Returns
    -------
    y_pred : np.ndarray, shape ``(T,)``
        Greedy argmax after fusion at each step (context uses preds ``0..i-1``).
    top5_preds : np.ndarray, shape ``(T, min(5, vocab))``
    """
    cfg = fusion.cfg
    b = beta if beta is not None else cfg.beta
    vocab_size = logits_np.shape[1]
    trans_lp = F.log_softmax(
        torch.tensor(logits_np, dtype=torch.float32), dim=-1
    ).numpy()

    pred_words: List[str] = []
    combined = np.full_like(trans_lp, -1e9, dtype=np.float32)

    for i in range(trans_lp.shape[0]):
        ctx_words = pred_words[max(0, i - cfg.n + 1) : i]
        context = tuple(ctx_words)

        top_k_idx = np.argsort(trans_lp[i])[::-1][: cfg.top_k]

        ngram_lps = np.full(vocab_size, -1e9, dtype=np.float32)
        for idx in top_k_idx:
            w = idx2word.get(idx, "")
            if w in ("<pad>", "<unk>", ""):
                continue
            ngram_lps[idx] = fusion._log_prob(w, context)

        top_ng = ngram_lps[top_k_idx]
        top_ng = top_ng - top_ng.max()

        combined[i, top_k_idx] = (
            (1.0 - b) * trans_lp[i, top_k_idx] + b * top_ng
        )

        pred_i = int(np.argmax(combined[i]))
        pred_words.append(_safe_word_str(idx2word, pred_i))

    y_pred = combined.argmax(axis=1)
    k = min(5, vocab_size)
    top5 = np.argsort(combined, axis=1)[:, ::-1][:, :k]
    return y_pred, top5


def rescore_fold_autoregressive(
    fusion: StoryNgramFusion,
    logits_np: np.ndarray,
    idx2word: Dict[int, str],
    beta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Same fusion rule as ``StoryNgramFusion._rescore_fold`` but context at row
    ``i`` uses predicted words at ``0..i-1`` only (no oracle ``word_texts``).

    ``logits_np``: ``(n_val, vocab_size)`` — validation rows must be in **story
    order** within each fold (same ordering as ``fold_val_texts`` in CV).
    """
    cfg = fusion.cfg
    n_pos, vocab_size = logits_np.shape
    trans_lp = F.log_softmax(
        torch.tensor(logits_np, dtype=torch.float32), dim=-1
    ).numpy()

    pred_words: List[str] = []
    combined = trans_lp.copy()

    for i in range(n_pos):
        ctx_words = pred_words[max(0, i - cfg.n + 1) : i]
        context = tuple(ctx_words)

        top_k_idx = np.argsort(trans_lp[i])[::-1][: cfg.top_k]

        ngram_lps = np.full(vocab_size, -1e9, dtype=np.float32)
        for idx in top_k_idx:
            w = idx2word.get(idx, "")
            if w in ("<pad>", "<unk>", ""):
                continue
            ngram_lps[idx] = fusion._log_prob(w, context)

        top_ng = ngram_lps[top_k_idx]
        top_ng = top_ng - top_ng.max()

        mask = np.full(vocab_size, -1e9, dtype=np.float32)
        mask[top_k_idx] = (1.0 - beta) * trans_lp[i, top_k_idx] + beta * top_ng
        combined[i] = mask

        pred_i = int(np.argmax(combined[i]))
        pred_words.append(_safe_word_str(idx2word, pred_i))

    y_pred = combined.argmax(axis=1)
    k = min(5, vocab_size)
    top5 = np.argsort(combined, axis=1)[:, ::-1][:, :k]
    return y_pred, top5


class BlindStoryNgramFusion(StoryNgramFusion):
    """
    Same construction as ``StoryNgramFusion`` (same transcript counts).
    Use ``run_blind()`` instead of ``run()`` for autoregressive context.
    """

    def run_blind(
        self,
        trans_results: TransformerResults,
        decoder,
        beta: Optional[float] = None,
        verbose: int = 1,
    ) -> StoryNgramResults:
        """
        Re-score CV folds like ``StoryNgramFusion.run``, but n-gram context uses
        only **predicted** previous words (greedy autoregressive), not oracle
        transcript words.
        """
        beta_used = beta if beta is not None else self.cfg.beta
        idx2word = decoder.idx2word
        chance = 1.0 / len(decoder.vocab)

        if verbose:
            print(f"\n{'─'*62}")
            print(
                f"  BLIND STORY N-GRAM (autoregressive ctx)  "
                f"({self.cfg.n}-gram, β={beta_used:.2f})"
            )
            print(f"{'─'*62}")

        fold_f1s, fold_accs, fold_top5s = [], [], []
        all_true, all_pred = [], []

        for fi, (logits_np, y_true, texts) in enumerate(
            zip(
                trans_results.fold_logits,
                trans_results.fold_val_ytrue,
                trans_results.fold_val_texts,
            ),
            start=1,
        ):
            if verbose:
                print(
                    f"  Fold {fi}/{len(trans_results.fold_logits)} "
                    f"({len(y_true)} words) …",
                    end=" ",
                    flush=True,
                )

            y_pred, top5 = rescore_fold_autoregressive(
                self, logits_np, idx2word, beta_used
            )

            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            ac = (y_pred == y_true).mean()
            t5 = np.mean([y_true[i] in top5[i] for i in range(len(y_true))])

            fold_f1s.append(f1)
            fold_accs.append(ac)
            fold_top5s.append(t5)
            all_true.extend(y_true.tolist())
            all_pred.extend(y_pred.tolist())

            if verbose:
                trans_f1 = f1_score(
                    y_true,
                    logits_np.argmax(axis=1),
                    average="macro",
                    zero_division=0,
                )
                print(f"macro-F1={f1*100:.2f}%  Δ={((f1-trans_f1)*100):+.2f}%")

        results = StoryNgramResults(
            fold_f1s=fold_f1s,
            fold_accs=fold_accs,
            fold_top5s=fold_top5s,
            y_true=all_true,
            y_pred=all_pred,
            idx2word=idx2word,
            beta=beta_used,
            n=self.cfg.n,
        )

        if verbose:
            trans_f1_mean = np.mean(trans_results.fold_f1s)
            delta = (results.macro_f1_mean - trans_f1_mean) * 100
            print(f"\n  Transformer     macro-F1 : {trans_f1_mean*100:.2f}%")
            print(
                f"  + Blind {self.cfg.n}-gram macro-F1 : "
                f"{results.macro_f1_mean*100:.2f}%  (Δ = {delta:+.2f}%)"
            )

        results.summary(chance)
        return results
