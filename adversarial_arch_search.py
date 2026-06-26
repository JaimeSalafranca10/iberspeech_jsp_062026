"""
Adversarial iEEG Decoder — Architecture Search
===============================================
*** This python file was checked and commented using Generative AI and code assistance ***

Mirrors the architecture search performed on the seq-transformer, but applied to
*all three* architectural axes of AdversarialCausalDecoder:

  Axis 1 — Word encoder          (conv | mlp | gru  ×  encoder_dim)
  Axis 2 — Causal transformer    (d_model, n_layers, n_heads, dim_feedforward,
                                   dropout, pre_norm)
  Axis 3 — Adversarial branch    (disc_hidden_dim, disc_dropout, adv_pool_mode,
                                   lambda_adv, lambda_schedule, lambda_gamma)

Three search strategies are provided:

  grid_search()     — exhaustive over a user-supplied grid
  random_search()   — random samples from the search space (recommended for
                       large spaces; matches the seq-transformer approach)
  halving_search()  — Successive Halving (SHA): train N configs for a few epochs,
                       keep the top-k, re-train longer, repeat.  Finds good
                       architectures with far fewer total GPU-hours than grid search.

Usage
-----
    from adversarial_arch_search import AdvArchSearchSpace, AdvArchSearch

    search = AdvArchSearch(pooler, n_trials=20, n_cv_folds=3, num_epochs=15)
    report = search.random_search()
    search.plot_report(report)

    # Or successive halving (much faster):
    report = search.halving_search(n_initial=32, reduction_factor=3)
    search.plot_report(report)

    # Build the best model for a full CV run:
    best_cfg = report.best_config()
    from adversarial_word_decoder import AdversarialDecoder
    decoder  = AdversarialDecoder(pooler, config=best_cfg)
    results  = decoder.run_cv()
"""

from __future__ import annotations

import copy
import itertools
import math
import random
import time
import warnings
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import torch

from adversarial_word_decoder import (
    AdversarialConfig,
    AdversarialDecoder,
    AdversarialResults,
)


# ══════════════════════════════════════════════════════════════════════════════
# SEARCH SPACE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AdvArchSearchSpace:
    """
    Defines the hyperparameter ranges for architecture search.

    Each field is a *list* of candidate values.  During random search, one
    value is sampled uniformly from each list to form a trial config.  During
    grid search, the full Cartesian product is evaluated.

    Constraints enforced automatically
    ------------------------------------
    • d_model must be divisible by n_heads  →  incompatible pairs are skipped.
    • dim_feedforward defaults to 2 × d_model when set to None in a candidate.
    • disc_hidden_dim is clamped to ≤ d_model to avoid an over-powerful
      discriminator (see AdversarialConfig docstring).

    Architecture axes
    -----------------
    word_encoders        : which encoder front-ends to try
    word_encoder_dims    : internal width of the encoder (before projecting to d_model)
    d_models             : transformer model dimension
    n_layers_list        : number of transformer layers
    n_heads_list         : number of attention heads
    dim_feedforward_list : FFN hidden dim (None = 2 × d_model)
    dropouts             : shared dropout rate
    pre_norms            : whether to use Pre-LN (True) or Post-LN (False)

    Adversarial axes
    ----------------
    disc_hidden_dims     : subject-discriminator MLP hidden width
    disc_dropouts        : dropout inside the discriminator
    adv_pool_modes       : how to pool context_repr before the discriminator
    lambda_advs          : max gradient-reversal weight
    lambda_schedules     : whether to use the DANN ramp schedule
    lambda_gammas        : steepness of the ramp (only used when schedule=True)
    use_fgsms            : whether to apply FGSM input perturbation
    fgsm_epsilons        : FGSM ε budget (only used when use_fgsm=True)
    """

    # ── Word encoder ────────────────────────────────────────────────────────
    word_encoders        : List[str]           = field(default_factory=lambda: ['conv', 'gru', 'mlp'])
    word_encoder_dims    : List[int]           = field(default_factory=lambda: [32, 64])

    # ── Transformer ─────────────────────────────────────────────────────────
    d_models             : List[int]           = field(default_factory=lambda: [64, 128])
    n_layers_list        : List[int]           = field(default_factory=lambda: [1, 2, 3])
    n_heads_list         : List[int]           = field(default_factory=lambda: [2, 4])
    dim_feedforward_list : List[Optional[int]] = field(default_factory=lambda: [None, 256])
    dropouts             : List[float]         = field(default_factory=lambda: [0.1, 0.3])
    pre_norms            : List[bool]          = field(default_factory=lambda: [True, False])

    # ── Adversarial branch ──────────────────────────────────────────────────
    disc_hidden_dims     : List[int]           = field(default_factory=lambda: [32, 64])
    disc_dropouts        : List[float]         = field(default_factory=lambda: [0.2, 0.3])
    adv_pool_modes       : List[str]           = field(default_factory=lambda: ['mean', 'last'])
    lambda_advs          : List[float]         = field(default_factory=lambda: [0.5, 1.0, 1.5])
    lambda_schedules     : List[bool]          = field(default_factory=lambda: [True])
    lambda_gammas        : List[float]         = field(default_factory=lambda: [10.0])
    use_fgsms            : List[bool]          = field(default_factory=lambda: [False])
    fgsm_epsilons        : List[float]         = field(default_factory=lambda: [0.01])

    # ────────────────────────────────────────────────────────────────────────

    def _is_valid(self, d_model: int, n_heads: int) -> bool:
        return d_model % n_heads == 0

    def _make_config(
        self,
        word_encoder        : str,
        word_encoder_dim    : int,
        d_model             : int,
        n_layers            : int,
        n_heads             : int,
        dim_feedforward_raw : Optional[int],
        dropout             : float,
        pre_norm            : bool,
        disc_hidden_dim     : int,
        disc_dropout        : float,
        adv_pool_mode       : str,
        lambda_adv          : float,
        lambda_schedule     : bool,
        lambda_gamma        : float,
        use_fgsm            : bool,
        fgsm_epsilon        : float,
        # Passed through from the search driver
        batch_size          : int,
        learning_rate       : float,
        num_epochs          : int,
        weight_decay        : float,
        n_cv_folds          : int,
    ) -> Optional[AdversarialConfig]:
        if not self._is_valid(d_model, n_heads):
            return None
        dim_feedforward = dim_feedforward_raw if dim_feedforward_raw else 2 * d_model
        disc_hidden_dim = min(disc_hidden_dim, d_model)
        return AdversarialConfig(
            word_encoder        = word_encoder,
            word_encoder_dim    = word_encoder_dim,
            d_model             = d_model,
            n_layers            = n_layers,
            n_heads             = n_heads,
            dim_feedforward     = dim_feedforward,
            dropout             = dropout,
            pre_norm            = pre_norm,
            disc_hidden_dim     = disc_hidden_dim,
            disc_dropout        = disc_dropout,
            adv_pool_mode       = adv_pool_mode,
            lambda_adv          = lambda_adv,
            lambda_schedule     = lambda_schedule,
            lambda_gamma        = lambda_gamma,
            use_fgsm            = use_fgsm,
            fgsm_epsilon        = fgsm_epsilon,
            batch_size          = batch_size,
            learning_rate       = learning_rate,
            num_epochs          = num_epochs,
            weight_decay        = weight_decay,
            n_cv_folds          = n_cv_folds,
        )

    def sample_random(
        self,
        rng        : random.Random,
        **train_kw : Any,
    ) -> Optional[AdversarialConfig]:
        """Draw one random config from the space.  Returns None on invalid pair."""
        return self._make_config(
            word_encoder        = rng.choice(self.word_encoders),
            word_encoder_dim    = rng.choice(self.word_encoder_dims),
            d_model             = rng.choice(self.d_models),
            n_layers            = rng.choice(self.n_layers_list),
            n_heads             = rng.choice(self.n_heads_list),
            dim_feedforward_raw = rng.choice(self.dim_feedforward_list),
            dropout             = rng.choice(self.dropouts),
            pre_norm            = rng.choice(self.pre_norms),
            disc_hidden_dim     = rng.choice(self.disc_hidden_dims),
            disc_dropout        = rng.choice(self.disc_dropouts),
            adv_pool_mode       = rng.choice(self.adv_pool_modes),
            lambda_adv          = rng.choice(self.lambda_advs),
            lambda_schedule     = rng.choice(self.lambda_schedules),
            lambda_gamma        = rng.choice(self.lambda_gammas),
            use_fgsm            = rng.choice(self.use_fgsms),
            fgsm_epsilon        = rng.choice(self.fgsm_epsilons),
            **train_kw,
        )

    def all_combinations(self, **train_kw: Any) -> List[AdversarialConfig]:
        """Return the full Cartesian product (for grid search)."""
        keys = [
            'word_encoder', 'word_encoder_dim', 'd_model', 'n_layers',
            'n_heads', 'dim_feedforward_raw', 'dropout', 'pre_norm',
            'disc_hidden_dim', 'disc_dropout', 'adv_pool_mode',
            'lambda_adv', 'lambda_schedule', 'lambda_gamma',
            'use_fgsm', 'fgsm_epsilon',
        ]
        lists = [
            self.word_encoders, self.word_encoder_dims, self.d_models,
            self.n_layers_list, self.n_heads_list, self.dim_feedforward_list,
            self.dropouts, self.pre_norms, self.disc_hidden_dims,
            self.disc_dropouts, self.adv_pool_modes, self.lambda_advs,
            self.lambda_schedules, self.lambda_gammas,
            self.use_fgsms, self.fgsm_epsilons,
        ]
        configs = []
        for combo in itertools.product(*lists):
            cfg = self._make_config(**dict(zip(keys, combo)), **train_kw)
            if cfg is not None:
                configs.append(cfg)
        return configs

    @property
    def n_combinations(self) -> int:
        n = 1
        for lst in [
            self.word_encoders, self.word_encoder_dims, self.d_models,
            self.n_layers_list, self.n_heads_list, self.dim_feedforward_list,
            self.dropouts, self.pre_norms, self.disc_hidden_dims,
            self.disc_dropouts, self.adv_pool_modes, self.lambda_advs,
            self.lambda_schedules, self.lambda_gammas,
            self.use_fgsms, self.fgsm_epsilons,
        ]:
            n *= len(lst)
        return n


# ══════════════════════════════════════════════════════════════════════════════
# TRIAL RESULT
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrialResult:
    """Stores the outcome of one architecture trial."""
    trial_id             : int
    config               : AdversarialConfig
    macro_f1_mean        : float
    macro_f1_std         : float
    acc_mean             : float
    top5_mean            : float
    disc_acc_final       : float   # subject discriminator acc (lower → more invariant)
    disc_chance          : float
    n_params             : int
    wall_time_s          : float
    num_epochs_trained   : int
    status               : str     # 'ok' | 'failed' | 'pruned'
    error_msg            : str = ''

    @property
    def invariance_gap(self) -> float:
        """disc_acc − chance.  Small positive = good subject invariance."""
        return self.disc_acc_final - self.disc_chance

    def as_dict(self) -> Dict[str, Any]:
        cfg = self.config
        return {
            'trial_id'           : self.trial_id,
            'status'             : self.status,
            'macro_f1_mean'      : round(self.macro_f1_mean * 100, 3),
            'macro_f1_std'       : round(self.macro_f1_std  * 100, 3),
            'acc_mean'           : round(self.acc_mean       * 100, 3),
            'top5_mean'          : round(self.top5_mean      * 100, 3),
            'disc_acc_final_%'   : round(self.disc_acc_final * 100, 3),
            'disc_chance_%'      : round(self.disc_chance    * 100, 3),
            'invariance_gap_pp'  : round(self.invariance_gap * 100, 3),
            'n_params'           : self.n_params,
            'wall_time_s'        : round(self.wall_time_s, 1),
            'num_epochs'         : self.num_epochs_trained,
            # Architecture fields
            'word_encoder'       : cfg.word_encoder,
            'word_encoder_dim'   : cfg.word_encoder_dim,
            'd_model'            : cfg.d_model,
            'n_layers'           : cfg.n_layers,
            'n_heads'            : cfg.n_heads,
            'dim_feedforward'    : cfg.dim_feedforward,
            'dropout'            : cfg.dropout,
            'pre_norm'           : cfg.pre_norm,
            'disc_hidden_dim'    : cfg.disc_hidden_dim,
            'disc_dropout'       : cfg.disc_dropout,
            'adv_pool_mode'      : cfg.adv_pool_mode,
            'lambda_adv'         : cfg.lambda_adv,
            'lambda_schedule'    : cfg.lambda_schedule,
            'lambda_gamma'       : cfg.lambda_gamma,
            'use_fgsm'           : cfg.use_fgsm,
            'fgsm_epsilon'       : cfg.fgsm_epsilon,
        }


# ══════════════════════════════════════════════════════════════════════════════
# SEARCH REPORT
# ══════════════════════════════════════════════════════════════════════════════

class AdvArchSearchReport:
    """
    Aggregates all TrialResult objects from a search run and offers
    ranking, export, and plotting helpers.

    Ranking primary key  : macro_f1_mean  (higher = better word decoding)
    Secondary sort       : invariance_gap (lower = better subject invariance)
    """

    def __init__(self, trials: List[TrialResult], search_strategy: str):
        self.trials           = trials
        self.search_strategy  = search_strategy
        self._df: Optional[pd.DataFrame] = None

    # ── DataFrame ─────────────────────────────────────────────────────────────

    def to_dataframe(self, ok_only: bool = True) -> pd.DataFrame:
        rows = [t.as_dict() for t in self.trials
                if (not ok_only or t.status == 'ok')]
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df = df.sort_values(['macro_f1_mean', 'invariance_gap_pp'],
                            ascending=[False, True]).reset_index(drop=True)
        self._df = df
        return df

    # ── Best config ────────────────────────────────────────────────────────────

    def best_config(self) -> AdversarialConfig:
        """Return the AdversarialConfig that achieved the highest macro-F1."""
        ok = [t for t in self.trials if t.status == 'ok']
        if not ok:
            raise RuntimeError("No successful trials in the search report.")
        best = max(ok, key=lambda t: t.macro_f1_mean)
        return best.config

    def best_invariant_config(self, min_f1_pct: float = 0.0) -> AdversarialConfig:
        """
        Return the most subject-invariant config whose macro-F1 ≥ min_f1_pct.
        Useful when you want to trade a small amount of accuracy for strong
        subject invariance.
        """
        ok = [t for t in self.trials
              if t.status == 'ok' and t.macro_f1_mean * 100 >= min_f1_pct]
        if not ok:
            raise RuntimeError(f"No trials with macro-F1 ≥ {min_f1_pct}%.")
        most_inv = min(ok, key=lambda t: t.invariance_gap)
        return most_inv.config

    # ── Summary ────────────────────────────────────────────────────────────────

    def summary(self, top_n: int = 5):
        ok = [t for t in self.trials if t.status == 'ok']
        failed = len(self.trials) - len(ok)
        print(f"\n{'═'*68}")
        print(f"  ADVERSARIAL ARCH SEARCH — {self.search_strategy.upper()}")
        print(f"{'═'*68}")
        print(f"  Trials: {len(self.trials)}  |  OK: {len(ok)}  |  Failed/Pruned: {failed}")
        if not ok:
            print("  ⚠  No successful trials."); return

        best = max(ok, key=lambda t: t.macro_f1_mean)
        most_inv = min(ok, key=lambda t: t.invariance_gap)

        print(f"\n  Best macro-F1  : {best.macro_f1_mean*100:.2f}%  "
              f"(trial #{best.trial_id}  {best.config.label})")
        print(f"  Most invariant : disc gap={most_inv.invariance_gap*100:+.2f}pp  "
              f"(trial #{most_inv.trial_id})")

        df = self.to_dataframe()
        print(f"\n  Top-{min(top_n, len(df))} by macro-F1:\n")
        cols = ['trial_id', 'macro_f1_mean', 'macro_f1_std', 'acc_mean',
                'disc_acc_final_%', 'invariance_gap_pp',
                'word_encoder', 'd_model', 'n_layers', 'n_heads',
                'lambda_adv', 'adv_pool_mode', 'n_params']
        print(df[cols].head(top_n).to_string(index=False))
        print(f"{'═'*68}")

    def save_csv(self, path: str):
        self.to_dataframe(ok_only=False).to_csv(path, index=False)
        print(f"✓ Results saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN SEARCH DRIVER
# ══════════════════════════════════════════════════════════════════════════════

class AdvArchSearch:
    """
    Architecture search for AdversarialCausalDecoder.

    Parameters
    ----------
    pooler          : fitted MultiSubjectWordPooler
    search_space    : AdvArchSearchSpace (default: built-in defaults)
    n_trials        : number of random trials (random_search only)
    n_cv_folds      : CV folds used during search (lower = faster; use 3)
    num_epochs      : epochs per trial (lower = faster; use 15–20 for screening)
    batch_size      : batch size for all trial runs
    learning_rate   : LR for all trial runs
    weight_decay    : weight decay for all trial runs
    random_seed     : seed for reproducibility
    verbose         : 0 = silent, 1 = per-trial summary, 2 = full training log

    Successive Halving extras (halving_search)
    ------------------------------------------
    n_initial       : number of configs in round 0
    reduction_factor: fraction of configs eliminated each round (η)
    min_epochs      : epochs in round 0  (doubled each round)
    """

    def __init__(
        self,
        pooler,
        search_space    : Optional[AdvArchSearchSpace] = None,
        n_trials        : int   = 20,
        n_cv_folds      : int   = 3,
        num_epochs      : int   = 15,
        batch_size      : int   = 16,
        learning_rate   : float = 5e-4,
        weight_decay    : float = 1e-4,
        random_seed     : int   = 42,
        verbose         : int   = 1,
    ):
        self.pooler         = pooler
        self.space          = search_space or AdvArchSearchSpace()
        self.n_trials       = n_trials
        self.n_cv_folds     = n_cv_folds
        self.num_epochs     = num_epochs
        self.batch_size     = batch_size
        self.learning_rate  = learning_rate
        self.weight_decay   = weight_decay
        self.verbose        = verbose
        self._rng           = random.Random(random_seed)
        self._torch_seed    = random_seed

        self._train_kw = dict(
            batch_size    = batch_size,
            learning_rate = learning_rate,
            num_epochs    = num_epochs,
            weight_decay  = weight_decay,
            n_cv_folds    = n_cv_folds,
        )

        if verbose >= 1:
            print(f"\n✓ AdvArchSearch ready")
            print(f"  Search space   : ~{self.space.n_combinations:,} valid combinations")
            print(f"  n_trials       : {n_trials}")
            print(f"  epochs/trial   : {num_epochs}  |  CV folds : {n_cv_folds}")

    # ── Internal trial runner ──────────────────────────────────────────────────

    def _run_trial(
        self,
        trial_id   : int,
        config     : AdversarialConfig,
        num_epochs : Optional[int] = None,
        tag        : str = '',
    ) -> TrialResult:
        """Run a single architecture trial and return a TrialResult."""
        if num_epochs is not None:
            config = copy.deepcopy(config)
            config.num_epochs = num_epochs

        torch.manual_seed(self._torch_seed)

        if self.verbose >= 1:
            print(f"\n  Trial {trial_id:>3}{tag}  |  {config.label}")
            print(f"           enc={config.word_encoder}({config.word_encoder_dim})"
                  f"  d={config.d_model}  L={config.n_layers}  h={config.n_heads}"
                  f"  ff={config.dim_feedforward}  drop={config.dropout}"
                  f"  pre_norm={config.pre_norm}")
            print(f"           disc_hid={config.disc_hidden_dim}"
                  f"  pool={config.adv_pool_mode}"
                  f"  λ={config.lambda_adv}({'sched' if config.lambda_schedule else 'fixed'})"
                  f"  fgsm={config.use_fgsm}")

        t0 = time.time()
        try:
            dec = AdversarialDecoder(
                self.pooler, config=config, verbose=max(0, self.verbose - 1)
            )
            n_params = dec._estimate_params()
            results  = dec.run_cv()
            elapsed  = time.time() - t0

            trial = TrialResult(
                trial_id           = trial_id,
                config             = config,
                macro_f1_mean      = results.macro_f1_mean,
                macro_f1_std       = results.macro_f1_std,
                acc_mean           = results.acc_mean,
                top5_mean          = results.top5_mean,
                disc_acc_final     = results.subject_invariance_score,
                disc_chance        = results.disc_chance,
                n_params           = n_params,
                wall_time_s        = elapsed,
                num_epochs_trained = config.num_epochs,
                status             = 'ok',
            )

            if self.verbose >= 1:
                print(f"           → macro-F1={trial.macro_f1_mean*100:.2f}%  "
                      f"acc={trial.acc_mean*100:.2f}%  "
                      f"disc={trial.disc_acc_final*100:.2f}%  "
                      f"({elapsed:.0f}s  {n_params:,} params)")
            return trial

        except Exception as exc:
            elapsed = time.time() - t0
            if self.verbose >= 1:
                print(f"           ✗ FAILED  ({exc})")
            return TrialResult(
                trial_id=trial_id, config=config,
                macro_f1_mean=0., macro_f1_std=0., acc_mean=0., top5_mean=0.,
                disc_acc_final=1., disc_chance=1.,
                n_params=0, wall_time_s=elapsed,
                num_epochs_trained=0, status='failed', error_msg=str(exc),
            )

    # ─────────────────────────────────────────────────────────────────────────
    # RANDOM SEARCH
    # ─────────────────────────────────────────────────────────────────────────

    def random_search(self, n_trials: Optional[int] = None) -> AdvArchSearchReport:
        """
        Sample n_trials configurations uniformly at random from the search space.
        Invalid (d_model, n_heads) pairs are skipped — retries up to 3×n_trials.

        This is the same strategy used for the seq-transformer: cheap, parallelisable,
        and empirically competitive with Bayesian methods for spaces of this size.
        """
        n = n_trials or self.n_trials
        print(f"\n{'═'*68}")
        print(f"  ADVERSARIAL ARCH SEARCH — RANDOM SEARCH  ({n} trials)")
        print(f"{'═'*68}")

        trials     : List[TrialResult] = []
        attempts   = 0
        max_tries  = n * 3

        while len(trials) < n and attempts < max_tries:
            attempts += 1
            cfg = self.space.sample_random(self._rng, **self._train_kw)
            if cfg is None:
                continue   # invalid (d_model, n_heads) pair — skip
            trial = self._run_trial(len(trials) + 1, cfg)
            trials.append(trial)

        report = AdvArchSearchReport(trials, search_strategy='random')
        report.summary()
        return report

    # ─────────────────────────────────────────────────────────────────────────
    # GRID SEARCH
    # ─────────────────────────────────────────────────────────────────────────

    def grid_search(self) -> AdvArchSearchReport:
        """
        Evaluate every valid combination in the search space.
        Only practical when the space is small (< ~50 configs).
        Use AdvArchSearchSpace.n_combinations to check first.
        """
        configs = self.space.all_combinations(**self._train_kw)
        print(f"\n{'═'*68}")
        print(f"  ADVERSARIAL ARCH SEARCH — GRID SEARCH  ({len(configs)} configs)")
        print(f"{'═'*68}")
        if len(configs) > 100:
            print("  ⚠  Large grid — consider random_search() or halving_search().")

        trials = [self._run_trial(i + 1, cfg) for i, cfg in enumerate(configs)]
        report = AdvArchSearchReport(trials, search_strategy='grid')
        report.summary()
        return report

    # ─────────────────────────────────────────────────────────────────────────
    # SUCCESSIVE HALVING
    # ─────────────────────────────────────────────────────────────────────────

    def halving_search(
        self,
        n_initial        : int = 32,
        reduction_factor : int = 3,
        min_epochs       : int = 5,
    ) -> AdvArchSearchReport:
        """
        Successive Halving (SHA) — Jamieson & Talwalkar, 2016.

        Round 0: train n_initial configs for min_epochs each.
        Round r: keep top 1/η, train for min_epochs × η^r each.
        Repeat until ≤ 1 config remains or epochs ≥ num_epochs.

        This allocates the full epoch budget (self.num_epochs) only to the
        most promising architectures, saving substantial compute vs. grid search.

        Parameters
        ----------
        n_initial        : number of configs in round 0
        reduction_factor : η — inverse of the keep fraction each round
        min_epochs       : epochs in round 0 (each round multiplies by η)
        """
        print(f"\n{'═'*68}")
        print(f"  ADVERSARIAL ARCH SEARCH — SUCCESSIVE HALVING")
        print(f"  n_initial={n_initial}  η={reduction_factor}  min_epochs={min_epochs}")
        print(f"{'═'*68}")

        # Sample initial configs
        configs : List[AdversarialConfig] = []
        attempts = 0
        while len(configs) < n_initial and attempts < n_initial * 5:
            attempts += 1
            cfg = self.space.sample_random(self._rng, **{
                **self._train_kw, 'num_epochs': min_epochs
            })
            if cfg is not None:
                configs.append(cfg)

        all_trials   : List[TrialResult] = []
        trial_id_ctr = 0
        surviving    = configs[:]
        round_idx    = 0

        while len(surviving) > 0:
            n_epochs = min(min_epochs * (reduction_factor ** round_idx),
                           self.num_epochs)
            n_keep   = max(1, len(surviving) // reduction_factor)

            print(f"\n  ── Round {round_idx}  "
                  f"{len(surviving)} configs × {n_epochs} epochs "
                  f"→ keep top {n_keep}")

            round_results : List[TrialResult] = []
            for cfg in surviving:
                trial_id_ctr += 1
                tr = self._run_trial(
                    trial_id_ctr, cfg, num_epochs=int(n_epochs),
                    tag=f'  [r{round_idx}]',
                )
                round_results.append(tr)
                all_trials.append(tr)

            # If this is the final round (full budget), stop
            if n_epochs >= self.num_epochs or len(surviving) <= 1:
                break

            # Rank survivors by macro-F1, keep top n_keep
            ok = sorted(
                [r for r in round_results if r.status == 'ok'],
                key=lambda r: r.macro_f1_mean, reverse=True,
            )
            surviving = [r.config for r in ok[:n_keep]]
            round_idx += 1

            print(f"  ✓ Kept configs: "
                  + ", ".join(f"#{r.trial_id}({r.macro_f1_mean*100:.1f}%)"
                               for r in ok[:n_keep]))

        # If the surviving winner was not yet trained for the full budget,
        # do one final full-length run.
        final_rounds = [
            r for r in all_trials
            if r.status == 'ok' and r.num_epochs_trained >= self.num_epochs
        ]
        if not final_rounds and surviving:
            print(f"\n  Final evaluation: training best survivor for full "
                  f"{self.num_epochs} epochs …")
            best_cfg = surviving[0]
            trial_id_ctr += 1
            final_tr = self._run_trial(
                trial_id_ctr, best_cfg,
                num_epochs=self.num_epochs, tag='  [FINAL]'
            )
            all_trials.append(final_tr)

        report = AdvArchSearchReport(all_trials, search_strategy='halving')
        report.summary()
        return report


# ══════════════════════════════════════════════════════════════════════════════
# VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_arch_search_report(
    report    : AdvArchSearchReport,
    save_path : Optional[str] = None,
    top_n     : int = 15,
):
    """
    6-panel architecture search visualisation.

    A — Macro-F1 per trial (sorted by score)
    B — Scatter: macro-F1 vs subject invariance gap
    C — macro-F1 grouped by word encoder type
    D — macro-F1 vs d_model
    E — macro-F1 vs n_layers
    F — macro-F1 vs lambda_adv
    """
    df = report.to_dataframe(ok_only=True)
    if df.empty:
        print("No successful trials to plot."); return

    fig = plt.figure(figsize=(22, 14))
    fig.suptitle(
        f"Adversarial Encoder Architecture Search  —  "
        f"{report.search_strategy.title()}\n"
        f"{len(df)} successful trials  |  "
        f"Best macro-F1: {df['macro_f1_mean'].max():.2f}%  "
        f"(Trial #{df.iloc[0]['trial_id']})",
        fontsize=12, fontweight='bold',
    )
    gs   = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.38)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

    # ── A: ranked bar chart ───────────────────────────────────────────────────
    ax = axes[0]
    top = df.head(top_n)
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(top)))[::-1]
    bars = ax.barh(
        [f"#{int(r['trial_id'])}  {r['word_encoder']}  d={int(r['d_model'])}"
         f"  L={int(r['n_layers'])}  λ={r['lambda_adv']}"
         for _, r in top.iterrows()][::-1],
        top['macro_f1_mean'].values[::-1],
        xerr=top['macro_f1_std'].values[::-1],
        color=colors, edgecolor='white', lw=0.4, capsize=3,
    )
    for bar, val in zip(bars, top['macro_f1_mean'].values[::-1]):
        ax.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}%', va='center', fontsize=7.5)
    ax.set_xlabel('Macro-F1 (%)')
    ax.set_title(f'Top-{min(top_n, len(top))} Architectures (ranked)', fontweight='bold')
    ax.grid(alpha=0.3, axis='x')

    # ── B: F1 vs invariance gap ───────────────────────────────────────────────
    ax = axes[1]
    sc = ax.scatter(
        df['invariance_gap_pp'], df['macro_f1_mean'],
        c=df['macro_f1_mean'], cmap='RdYlGn',
        s=60, edgecolors='grey', lw=0.4, alpha=0.85,
    )
    plt.colorbar(sc, ax=ax, label='Macro-F1 (%)')
    ax.axvline(0, color='crimson', ls='--', lw=1.2,
               label='Perfect invariance')
    # Annotate top-3
    for _, row in df.head(3).iterrows():
        ax.annotate(
            f"#{int(row['trial_id'])}",
            (row['invariance_gap_pp'], row['macro_f1_mean']),
            fontsize=8, ha='left', va='bottom',
            xytext=(2, 2), textcoords='offset points',
        )
    ax.set_xlabel('Invariance gap (disc_acc − chance)  [pp]')
    ax.set_ylabel('Macro-F1 (%)')
    ax.set_title('Accuracy vs Subject Invariance Trade-off', fontweight='bold')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # ── C: grouped by word encoder ────────────────────────────────────────────
    ax = axes[2]
    enc_groups = df.groupby('word_encoder')['macro_f1_mean']
    encs   = list(enc_groups.groups.keys())
    means  = [enc_groups.get_group(e).mean() for e in encs]
    stds   = [enc_groups.get_group(e).std(ddof=0) for e in encs]
    counts = [enc_groups.get_group(e).count() for e in encs]
    pal    = ['#4c72b0', '#dd8452', '#55a868']
    bars2  = ax.bar(encs, means, yerr=stds, capsize=6,
                    color=pal[:len(encs)], edgecolor='black', alpha=0.85)
    for bar, m, s, n in zip(bars2, means, stds, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.1,
                f'{m:.2f}%\n(n={n})', ha='center', fontsize=8, fontweight='bold')
    ax.set_ylabel('Macro-F1 (%)')
    ax.set_title('Macro-F1 by Word Encoder Type\n(mean ± SD)', fontweight='bold')
    ax.grid(alpha=0.3, axis='y')

    # ── D: F1 vs d_model ──────────────────────────────────────────────────────
    ax = axes[3]
    _box_by_group(ax, df, 'n_layers', 'macro_f1_mean',
                  xlabel='n_layers', ylabel='Macro-F1 (%)',
                  title='Macro-F1 vs n_layers')

    # ── E: F1 vs n_layers ─────────────────────────────────────────────────────
    ax = axes[4]
    _box_by_group(ax, df, 'd_model', 'macro_f1_mean',
                  xlabel='d_model', ylabel='Macro-F1 (%)',
                  title='Macro-F1 vs d_model')

    # ── F: F1 vs lambda_adv ───────────────────────────────────────────────────
    ax = axes[5]
    _scatter_by_group(ax, df, 'lambda_adv', 'macro_f1_mean',
                      group_col='word_encoder',
                      xlabel='λ (gradient reversal weight)',
                      ylabel='Macro-F1 (%)',
                      title='Macro-F1 vs λ  (coloured by encoder)')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Architecture search plot saved → {save_path}")
    plt.show()


def _box_by_group(
    ax         : plt.Axes,
    df         : pd.DataFrame,
    group_col  : str,
    value_col  : str,
    xlabel     : str,
    ylabel     : str,
    title      : str,
):
    """Box-plot of value_col grouped by group_col."""
    groups = sorted(df[group_col].unique())
    data   = [df[df[group_col] == g][value_col].values for g in groups]
    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color='black', lw=2))
    colors = plt.cm.tab10(np.linspace(0, 1, len(groups)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels([str(g) for g in groups])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')


def _scatter_by_group(
    ax         : plt.Axes,
    df         : pd.DataFrame,
    x_col      : str,
    y_col      : str,
    group_col  : str,
    xlabel     : str,
    ylabel     : str,
    title      : str,
):
    """Scatter coloured by a categorical group."""
    palette = plt.cm.tab10(np.linspace(0, 1, df[group_col].nunique()))
    for i, grp in enumerate(df[group_col].unique()):
        sub = df[df[group_col] == grp]
        ax.scatter(sub[x_col], sub[y_col], label=grp, color=palette[i],
                   s=55, edgecolors='grey', lw=0.4, alpha=0.8)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight='bold')
    ax.legend(fontsize=8, title=group_col)
    ax.grid(alpha=0.3)


# ══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE PRESETS
# ══════════════════════════════════════════════════════════════════════════════

def small_search_space() -> AdvArchSearchSpace:
    """Fast space (~72 valid combinations) for debugging."""
    return AdvArchSearchSpace(
        word_encoders        = ['conv', 'gru'],
        word_encoder_dims    = [32],
        d_models             = [64, 128],
        n_layers_list        = [1, 2],
        n_heads_list         = [4],
        dim_feedforward_list = [None],
        dropouts             = [0.2],
        pre_norms            = [True],
        disc_hidden_dims     = [64],
        disc_dropouts        = [0.3],
        adv_pool_modes       = ['mean'],
        lambda_advs          = [0.5, 1.0],
        lambda_schedules     = [True],
        lambda_gammas        = [10.0],
        use_fgsms            = [False],
        fgsm_epsilons        = [0.01],
    )


def full_search_space() -> AdvArchSearchSpace:
    """Comprehensive space; use with random_search(n_trials=30+)."""
    return AdvArchSearchSpace(
        word_encoders        = ['conv', 'gru', 'mlp'],
        word_encoder_dims    = [32, 64],
        d_models             = [64, 128, 256],
        n_layers_list        = [1, 2, 3, 4],
        n_heads_list         = [2, 4, 8],
        dim_feedforward_list = [None, 256, 512],
        dropouts             = [0.1, 0.2, 0.3],
        pre_norms            = [True, False],
        disc_hidden_dims     = [32, 64, 128],
        disc_dropouts        = [0.1, 0.2, 0.3],
        adv_pool_modes       = ['mean', 'last'],
        lambda_advs          = [0.25, 0.5, 1.0, 1.5, 2.0],
        lambda_schedules     = [True, False],
        lambda_gammas        = [5.0, 10.0],
        use_fgsms            = [False, True],
        fgsm_epsilons        = [0.005, 0.01, 0.02],
    )

