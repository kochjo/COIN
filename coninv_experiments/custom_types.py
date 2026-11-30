from __future__ import annotations

from typing import NamedTuple, Sequence


class FinDataExperimentConfig(NamedTuple):
    """The experiment settings for FinData; `categorical_projection` is unused."""

    iterations_list: list[int]
    device: str
    random_seed: int
    override: bool
    max_n_cpus: int
    n_samples: int
    batch_size: int = 32
    local_batch_size: int | None = None
    # The attacked architecture, a key of `models.NETWORKS`.
    model: str = "fc"
    network_layout: Sequence[int] = (100, 100, 2)
    local_lr: float = 0.05
    n_local_epochs: int = 1
    categorical_projection: str = "ste"
    post_selection: int = 30
    pooling: str = "median"
    selection_tolerance: float = 0.0
    score_restarts: bool = False
    trace_period: int = 0
    rho_max: float = 1e4
    rho_init: float = 0.2
    rho_schedule: str = "relative_decrease_per_constraint"
    lr_scheduler: bool = True


class AdultExperimentConfig(NamedTuple):
    """The experiment settings for ADULT."""

    iterations_list: list[int]
    device: str
    random_seed: int
    override: bool
    max_n_cpus: int
    n_samples: int
    # The client's rows; it trains on them in local batches of local_batch_size, None for all at once.
    batch_size: int = 32
    local_batch_size: int | None = None
    # The attacked architecture, a key of `models.NETWORKS`.
    model: str = "fc"
    network_layout: Sequence[int] = (100, 100, 2)
    local_lr: float = 0.05
    n_local_epochs: int = 1
    categorical_projection: str = "ste"
    # Restarts per attack, pooled by `pooling`; the attack already returns softmax probabilities.
    post_selection: int = 30
    pooling: str = "median"
    # See `experiment.select_restart`; 0 picks the lowest loss.
    selection_tolerance: float = 0.0
    score_restarts: bool = False
    # Trace every trace_period inner steps and every dual step; 0 disables tracing.
    trace_period: int = 0
    rho_init: float = 0.2
    rho_max: float = 1e4
    rho_schedule: str = "relative_decrease_per_constraint"
    lr_scheduler: bool = False


class LcldExperimentConfig(NamedTuple):
    """The experiment settings for LCLD."""

    iterations_list: list[int]
    device: str
    random_seed: int
    override: bool
    max_n_cpus: int
    n_samples: int
    batch_size: int = 32
    local_batch_size: int | None = None
    # The attacked architecture, a key of `models.NETWORKS`.
    model: str = "fc"
    network_layout: Sequence[int] = (100, 100, 2)
    local_lr: float = 0.05
    n_local_epochs: int = 1
    categorical_projection: str = "ste"
    post_selection: int = 30
    pooling: str = "median"
    selection_tolerance: float = 0.0
    score_restarts: bool = False
    trace_period: int = 0
    rho_max: float = 1e4
    rho_init: float = 0.2
    rho_schedule: str = "relative_decrease_per_constraint"
    # Rows loaded from lcld_v2.csv.gz; None loads all 1.22M.
    max_samples: int | None = 200_000
    # Seeds the subsample and the train/test split, independently of random_seed.
    dataset_seed: int = 42
    lr_scheduler: bool = True
