"""Loads the paper's results for `COIN_evaluation.ipynb` and `paper_figures.py`."""

import json
import sys
from itertools import takewhile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from coninv_experiments.common import REPO_ROOT, load_restarts
from coninv_experiments.experiment import AGGREGATIONS, ARMS, aggregate_restarts, attack_type, evaluate_attack, sample_batch
from coninv_experiments.run_paper_experiments import DRIVERS, ITERATIONS, N_SAMPLES, build_config, evaluation_jobs, tuning_jobs

RESULTS = REPO_ROOT / "results"
FINAL_ITERATION = ITERATIONS[-1]

DATASETS = {"adult": "Adult", "lcld": "LCLD", "fin_data": "FinData"}
MODELS = {"fc": "FC", "resnet": "ResNet", "tabm": "TabM"}
VARIANTS = {"a2": "A2", "alg_4_1": "Alg. 4.1", "gradient_loss": "gradient-loss rule", "fixed_rho": "fixed ρ"}

ARM_LABELS = {"naive": "TabLeak", "constrained": "COIN"}
AGGREGATION_LABELS = {"single": "first", "best": "best", "pooled": "median"}
ATTACKS = {
    attack_type(arm, aggregation): (ARM_LABELS[arm.name], AGGREGATION_LABELS[aggregation])
    for arm in ARMS
    for aggregation in AGGREGATIONS
}
MAIN = {"naive": "TabLeak", "constrained_pooled": "COIN"}

SCORE_COLUMNS = {
    "mean_loss_cats": "cats",
    "mean_loss_tableak": "tableak",
    "mean_loss_cats_projected": "cats_projected",
    "mean_loss_tableak_projected": "tableak_projected",
}
PERCENT = [*SCORE_COLUMNS.values(), "perfect", "perfect_projected"]


def bootstrap_ci(values, resamples=10_000, level=0.95):
    """A percentile bootstrap interval of the mean, from a fresh generator per call."""
    means = np.random.default_rng(0).choice(values, size=(resamples, len(values))).mean(axis=1)
    return np.quantile(means, [(1 - level) / 2, (1 + level) / 2])


def fc_job(dataset, variant="a2"):
    """A dataset's FC evaluation job under a penalty schedule."""
    return next(job for job in evaluation_jobs() if (job.dataset, job.model, job.variant) == (dataset, "fc", variant))


def job_shape(job):
    """A job's number of batches and its checkpoints."""
    config = build_config(job, 1)
    return config.n_samples, sorted(set(config.iterations_list))


def finished_samples(job):
    """The batches of a job that wrote every result at its last checkpoint."""
    n_samples, checkpoints = job_shape(job)
    finished = []
    for sample in range(1, n_samples + 1):
        path = RESULTS / job.name / f"sample{sample}" / f"metrics_iter{checkpoints[-1]}.csv"
        if path.exists() and pd.read_csv(path, usecols=["attack_type"]).attack_type.nunique() == len(ATTACKS):
            finished.append(sample)
    return finished


def finished_prefix(job):
    """The longest run of finished batches 1 to k of a job."""
    return list(takewhile(set(finished_samples(job)).__contains__, range(1, job_shape(job)[0] + 1)))


def perfect_share(column):
    """The share of rows with a per-row CATS of 1, up to rounding."""
    return column.map(lambda text: float(np.mean(np.isclose(json.loads(text), 1.0))))


def load_job(job, samples=None):
    """One job's metric rows in percent, of the batches `samples` or all."""
    n_samples, checkpoints = job_shape(job)
    samples = range(1, n_samples + 1) if samples is None else samples
    paths = [path for sample in samples for path in sorted((RESULTS / job.name / f"sample{sample}").glob("metrics_iter*.csv"))]
    metrics = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    assert not metrics.duplicated(["sample", "iteration", "attack_type"]).any(), f"{job.name} holds a result twice"
    assert len(metrics) == len(samples) * len(checkpoints) * len(ATTACKS), f"{job.name} is incomplete"
    arm, aggregation = zip(*metrics.attack_type.map(ATTACKS))
    frame = metrics.rename(columns={**SCORE_COLUMNS, "reconstruction_loss": "loss"}).assign(
        dataset=DATASETS[job.dataset],
        model=MODELS[job.model],
        variant=VARIANTS.get(job.variant, job.variant),
        arm=arm,
        aggregation=aggregation,
        main=metrics.attack_type.map(MAIN),
        perfect=perfect_share(metrics.cost_all_cats_json),
        perfect_projected=perfect_share(metrics.cost_all_cats_projected_json),
        projected_violation=metrics.constraint_violations_projected_json.map(lambda text: max(json.loads(text).values(), default=0.0)),
    )
    frame[PERCENT] *= 100
    keys = ["dataset", "model", "variant", "sample", "iteration", "attack_type", "arm", "aggregation", "main"]
    return frame[[*keys, *PERCENT, "loss", "projected_violation"]]


def fc_scores():
    """The metric rows of the three FC jobs under the per-constraint schedule."""
    return pd.concat([load_job(fc_job(dataset)) for dataset in DATASETS], ignore_index=True)


def infeasibility_measures(dataset, variant="a2"):
    """The infeasibility measure per result, batch and checkpoint, from `score_infeasibility.py`."""
    frame = pd.read_csv(RESULTS / fc_job(dataset, variant).name / "infeasibility.csv")
    measures = frame.groupby(["result", "sample", "iteration"]).violation.max().reset_index()
    return measures.assign(dataset=DATASETS[dataset], variant=VARIANTS[variant])


class ReadKeys(dict):
    """A feature dict that records the features a constraint reads."""

    def __init__(self, features):
        super().__init__(features)
        self.read = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)


FEATURE_TYPES = {
    frozenset({"cont"}): "numerical",
    frozenset({"cat"}): "categorical",
    frozenset({"cont", "cat"}): "hybrid",
}


def constraint_types():
    """Per constraint of every dataset: SCC or XCC, the types of the features its test reads, and
    whether it is an identity."""
    rows = []
    for key, label in DATASETS.items():
        driver, _ = DRIVERS[key]
        dataset = driver.build_dataset(build_config(fc_job(key), 1))
        decoded = dataset.decode_batch(dataset.get_Xtrain()[:32], standardized=dataset.standardized)
        identities = dataset.identities()
        for name, definition in dataset.constraint_definitions().items():
            features = ReadKeys(dataset._decoded_feature_dict(decoded))
            definition.evaluate_data(features)
            types = frozenset(dataset.train_feature_index_map[feature][0] for feature in features.read)
            rows.append({
                "dataset": label,
                "constraint": name,
                "scope": "SCC" if len(features.read) == 1 else "XCC",
                "features": FEATURE_TYPES[types],
                "identity": name in identities,
                "reads": ", ".join(sorted(features.read)),
            })
    constraints = pd.DataFrame(rows)
    assert (constraints[constraints.identity].scope == "XCC").all(), "an identity reads a single feature"
    return constraints


CANDIDATE, CAM, CAM_TOLERANCE = "best candidate", "CAM", 0.1


def replayed_scores(job):
    """COIN's best candidate at `CAM_TOLERANCE` and CAM, replayed from the saved restarts."""
    config = build_config(job, 1)._replace(selection_tolerance=CAM_TOLERANCE)
    driver, _ = DRIVERS[job.dataset]
    dataset = driver.build_dataset(config)
    rows = []
    for sample in range(1, N_SAMPLES + 1):
        X, _ = sample_batch(dataset, config, config.random_seed + sample)
        restarts = load_restarts(RESULTS / job.name / f"sample{sample}", FINAL_ITERATION, "constrained")
        replayed = aggregate_restarts(**restarts, dataset=dataset, config=config, use_constraints=True)
        loss = restarts["losses"][replayed.best]
        for aggregation, reconstruction in [(CANDIDATE, replayed.members[replayed.best]), (CAM, replayed.pooled)]:
            result = evaluate_attack(reconstruction, X, dataset, loss)
            rows.append({
                "sample": sample,
                "aggregation": aggregation,
                "cats": 100 * result["mean_loss_cats"],
                "cats_projected": 100 * result["final_projection"]["mean_loss_cats"],
            })
    return pd.DataFrame(rows).assign(dataset=DATASETS[job.dataset], arm="COIN")


def pooling_scores(scores=None):
    """
    CATS at 10k of the FC jobs under the per-constraint schedule as first, best candidate, median and
    CAM; TabLeak's CAM is its median. `scores` defaults to `fc_scores()`.
    """
    scores = fc_scores() if scores is None else scores
    final = scores[(scores.model == "FC") & (scores.variant == "A2") & (scores.iteration == FINAL_ITERATION)]
    tableak = final[final.arm == "TabLeak"]
    return pd.concat(
        [
            final[final.aggregation.isin(["first", "median"])],
            tableak[tableak.aggregation == "best"].assign(aggregation=CANDIDATE),
            tableak[tableak.aggregation == "median"].assign(aggregation=CAM),
            *(replayed_scores(fc_job(dataset)) for dataset in DATASETS),
        ],
        ignore_index=True,
    )[["dataset", "arm", "aggregation", "sample", "cats", "cats_projected"]]


def tuning_scores():
    """CATS before the projection of the tuning stage's per-constraint-schedule jobs and their common
    TabLeak attack."""
    frames = []
    for job in tuning_jobs():
        if not job.variant.startswith("a2"):
            continue
        n_samples, checkpoints = job_shape(job)
        paths = [path for sample in range(1, n_samples + 1) for path in sorted((RESULTS / job.name / f"sample{sample}").glob("metrics_iter*.csv"))]
        metrics = pd.concat((pd.read_csv(path, usecols=["sample", "iteration", "attack_type", "mean_loss_cats"]) for path in paths), ignore_index=True)
        assert not metrics.duplicated(["sample", "iteration", "attack_type"]).any(), f"{job.name} holds a result twice"
        assert len(metrics) == n_samples * len(checkpoints) * len(ARMS), f"{job.name} is incomplete"
        frames.append(metrics.assign(dataset=DATASETS[job.dataset], rho_init=job.overrides["rho_init"], rho_max=job.overrides["rho_max"]))
    scores = pd.concat(frames, ignore_index=True)
    naive = scores[scores.attack_type == "naive"]
    spread = naive.groupby(["dataset", "sample", "iteration"]).mean_loss_cats.agg(lambda values: values.max() - values.min())
    assert (spread == 0).all(), "TabLeak differs between the tuning jobs of a dataset"
    tableak = naive.drop_duplicates(["dataset", "sample", "iteration"]).assign(rho_init=np.nan, rho_max=np.nan)
    coin = scores[scores.attack_type == "constrained"]
    tuning = pd.concat([coin.assign(arm="COIN"), tableak.assign(arm="TabLeak")], ignore_index=True)
    return tuning.assign(cats=100 * tuning.mean_loss_cats)[["dataset", "arm", "rho_init", "rho_max", "sample", "iteration", "cats"]]
