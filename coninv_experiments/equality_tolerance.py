"""
The confusion matrix of each equality tolerance (`native`, `decoding`, `TabLeak`) on rows with a known
answer: feasible rows (ground truth jittered by 0.05 std, projected, clamped and decoded) and
violating rows (decoded ground truth with each derived feature permuted across rows). A positive
call is a violation.
"""

import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from coninv_experiments.run_paper_experiments import DRIVERS, Job, a2_rho, build_config
from datasets.constraint_dataset import TABLEAK_TOLERANCE
from utils.postprocess import post_process_continuous

TOLERANCES = {"native": None, "decoding": "decoding", "TabLeak": TABLEAK_TOLERANCE}
JITTERED_FEATURES = {
    "adult": ("age", "fnlwgt", "capital-gain", "capital-loss", "hours-per-week"),
    "fin_data": ("A", "H", "S", "I_supp", "D"),
    "lcld": (
        "loan_amnt",
        "int_rate",
        "annual_inc",
        "open_acc",
        "total_acc",
        "pub_rec",
        "pub_rec_bankruptcies",
        "month_since_earliest_cr_line",
    ),
}
JITTER = 0.05
N_ROWS = 5000
SEED = 42


def build_dataset(name):
    driver, _ = DRIVERS[name]
    return driver.build_dataset(
        build_config(Job("tuning", name, "fc", "tolerance", a2_rho(name)), 1)
    )


@contextmanager
def equality_tolerance(dataset, tolerance):
    previous = dataset.equality_tolerance
    dataset.equality_tolerance = tolerance
    try:
        yield dataset
    finally:
        dataset.equality_tolerance = previous


def ground_truth(dataset, generator, number_of_rows=N_ROWS):
    X = dataset.get_Xtrain()
    return X[torch.randperm(len(X), generator=generator)[:number_of_rows]]


def column_index(dataset, feature):
    return list(dataset.train_feature_index_map).index(feature)


def feasible_rows(dataset, X, jittered_features, generator):
    jittered = X.clone()
    for feature in jittered_features:
        index = dataset.train_feature_index_map[feature][1][0]
        jittered[:, index] += JITTER * torch.randn(len(X), generator=generator)
    jittered = post_process_continuous(jittered, dataset)
    repaired, report = dataset.project_to_feasible_set(
        jittered, categorical_write="hard", tolerance=0.0
    )
    return dataset.decode_batch(
        post_process_continuous(repaired, dataset), standardized=True
    ), report


def violating_rows(dataset, X, generator):
    truth = dataset.decode_batch(X.clone(), standardized=True)
    scrambled = truth.copy()
    changed = {}
    for name, definition in dataset.identities().items():
        index = column_index(dataset, definition.derived_feature)
        scrambled[:, index] = truth[
            torch.randperm(len(truth), generator=generator).numpy(), index
        ]
        changed[name] = scrambled[:, index].astype(np.float64) != truth[
            :, index
        ].astype(np.float64)
    return scrambled, changed


def flagged(dataset, batch, tolerance):
    with equality_tolerance(dataset, tolerance):
        return dataset.constraint_violation_masks(batch, apply_equality_tolerance=True)


def confusion(name):
    """TP, FN, TN and FP of every tolerance on every identity of one dataset, and the projection's report."""
    dataset = build_dataset(name)
    generator = torch.Generator().manual_seed(SEED)
    X = ground_truth(dataset, generator)
    feasible, report = feasible_rows(dataset, X, JITTERED_FEATURES[name], generator)
    violating, changed = violating_rows(dataset, X, generator)
    rows = []
    for tolerance_name, tolerance in TOLERANCES.items():
        on_feasible = flagged(dataset, feasible, tolerance)
        on_violating = flagged(dataset, violating, tolerance)
        for identity in dataset.identities():
            kept = changed[identity]
            rows.append(
                {
                    "dataset": name,
                    "identity": identity,
                    "tolerance": tolerance_name,
                    "TP": int(on_violating[identity][kept].sum()),
                    "FN": int((~on_violating[identity][kept]).sum()),
                    "TN": int((~on_feasible[identity]).sum()),
                    "FP": int(on_feasible[identity].sum()),
                    "dropped": int((~kept).sum()),
                }
            )
    return pd.DataFrame(rows), report
