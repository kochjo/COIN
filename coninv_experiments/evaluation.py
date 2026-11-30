"""Scoring of a reconstruction against its ground truth, before and after the final projection."""

import numpy as np

from utils.matching import match_reconstruction_ground_truth


def score_reconstruction(original_data, reconstructed_data, dataset):
    """The TabLeak and CATS scores of a decoded reconstruction against its decoded ground truth."""
    matched, cost_all, *_ = match_reconstruction_ground_truth(
        original_data, reconstructed_data, dataset, mode="tableak"
    )
    _, cost_all_cats, *_ = match_reconstruction_ground_truth(
        original_data, reconstructed_data, dataset, mode="cats"
    )
    return {
        "mean_loss_tableak": float(np.mean(cost_all)),
        "mean_loss_cats": float(np.mean(cost_all_cats)),
        "cost_all": cost_all,
        "cost_all_cats": cost_all_cats,
        "constraint_violations": dataset.test_constraint_violations(
            matched, apply_equality_tolerance=True
        ),
        "reconstructed_data": matched,
    }


def score_final_projection(clamped, original_data, dataset):
    """
    `score_reconstruction` after the final projection, with its displacement and sweeps.

    :param clamped: (torch.tensor) The reconstruction after `post_process_continuous`.
    """
    decoded, report = dataset.decode_feasible(clamped)
    return {
        **score_reconstruction(original_data, decoded, dataset),
        "displacement": report["displacement"],
        "sweeps": report["sweeps"],
        "converged": report["converged"],
    }
