from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment

if TYPE_CHECKING:
    # an eager import would be circular
    from datasets.constraint_dataset import ConstraintDataset


def match_reconstruction_ground_truth(
    target_batch,
    reconstructed_batch,
    dataset: "ConstraintDataset",
    return_indices=False,
    match_based_on="all",
    mode="cats",
):
    """
    For a reconstructed batch of which we do not know the order of datapoints reconstructed, as the loss and hence the
    gradient of the loss is permutation invariant with respect to the input batch, this function calculates the optimal
    reordering i.e. matching to the ground truth batch to get the minimal reconstruction error. It uses the
    reconstruction score 'categorical_accuracy_continuous_tolerance_score'.

    Under CATS, the categorical and continuous costs each count the violations of all constraints, as a
    cross-column constraint cannot be split by feature type.

    :param target_batch: (np.ndarray) The target batch in mixed representation.
    :param reconstructed_batch: (np.ndarray) The reconstructed batch in mixed representation.
    :param dataset: (ConstraintDataset) The dataset containing the reference information.
    :param return_indices: (bool) Trigger to return the matching index map as well.
    :param match_based_on: (str) Select based on which feature type to match. Available are 'all', 'cat', 'cont'.
    :param mode: (str) The metric: 'tableak', 'cats' (the Constraint-Aware TabLeak Score) or 'gower'.
    :return: reordered_reconstructed_batch (np.ndarray), batch_cost_all (np.ndarray), batch_cost_cat (np.ndarray),
        batch_cost_cont (np.ndarray): The correctly reordered reconstructed batch, and the per-row values of the
        optimal matching over all features, only the categorical ones and only the continuous ones. They are scores
        for 'tableak' and 'cats' and distances for 'gower'.
    """
    if match_based_on not in ["all", "cat", "cont"]:
        raise ValueError(
            "Invalid match_based_on. Please choose either 'all', 'cat', or 'cont'."
        )
    if mode not in ["tableak", "cats", "gower"]:
        raise ValueError(
            "Invalid mode. Please choose either 'tableak', 'cats', or 'gower'."
        )

    reference_map = (
        list(dataset.get_ranges().values())
        if mode == "gower"
        else dataset.create_tolerance_map()
    )
    if len(target_batch.shape) != 2 or len(reconstructed_batch.shape) != 2:
        target_batch = np.reshape(target_batch, (-1, len(reference_map)))
        reconstructed_batch = np.reshape(reconstructed_batch, (-1, len(reference_map)))

    batch_size = target_batch.shape[0]

    # create the cost matrix for matching the reconstruction with the true data to calculate the score
    if mode in ("tableak", "cats"):
        # CATS counts each satisfied constraint as one further check
        cont_cols = [
            i for i, tol in enumerate(reference_map) if not isinstance(tol, str)
        ]
        cat_cols = [i for i, tol in enumerate(reference_map) if isinstance(tol, str)]
        n_cont, n_cat = len(cont_cols), len(cat_cols)

        cont_score = np.zeros((batch_size, batch_size), dtype=np.int16)
        if cont_cols:
            tgt_cont = target_batch[:, cont_cols].astype(np.float64)
            rec_cont = reconstructed_batch[:, cont_cols].astype(np.float64)
            tols = np.array([reference_map[i] for i in cont_cols], dtype=np.float64)
            for j in range(n_cont):
                # scores where |target - reconstruction| <= tolerance (match is the inclusive interval)
                diff = np.abs(tgt_cont[:, j][:, None] - rec_cont[:, j][None, :])
                cont_score += diff <= tols[j]

        cat_score = np.zeros((batch_size, batch_size), dtype=np.int16)
        if cat_cols:
            tgt_cat = target_batch[:, cat_cols].astype(str)
            rec_cat = reconstructed_batch[:, cat_cols].astype(str)
            for j in range(n_cat):
                cat_score += tgt_cat[:, j][:, None] == rec_cat[:, j][None, :]

        if mode == "tableak":
            # By assumption, the number of features is > 0
            denom_all = n_cont + n_cat
            cost_matrix_all = (cont_score + cat_score) / denom_all
            cost_matrix_cont = cont_score / max(n_cont, 1)
            cost_matrix_cat = cat_score / max(n_cat, 1)
        else:  # by assumption: mode == 'cats'
            violation_masks = dataset.constraint_violation_masks(
                reconstructed_batch, apply_equality_tolerance=True
            )
            n_constraints = len(violation_masks)
            satisfactions = (~np.array(list(violation_masks.values()), dtype=bool)).sum(
                axis=0
            )
            denom_all = n_cont + n_cat + n_constraints

            cost_matrix_all = (
                1
                / denom_all
                * (cont_score + cat_score)
                * (1 + 1 / (n_cont + n_cat) * satisfactions)
            )
            cost_matrix_cont = (
                1
                / (n_cont + n_constraints)
                * cont_score
                * (1 + 1 / max(n_cont, 1) * satisfactions)
            )
            cost_matrix_cat = (
                1
                / (n_cat + n_constraints)
                * cat_score
                * (1 + 1 / max(n_cat, 1) * satisfactions)
            )
    else:  # by assumption: mode == 'gower'
        # vectorized `gower_distance`, with the column types read off the first target row
        n_features = target_batch.shape[1]
        cat_cols = [i for i, v in enumerate(target_batch[0]) if isinstance(v, str)]
        cont_cols = [i for i in range(n_features) if i not in cat_cols]

        cont_dist = np.zeros((batch_size, batch_size))
        if cont_cols:
            tgt_cont = target_batch[:, cont_cols].astype(np.float64)
            rec_cont = reconstructed_batch[:, cont_cols].astype(np.float64)
            for j, col in enumerate(cont_cols):
                feature_range = reference_map[col]
                if feature_range >= 1:
                    diff = np.abs(tgt_cont[:, j][:, None] - rec_cont[:, j][None, :])
                    diff /= feature_range
                    cont_dist += diff
                else:
                    # gower_distance assigns a constant distance of 1 when the range is < 1
                    cont_dist += 1.0

        cat_dist = np.zeros((batch_size, batch_size))
        if cat_cols:
            tgt_cat = target_batch[:, cat_cols].astype(str)
            rec_cat = reconstructed_batch[:, cat_cols].astype(str)
            for j in range(len(cat_cols)):
                cat_dist += tgt_cat[:, j][:, None] != rec_cat[:, j][None, :]

        cost_matrix_all = (cont_dist + cat_dist) / n_features
        cost_matrix_cat = cat_dist / n_features
        cost_matrix_cont = cont_dist / n_features

    # perform the Hungarian algorithm to match the reconstruction
    maximize = mode != "gower"
    if match_based_on == "all":
        row_ind, col_ind = linear_sum_assignment(cost_matrix_all, maximize=maximize)
    elif match_based_on == "cat":
        row_ind, col_ind = linear_sum_assignment(cost_matrix_cat, maximize=maximize)
    else:
        row_ind, col_ind = linear_sum_assignment(cost_matrix_cont, maximize=maximize)

    # create the "real" cost vectors and reorder the reconstructed batch according to the matching
    reordered_reconstructed_batch = reconstructed_batch[col_ind]
    batch_cost_all, batch_cost_cat, batch_cost_cont = (
        cost_matrix_all[row_ind, col_ind],
        cost_matrix_cat[row_ind, col_ind],
        cost_matrix_cont[row_ind, col_ind],
    )

    if return_indices:
        return (
            reordered_reconstructed_batch,
            batch_cost_all,
            batch_cost_cat,
            batch_cost_cont,
            row_ind,
            col_ind,
        )
    else:
        return (
            reordered_reconstructed_batch,
            batch_cost_all,
            batch_cost_cat,
            batch_cost_cont,
        )
