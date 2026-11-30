import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets.LCLD.dataset_constraints import (
    bankruptcies_credit_history_ratio,
    bankruptcies_leq_pub_rec,
    bankruptcies_pub_rec_ratio,
    installment_matches_amortization,
    loan_amnt_annual_inc_ratio,
    open_acc_leq_total_acc,
    open_acc_total_acc_ratio,
    pub_rec_credit_history_ratio,
    term_is_36_or_60,
)

from .constraint_dataset import ConstraintDataset

sys.path.append("..")
from utils import to_categorical, to_numeric

# The continuous features `lcld_v2_metadata.csv` types as `int`; only these are rounded in decoding.
INTEGER_FEATURES = (
    "term",
    "sub_grade",
    "emp_length",
    "open_acc",
    "pub_rec",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "month_of_year",
    "month_since_earliest_cr_line",
)

CONT_HISTOGRAM_BINS = 100

# Rows per `pd.read_csv` chunk when subsampling; see `LCLD._read_rows`.
CSV_CHUNK_ROWS = 200_000


class LCLD(ConstraintDataset):
    """
    The Lending Club loan dataset (v2) of Simonetto et al. (2024). The categories are the integer codes
    of the file, and `issue_d` is dropped.

    :param test_split: (float) The fraction of rows held out for testing, drawn with `random_state`.
    :param max_samples: (int or None) The number of rows loaded, subsampled with `random_state`; None
        loads all 1.22M.
    """

    def __init__(
        self,
        name="LCLD",
        single_bit_binary=False,
        device="cpu",
        random_state=42,
        categorical_projection="ste",
        rho_max=1e4,
        rho_init=0.2,
        test_split=0.2,
        max_samples=None,
    ):
        super(LCLD, self).__init__(
            name=name,
            device=device,
            random_state=random_state,
            categorical_projection=categorical_projection,
        )

        self.features = {
            "loan_amnt": None,
            "term": None,
            "int_rate": None,
            "installment": None,
            "sub_grade": None,
            "emp_length": None,
            "home_ownership": ["0", "1", "2", "3", "4", "5"],
            "annual_inc": None,
            "verification_status": ["0", "1", "2"],
            "purpose": [
                "0",
                "1",
                "2",
                "3",
                "4",
                "5",
                "6",
                "7",
                "8",
                "9",
                "10",
                "11",
                "12",
                "13",
            ],
            "dti": None,
            "open_acc": None,
            "pub_rec": None,
            "revol_bal": None,
            "revol_util": None,
            "total_acc": None,
            "initial_list_status": ["0", "1"],
            "application_type": ["0", "1"],
            "mort_acc": None,
            "pub_rec_bankruptcies": None,
            "fico_score": None,
            "month_of_year": None,
            "ratio_loan_amnt_annual_inc": None,
            "ratio_open_acc_total_acc": None,
            "month_since_earliest_cr_line": None,
            "ratio_pub_rec_month_since_earliest_cr_line": None,
            "ratio_pub_rec_bankruptcies_month_since_earliest_cr_line": None,
            "ratio_pub_rec_bankruptcies_pub_rec": None,
            "charged_off": ["0", "1"],
        }

        self.single_bit_binary = single_bit_binary
        self.label = "charged_off"

        self.train_features = {
            key: self.features[key] for key in self.features.keys() if key != self.label
        }

        self._register_constraints(
            [
                installment_matches_amortization,
                open_acc_leq_total_acc,
                bankruptcies_leq_pub_rec,
                term_is_36_or_60,
                loan_amnt_annual_inc_ratio,
                open_acc_total_acc_ratio,
                pub_rec_credit_history_ratio,
                bankruptcies_credit_history_ratio,
                bankruptcies_pub_rec_ratio,
            ],
            rho_max=rho_max,
            rho_init=rho_init,
        )

        data_dir = Path(__file__).resolve().parent / "LCLD"
        rng = np.random.default_rng(random_state)
        data_df = self._read_rows(data_dir / "lcld_v2.csv.gz", max_samples, rng)

        # drops `issue_d` and fixes the column order
        data_df = data_df[list(self.features.keys())]
        for key, categories in self.features.items():
            if categories is not None:
                data_df[key] = data_df[key].astype(int).astype(str)

        data_num = to_numeric(
            data_df.to_numpy(),
            self.features,
            label=self.label,
            single_bit_binary=self.single_bit_binary,
        )

        X = data_num[:, :-1].astype(np.float32)
        y = data_num[:, -1].astype(np.float32)
        self.num_features = X.shape[1]

        indices = rng.permutation(X.shape[0])
        split_index = int(X.shape[0] * (1 - test_split))
        train_indices, test_indices = indices[:split_index], indices[split_index:]

        self.Xtrain, self.Xtest = (
            torch.tensor(X[train_indices]).to(self.device),
            torch.tensor(X[test_indices]).to(self.device),
        )
        self.ytrain, self.ytest = (
            torch.tensor(y[train_indices], dtype=torch.long).to(self.device),
            torch.tensor(y[test_indices], dtype=torch.long).to(self.device),
        )

        # set to train mode as base
        self.train()

        # calculate the standardization statistics
        self._calculate_mean_std()

        # calculate the histograms and feature bounds
        self._calculate_categorical_feature_distributions_and_continuous_bounds()

        # needs both the standardization statistics and the index maps built above
        self._apply_constraint_scales()

    @staticmethod
    def _read_rows(csv_path, max_samples, rng):
        """The whole file or a uniform subsample of it, read chunk by chunk to bound the memory."""
        if max_samples is None:
            return pd.read_csv(csv_path)

        with gzip.open(csv_path, "rt") as handle:
            n_rows = sum(1 for _ in handle) - 1  # minus the header
        if max_samples >= n_rows:
            return pd.read_csv(csv_path)

        keep = np.sort(rng.choice(n_rows, size=max_samples, replace=False))
        chunks, offset, pointer = [], 0, 0
        for chunk in pd.read_csv(csv_path, chunksize=CSV_CHUNK_ROWS):
            end = pointer + np.searchsorted(keep[pointer:], offset + len(chunk))
            chunks.append(chunk.iloc[keep[pointer:end] - offset])
            offset += len(chunk)
            pointer = end
        return pd.concat(chunks, ignore_index=True)

    def decode_batch(self, batch, standardized=True):
        """`BaseDataset.decode_batch`, rounding only the integer-typed features."""
        if standardized:
            batch = self.de_standardize(batch)
        batch = batch.clone().detach().cpu()
        batch[:, self._integer_indices] = torch.floor(
            batch[:, self._integer_indices] + 0.5
        )
        return to_categorical(
            batch.numpy(),
            self.train_features,
            single_bit_binary=self.single_bit_binary,
            nearest_int=False,
        )

    def _calculate_categorical_feature_distributions_and_continuous_bounds(self):
        """Feature histograms and bounds, with 100 bins per continuous feature, as not all are integers."""
        if not self.index_maps_created:
            self._create_index_maps()

        X = torch.cat([self.get_Xtrain(), self.get_Xtest()], dim=0)
        if self.standardized:
            X = self.de_standardize(X)

        X = X.detach().clone().cpu().numpy()
        n_samples = X.shape[0]
        self.categorical_histograms = {}
        self.cont_histograms = {}
        self.continuous_bounds = {}
        self.standardized_continuous_bounds = {}

        for key, (feature_type, index_map) in self.train_feature_index_map.items():
            if feature_type == "cont":
                column = X[:, index_map[0]]
                lb, ub = float(column.min()), float(column.max())
                mean, std = self.mean[index_map].item(), self.std[index_map].item()
                self.continuous_bounds[key] = (lb, ub)
                self.standardized_continuous_bounds[key] = (
                    (lb - mean) / std,
                    (ub - mean) / std,
                )
                hist, _ = np.histogram(column, bins=CONT_HISTOGRAM_BINS, range=(lb, ub))
                self.cont_histograms[key] = hist / n_samples
            elif feature_type == "cat":
                hist = np.sum(X[:, index_map], axis=0) / n_samples
                if len(hist) == 1:
                    hist = np.array([1 - hist[0], hist[0]])
                self.categorical_histograms[key] = hist
            else:
                raise ValueError("Invalid feature index map")
        self.histograms_and_continuous_bounds_calculated = True

    @property
    def _integer_indices(self):
        return [self.train_feature_index_map[name][1][0] for name in INTEGER_FEATURES]

    def rounded_features(self):
        """Only the integer-typed features."""
        return set(INTEGER_FEATURES)
