from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets.utils import _to_numpy
from utils import to_numeric

from .constraint import ConstraintDefinition
from .constraint_dataset import ConstraintDataset


class FinData(ConstraintDataset):
    """
    A synthetic financial dataset of six integer features and a binary label. The latent `Score` of
    `fin_data.csv` is dropped.

    :param categorical_projection: (str) Unused, as FinData has no categorical features.
    """

    def __init__(
        self,
        name="FinData",
        single_bit_binary=False,
        device="cpu",
        random_state=42,
        categorical_projection="ste",
        rho_max=1e4,
        rho_init=0.2,
        test_split=0.2,
    ):
        super(FinData, self).__init__(
            name=name,
            device=device,
            random_state=random_state,
            categorical_projection=categorical_projection,
        )
        self.features = {
            "A": None,
            "H": None,
            "S": None,
            "I_supp": None,
            "I_total": None,
            "D": None,
            "y": [0, 1],
        }
        self.single_bit_binary = single_bit_binary
        self.label = "y"
        self.train_features = {
            key: self.features[key] for key in self.features.keys() if key != self.label
        }

        is_older_than_18 = ConstraintDefinition(
            name="is older than 18",
            penalty_fn=lambda X: 18 - X["A"],
            test_fn=lambda X: _to_numpy(X["A"] < 18),
            projection_fn=lambda X: {"A": X["A"].clamp(min=18)},
            kind="ineq",
            scale_feature="A",
        )
        history_non_negative = ConstraintDefinition(
            name="history_non_negative",
            penalty_fn=lambda X: -X["H"],
            test_fn=lambda X: _to_numpy(X["H"] < 0),
            projection_fn=lambda X: {"H": X["H"].clamp(min=0)},
            kind="ineq",
            scale_feature="H",
        )
        salary_non_negative = ConstraintDefinition(
            name="salary_non_negative",
            penalty_fn=lambda X: -X["S"],
            test_fn=lambda X: _to_numpy(X["S"] < 0),
            projection_fn=lambda X: {"S": X["S"].clamp(min=0)},
            kind="ineq",
            scale_feature="S",
        )
        i_supp_non_negative = ConstraintDefinition(
            name="i_supp_non_negative",
            penalty_fn=lambda X: -X["I_supp"],
            test_fn=lambda X: _to_numpy(X["I_supp"] < 0),
            projection_fn=lambda X: {"I_supp": X["I_supp"].clamp(min=0)},
            kind="ineq",
            scale_feature="I_supp",
        )
        i_total_non_negative = ConstraintDefinition(
            name="i_total_non_negative",
            penalty_fn=lambda X: -X["I_total"],
            test_fn=lambda X: _to_numpy(X["I_total"] < 0),
            projection_fn=lambda X: {"I_total": X["I_total"].clamp(min=0)},
            kind="ineq",
            scale_feature="I_total",
        )
        d_non_negative = ConstraintDefinition(
            name="d_non_negative",
            penalty_fn=lambda X: -X["D"],
            test_fn=lambda X: _to_numpy(X["D"] < 0),
            projection_fn=lambda X: {"D": X["D"].clamp(min=0)},
            kind="ineq",
            scale_feature="D",
        )
        possible_history = ConstraintDefinition(
            name="possible_history",
            penalty_fn=lambda X: X["H"] - (X["A"] - 18),
            test_fn=lambda X: _to_numpy(X["A"] - X["H"] < 18),
            projection_fn=lambda X: {"H": torch.minimum(X["H"], X["A"] - 18)},
            kind="ineq",
            scale_feature="A",
        )
        income_is_sum = ConstraintDefinition(
            name="income_is_sum",
            penalty_fn=lambda X: X["I_total"] - (X["I_supp"] + X["S"]),
            test_fn=lambda X: np.fabs(_to_numpy(X["I_total"] - (X["I_supp"] + X["S"])))
            > 0,
            projection_fn=lambda X: {"I_total": X["I_supp"] + X["S"]},
            kind="eq",
            scale_feature="I_total",
            derived_feature="I_total",
            deriving_fn=lambda X: X["I_supp"] + X["S"],
            operands=("I_supp", "S"),
        )

        self._register_constraints(
            [
                is_older_than_18,
                history_non_negative,
                salary_non_negative,
                i_supp_non_negative,
                i_total_non_negative,
                d_non_negative,
                possible_history,
                income_is_sum,
            ],
            rho_max=rho_max,
            rho_init=rho_init,
        )

        data_df = pd.read_csv(
            Path(__file__).parent / "FinData" / "fin_data.csv",
            delimiter=",",
            decimal=".",
        )
        data_num = to_numeric(
            data_df[list(self.features)].to_numpy(),
            self.features,
            label=self.label,
            single_bit_binary=self.single_bit_binary,
        )

        # Split features and labels
        X = data_num[:, :-1].astype(np.float32)
        y = data_num[:, -1].astype(np.float32)

        # Perform train/test split using random_state for reproducibility
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        np.random.seed(random_state)
        np.random.shuffle(indices)

        split_idx = int(n_samples * (1 - test_split))
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]

        Xtrain = X[train_indices]
        ytrain = y[train_indices]
        Xtest = X[test_indices]
        ytest = y[test_indices]

        self.num_features = Xtrain.shape[1]

        self.Xtrain, self.Xtest = (
            torch.tensor(Xtrain).to(self.device),
            torch.tensor(Xtest).to(self.device),
        )
        self.ytrain, self.ytest = (
            torch.tensor(ytrain, dtype=torch.long).to(self.device),
            torch.tensor(ytest, dtype=torch.long).to(self.device),
        )

        # Set to train mode as base
        self.train()

        self._calculate_mean_std()
        self._calculate_categorical_feature_distributions_and_continuous_bounds()
        # needs both the standardization statistics and the index maps built above
        self._apply_constraint_scales()
