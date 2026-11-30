import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets.ADULT.dataset_constraints import (
    capital_gain_non_neg,
    capital_gain_ub,
    capital_loss_non_neg,
    capital_loss_ub,
    edu_eq_edu_num,
    education_num_lb,
    education_num_ub,
    hours_per_week_lb,
    hours_per_week_ub,
    husband_not_unmarried,
    married_not_unmarried,
    older_than_17,
    wife_not_unmarried,
    younger_than_90,
)

from .constraint_dataset import ConstraintDataset

sys.path.append("..")
import pickle

from utils import to_numeric


class ADULT(ConstraintDataset):
    def __init__(
        self,
        name="ADULT",
        single_bit_binary=False,
        device="cpu",
        random_state=42,
        categorical_projection="ste",
        rho_max=1e4,
        rho_init=0.2,
    ):
        super(ADULT, self).__init__(
            name=name,
            device=device,
            random_state=random_state,
            categorical_projection=categorical_projection,
        )

        self.features = {
            "age": None,
            "workclass": [
                "Private",
                "Self-emp-not-inc",
                "Self-emp-inc",
                "Federal-gov",
                "Local-gov",
                "State-gov",
                "Without-pay",
                "Never-worked",
            ],
            "fnlwgt": None,
            "education": [
                "Preschool",
                "1st-4th",
                "5th-6th",
                "7th-8th",
                "9th",
                "10th",
                "11th",
                "12th",
                "HS-grad",
                "Some-college",
                "Assoc-voc",
                "Assoc-acdm",
                "Bachelors",
                "Masters",
                "Prof-school",
                "Doctorate",
            ],
            "education-num": None,
            "marital-status": [
                "Married-civ-spouse",
                "Divorced",
                "Never-married",
                "Separated",
                "Widowed",
                "Married-spouse-absent",
                "Married-AF-spouse",
            ],
            "occupation": [
                "Tech-support",
                "Craft-repair",
                "Other-service",
                "Sales",
                "Exec-managerial",
                "Prof-specialty",
                "Handlers-cleaners",
                "Machine-op-inspct",
                "Adm-clerical",
                "Farming-fishing",
                "Transport-moving",
                "Priv-house-serv",
                "Protective-serv",
                "Armed-Forces",
            ],
            "relationship": [
                "Wife",
                "Own-child",
                "Husband",
                "Not-in-family",
                "Other-relative",
                "Unmarried",
            ],
            "race": [
                "White",
                "Asian-Pac-Islander",
                "Amer-Indian-Eskimo",
                "Other",
                "Black",
            ],
            "sex": ["Female", "Male"],
            "capital-gain": None,
            "capital-loss": None,
            "hours-per-week": None,
            "native-country": [
                "United-States",
                "Cambodia",
                "England",
                "Puerto-Rico",
                "Canada",
                "Germany",
                "Outlying-US(Guam-USVI-etc)",
                "India",
                "Japan",
                "Greece",
                "South",
                "China",
                "Cuba",
                "Iran",
                "Honduras",
                "Philippines",
                "Italy",
                "Poland",
                "Jamaica",
                "Vietnam",
                "Mexico",
                "Portugal",
                "Ireland",
                "France",
                "Dominican-Republic",
                "Laos",
                "Ecuador",
                "Taiwan",
                "Haiti",
                "Columbia",
                "Hungary",
                "Guatemala",
                "Nicaragua",
                "Scotland",
                "Thailand",
                "Yugoslavia",
                "El-Salvador",
                "Trinadad&Tobago",
                "Peru",
                "Hong",
                "Holand-Netherlands",
            ],
            "salary": [">50K", "<=50K"],
        }

        self.single_bit_binary = single_bit_binary
        self.label = "salary"

        self.train_features = {
            key: self.features[key] for key in self.features.keys() if key != self.label
        }

        self._register_constraints(
            [
                # numerical
                older_than_17,
                younger_than_90,
                capital_gain_non_neg,
                capital_gain_ub,
                capital_loss_non_neg,
                capital_loss_ub,
                hours_per_week_lb,
                hours_per_week_ub,
                education_num_lb,
                education_num_ub,
                # hybrid
                edu_eq_edu_num,
                # categorical
                married_not_unmarried,
                wife_not_unmarried,
                husband_not_unmarried,
            ],
            rho_max=rho_max,
            rho_init=rho_init,
        )

        data_dir = Path(__file__).resolve().parent / "ADULT"
        train_data_df = pd.read_csv(
            data_dir / "adult.data",
            delimiter=", ",
            names=list(self.features.keys()),
            engine="python",
        )
        test_data_df = pd.read_csv(
            data_dir / "adult.test",
            delimiter=", ",
            names=list(self.features.keys()),
            skiprows=1,
            engine="python",
        )

        train_data = train_data_df.to_numpy()
        test_data = test_data_df.to_numpy()

        # drop missing values
        # note that the category never worked always comes with a missing value for the occupation field, hence this
        # step effectively removes the never worked category from the dataset
        train_rows_to_keep = ["?" not in row for row in train_data]
        test_rows_to_keep = ["?" not in row for row in test_data]
        train_data = train_data[train_rows_to_keep]
        test_data = test_data[test_rows_to_keep]

        # remove the annoying dot from the test labels
        for row in test_data:
            row[-1] = row[-1][:-1]

        # convert to numeric features
        train_data_num = to_numeric(
            train_data,
            self.features,
            label=self.label,
            single_bit_binary=self.single_bit_binary,
        )
        test_data_num = to_numeric(
            test_data,
            self.features,
            label=self.label,
            single_bit_binary=self.single_bit_binary,
        )

        # split features and labels
        Xtrain, Xtest = (
            train_data_num[:, :-1].astype(np.float32),
            test_data_num[:, :-1].astype(np.float32),
        )
        ytrain, ytest = (
            train_data_num[:, -1].astype(np.float32),
            test_data_num[:, -1].astype(np.float32),
        )
        self.num_features = Xtrain.shape[1]

        # transfer to torch
        self.Xtrain, self.Xtest = (
            torch.tensor(Xtrain).to(self.device),
            torch.tensor(Xtest).to(self.device),
        )
        self.ytrain, self.ytest = (
            torch.tensor(ytrain, dtype=torch.long).to(self.device),
            torch.tensor(ytest, dtype=torch.long).to(self.device),
        )

        # set to train mode as base
        self.train()

        # calculate the standardization statistics
        self._calculate_mean_std()

        # calculate the histograms and feature bounds
        self._calculate_categorical_feature_distributions_and_continuous_bounds()

        # needs both the standardization statistics and the index maps built above
        self._apply_constraint_scales()

    def load_gmm(self, base_path):
        # TODO: this functionality has to be extended to all classes implementing Base_dataset
        with open(base_path + "/ADULT/fitted_gmms/all_cont_gmm.sav", "rb") as f:
            gmm = pickle.load(f)
        self.gmm_parameters = {
            "all": (
                torch.as_tensor(gmm.weights_, device=self.device),
                torch.as_tensor(gmm.means_, device=self.device),
                torch.as_tensor(gmm.covariances_, device=self.device),
            )
        }
        for feature_name, (feature_type, _) in self.train_feature_index_map.items():
            if feature_type == "cont":
                with open(
                    base_path + f"/ADULT/fitted_gmms/{feature_name}_gmm.sav", "rb"
                ) as f:
                    gmm = pickle.load(f)
                self.gmm_parameters[feature_name] = (
                    torch.as_tensor(gmm.weights_, device=self.device),
                    torch.as_tensor(gmm.means_, device=self.device),
                    torch.as_tensor(gmm.covariances_, device=self.device),
                )
        self.gmm_parameters_loaded = True
