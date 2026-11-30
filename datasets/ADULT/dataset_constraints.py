"""
The ADULT constraints. The one-hot vectors follow the category order of `ADULT.features`, which
`verify_constraints.py` checks.
"""

import numpy as np
import torch

from datasets.constraint import ConstraintDefinition
from datasets.utils import _to_numpy

# -------------------
# NUMERIC CONSTRAINTS
# -------------------

older_than_17 = ConstraintDefinition(
    name="is older than 17",
    penalty_fn=lambda X: 17 - X["age"],
    test_fn=lambda X: _to_numpy(X["age"] < 17),
    projection_fn=lambda X: {"age": X["age"].clamp(min=17)},
    kind="ineq",
    scale_feature="age",
)
younger_than_90 = ConstraintDefinition(
    name="is younger than 90",
    penalty_fn=lambda X: X["age"] - 90,
    test_fn=lambda X: _to_numpy(X["age"] > 90),
    projection_fn=lambda X: {"age": X["age"].clamp(max=90)},
    kind="ineq",
    scale_feature="age",
)
capital_gain_non_neg = ConstraintDefinition(
    name="capital gain is non-negative",
    penalty_fn=lambda X: -X["capital-gain"],
    test_fn=lambda X: _to_numpy(X["capital-gain"] < 0),
    projection_fn=lambda X: {"capital-gain": X["capital-gain"].clamp(min=0)},
    kind="ineq",
    scale_feature="capital-gain",
)
capital_gain_ub = ConstraintDefinition(
    name="capital gain is not too large",
    penalty_fn=lambda X: X["capital-gain"] - 100000,
    test_fn=lambda X: _to_numpy(X["capital-gain"] > 100000),
    projection_fn=lambda X: {"capital-gain": X["capital-gain"].clamp(max=100000)},
    kind="ineq",
    scale_feature="capital-gain",
)
capital_loss_non_neg = ConstraintDefinition(
    name="capital loss is non-negative",
    penalty_fn=lambda X: -X["capital-loss"],
    test_fn=lambda X: _to_numpy(X["capital-loss"] < 0),
    projection_fn=lambda X: {"capital-loss": X["capital-loss"].clamp(min=0)},
    kind="ineq",
    scale_feature="capital-loss",
)
capital_loss_ub = ConstraintDefinition(
    name="capital loss is not too large",
    penalty_fn=lambda X: X["capital-loss"] - 4500,
    test_fn=lambda X: _to_numpy(X["capital-loss"] > 4500),
    projection_fn=lambda X: {"capital-loss": X["capital-loss"].clamp(max=4500)},
    kind="ineq",
    scale_feature="capital-loss",
)
hours_per_week_lb = ConstraintDefinition(
    name="hours per week lower bound",
    penalty_fn=lambda X: 0 - X["hours-per-week"],
    test_fn=lambda X: _to_numpy(X["hours-per-week"] < 0),
    projection_fn=lambda X: {"hours-per-week": X["hours-per-week"].clamp(min=0)},
    kind="ineq",
    scale_feature="hours-per-week",
)
hours_per_week_ub = ConstraintDefinition(
    name="hours per week upper bound",
    penalty_fn=lambda X: X["hours-per-week"] - 168,
    test_fn=lambda X: _to_numpy(X["hours-per-week"] > 168),
    projection_fn=lambda X: {"hours-per-week": X["hours-per-week"].clamp(max=168)},
    kind="ineq",
    scale_feature="hours-per-week",
)
education_num_lb = ConstraintDefinition(
    name="education num lower bound",
    penalty_fn=lambda X: 1 - X["education-num"],
    test_fn=lambda X: _to_numpy(X["education-num"] < 1),
    projection_fn=lambda X: {"education-num": X["education-num"].clamp(min=1)},
    kind="ineq",
    scale_feature="education-num",
)
education_num_ub = ConstraintDefinition(
    name="education num upper bound",
    penalty_fn=lambda X: X["education-num"] - 16,
    test_fn=lambda X: _to_numpy(X["education-num"] > 16),
    projection_fn=lambda X: {"education-num": X["education-num"].clamp(max=16)},
    kind="ineq",
    scale_feature="education-num",
)

# ------------------
# HYBRID CONSTRAINTS
# ------------------

# `ADULT.features['education']` is ordered by level, the k-th category having level k + 1.
EDUCATION_LEVELS = torch.arange(1, 17, dtype=torch.float32)
EDUCATION_LEVEL = {
    category: level
    for level, category in enumerate(
        (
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
        ),
        1,
    )
}

edu_eq_edu_num = ConstraintDefinition(
    name="education and education-num are consistent",
    penalty_fn=lambda X: X["education-num"] - X["education"] @ EDUCATION_LEVELS,
    test_fn=lambda X: _to_numpy(
        (X["education"] == "Preschool") & (X["education-num"] != 1)
        | (X["education"] == "1st-4th") & (X["education-num"] != 2)
        | (X["education"] == "5th-6th") & (X["education-num"] != 3)
        | (X["education"] == "7th-8th") & (X["education-num"] != 4)
        | (X["education"] == "9th") & (X["education-num"] != 5)
        | (X["education"] == "10th") & (X["education-num"] != 6)
        | (X["education"] == "11th") & (X["education-num"] != 7)
        | (X["education"] == "12th") & (X["education-num"] != 8)
        | (X["education"] == "HS-grad") & (X["education-num"] != 9)
        | (X["education"] == "Some-college") & (X["education-num"] != 10)
        | (X["education"] == "Assoc-voc") & (X["education-num"] != 11)
        | (X["education"] == "Assoc-acdm") & (X["education-num"] != 12)
        | (X["education"] == "Bachelors") & (X["education-num"] != 13)
        | (X["education"] == "Masters") & (X["education-num"] != 14)
        | (X["education"] == "Prof-school") & (X["education-num"] != 15)
        | (X["education"] == "Doctorate") & (X["education-num"] != 16)
    ),
    projection_fn=lambda X: {"education-num": X["education"] @ EDUCATION_LEVELS},
    kind="eq",
    scale_feature="education-num",
    derived_feature="education-num",
    deriving_fn=lambda X: np.array(
        [EDUCATION_LEVEL[category] for category in X["education"]], dtype=np.float64
    ),
)


# -----------------------
# CATEGORICAL CONSTRAINTS
# -----------------------

UNMARRIED_VECTOR = torch.tensor([0, 0, 0, 0, 0, 1], dtype=torch.float32)
HUSBAND_VECTOR = torch.tensor([0, 0, 1, 0, 0, 0], dtype=torch.float32)
WIFE_VECTOR = torch.tensor([1, 0, 0, 0, 0, 0], dtype=torch.float32)

MARRIED_AF_SPOUSE_VECTOR = torch.tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.float32)
MARRIED_SPOUSE_ABSENT_VECTOR = torch.tensor([0, 0, 0, 0, 0, 1, 0], dtype=torch.float32)
WIDOWED_VECTOR = torch.tensor([0, 0, 0, 0, 1, 0, 0], dtype=torch.float32)
SEPARATED_VECTOR = torch.tensor([0, 0, 0, 1, 0, 0, 0], dtype=torch.float32)
NEVER_MARRIED_VECTOR = torch.tensor([0, 0, 1, 0, 0, 0, 0], dtype=torch.float32)
DIVORCED_VECTOR = torch.tensor([0, 1, 0, 0, 0, 0, 0], dtype=torch.float32)
MARRIED_CIV_SPOUSE_VECTOR = torch.tensor([1, 0, 0, 0, 0, 0, 0], dtype=torch.float32)

ARMED_FORCES_VECTOR = torch.eye(14, dtype=torch.float32)[13]
FEDERAL_GOV_VECTOR = torch.eye(8, dtype=torch.float32)[3]

SPOUSE_PRESENT = (MARRIED_CIV_SPOUSE_VECTOR, MARRIED_AF_SPOUSE_VECTOR)
SPOUSE_PRESENT_NAMES = ("Married-civ-spouse", "Married-AF-spouse")

NOT_MARRIED = (
    WIDOWED_VECTOR,
    SEPARATED_VECTOR,
    DIVORCED_VECTOR,
    NEVER_MARRIED_VECTOR,
    MARRIED_SPOUSE_ABSENT_VECTOR,
)
NOT_MARRIED_NAMES = (
    "Widowed",
    "Separated",
    "Divorced",
    "Never-married",
    "Married-spouse-absent",
)


def _is_category(one_hot_block, category_vector):
    """The per-row indicator that a (relaxed) one-hot row is `category_vector`."""
    return one_hot_block @ category_vector


def _is_any_category(one_hot_block, category_vectors):
    return sum(_is_category(one_hot_block, vector) for vector in category_vectors)


def _admissible_where(violating, admissible_categories):
    """The admissible categories of a violating row; any category for the other rows."""
    admissible = sum(admissible_categories)
    return torch.where(
        violating.unsqueeze(-1) > 0, admissible, torch.ones_like(admissible)
    )


def _unmarried_with_spouse(X):
    return _is_category(X["relationship"], UNMARRIED_VECTOR) * _is_any_category(
        X["marital-status"], SPOUSE_PRESENT
    )


def _wife_without_spouse(X):
    return _is_category(X["relationship"], WIFE_VECTOR) * _is_any_category(
        X["marital-status"], NOT_MARRIED
    )


def _husband_without_spouse(X):
    return _is_category(X["relationship"], HUSBAND_VECTOR) * _is_any_category(
        X["marital-status"], NOT_MARRIED
    )


married_not_unmarried = ConstraintDefinition(
    name="married <-!-> unmarried",
    penalty_fn=_unmarried_with_spouse,
    test_fn=lambda X: (X["relationship"] == "Unmarried")
    & np.isin(X["marital-status"], SPOUSE_PRESENT_NAMES),
    projection_fn=lambda X: {
        "marital-status": _admissible_where(_unmarried_with_spouse(X), NOT_MARRIED)
    },
    kind="ineq",
)

wife_not_unmarried = ConstraintDefinition(
    name="wife <-!-> unmarried",
    penalty_fn=_wife_without_spouse,
    test_fn=lambda X: (X["relationship"] == "Wife")
    & np.isin(X["marital-status"], NOT_MARRIED_NAMES),
    projection_fn=lambda X: {
        "marital-status": _admissible_where(_wife_without_spouse(X), SPOUSE_PRESENT)
    },
    kind="ineq",
)

husband_not_unmarried = ConstraintDefinition(
    name="husband <-!-> unmarried",
    penalty_fn=_husband_without_spouse,
    test_fn=lambda X: (X["relationship"] == "Husband")
    & np.isin(X["marital-status"], NOT_MARRIED_NAMES),
    projection_fn=lambda X: {
        "marital-status": _admissible_where(_husband_without_spouse(X), SPOUSE_PRESENT)
    },
    kind="ineq",
)
