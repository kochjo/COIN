"""
The LCLD constraints `g1`-`g10` of Simonetto et al. (2024), without the retired `g7`. The penalties
state the ratio identities multiplied through by their denominator; the tests keep the quotient.
"""

import numpy as np
import torch

from datasets.constraint import ConstraintDefinition
from datasets.utils import _to_numpy

# The source's equality with a dead zone of 0.01 dollars.
INSTALLMENT_TOLERANCE = 0.01

# The tests' tolerance for the float32 round trip of encoding and standardization.
RATIO_RTOL = 1e-4
RATIO_ATOL = 1e-8

# `SafeDivision`'s zero branch applies where the continuous `pub_rec` rounds to zero.
PUB_REC_BRANCH = 0.5

# Keep the amortization formula finite over the whole search space; none binds on the data.
RATE_FLOOR = 1e-6
TERM_FLOOR = 1.0
EXPONENT_CEILING = 20.0
GROWTH_FLOOR = 1e-6

TERM_VALUES = (36.0, 60.0)


def _reported_violation(gap, reference):
    """The rows whose gap exceeds the round-trip tolerance or is undefined."""
    gap, reference = _to_numpy(gap), _to_numpy(reference)
    tolerance = RATIO_ATOL + RATIO_RTOL * np.abs(reference)
    return ~np.isfinite(gap) | (np.abs(gap) > tolerance)


def _amortized_installment(loan_amnt, int_rate, term):
    """
    The monthly annuity payment `P r (1+r)^n / ((1+r)^n - 1)` with `r = int_rate / 1200`, kept finite and
    differentiable for any iterate: `(1+r)^n` as `exp(n log1p(r))`, with `r > -1`, `n >= 1` and the
    exponent capped.
    """
    rate = torch.clamp(int_rate / 1200.0, min=-1.0 + RATE_FLOOR)
    exponent = torch.clamp(
        torch.clamp(term, min=TERM_FLOOR) * torch.log1p(rate), max=EXPONENT_CEILING
    )
    growth = torch.exp(exponent)
    denominator = growth - 1.0
    denominator = torch.where(
        denominator >= 0,
        denominator.clamp(min=GROWTH_FLOOR),
        denominator.clamp(max=-GROWTH_FLOOR),
    )
    return loan_amnt * rate * growth / denominator


def _derive_installment(X):
    """The amortized installment, on an encoded or a decoded batch."""
    return _amortized_installment(
        torch.as_tensor(X["loan_amnt"]),
        torch.as_tensor(X["int_rate"]),
        torch.as_tensor(X["term"]),
    )


def _installment_gap(X):
    """The absolute deviation of `installment` from the amortization formula."""
    return (torch.as_tensor(X["installment"]) - _derive_installment(X)).abs()


def _identity_residual(X, ratio, numerator, denominator):
    """`ratio == numerator / denominator`, multiplied through by the denominator."""
    return X[ratio] * X[denominator] - X[numerator]


def _quotient(X, numerator, denominator):
    """`numerator / denominator` on a decoded batch; non-finite where the denominator is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(X[numerator], dtype=np.float64) / np.asarray(
            X[denominator], dtype=np.float64
        )


def _identity_projection(X, ratio, numerator, denominator):
    """Set `ratio` to `numerator / denominator` where the quotient is defined."""
    return {
        ratio: torch.where(X[denominator] != 0, X[numerator] / X[denominator], X[ratio])
    }


def _nearest_term(term):
    short, long = TERM_VALUES
    return torch.where(
        (term - short).abs() <= (term - long).abs(),
        torch.full_like(term, short),
        torch.full_like(term, long),
    )


def _identity_gap(X, ratio, numerator, denominator):
    """The identity's gap in quotient form, for the test; non-finite where undefined."""
    with np.errstate(invalid="ignore"):
        return np.asarray(X[ratio], dtype=np.float64) - _quotient(
            X, numerator, denominator
        )


def _bankruptcy_ratio_target(pub_rec, pub_rec_bankruptcies):
    """
    `SafeDivision(pub_rec_bankruptcies, pub_rec, -1)`. Not multiplied through, since the product form
    holds trivially on the `pub_rec == 0` branch.
    """
    return torch.where(
        pub_rec >= PUB_REC_BRANCH,
        pub_rec_bankruptcies / pub_rec.clamp(min=PUB_REC_BRANCH),
        torch.full_like(pub_rec, -1.0),
    )


def _derive_bankruptcy_ratio(X):
    return _bankruptcy_ratio_target(
        torch.as_tensor(X["pub_rec"]), torch.as_tensor(X["pub_rec_bankruptcies"])
    )


def _bankruptcy_ratio_gap(X):
    return torch.as_tensor(
        X["ratio_pub_rec_bankruptcies_pub_rec"]
    ) - _derive_bankruptcy_ratio(X)


# -------------------
# NUMERIC CONSTRAINTS
# -------------------

installment_matches_amortization = ConstraintDefinition(  # g1
    name="installment matches the amortization formula",
    penalty_fn=lambda X: _installment_gap(X) - INSTALLMENT_TOLERANCE,
    test_fn=lambda X: _to_numpy(_installment_gap(X)) > INSTALLMENT_TOLERANCE,
    projection_fn=lambda X: {"installment": _derive_installment(X)},
    kind="ineq",
    scale_feature="installment",
    derived_feature="installment",
    deriving_fn=_derive_installment,
    operands=("loan_amnt", "int_rate", "term"),
)

open_acc_leq_total_acc = ConstraintDefinition(  # g2
    name="open accounts do not exceed total accounts",
    penalty_fn=lambda X: X["open_acc"] - X["total_acc"],
    test_fn=lambda X: _to_numpy(X["open_acc"] > X["total_acc"]),
    projection_fn=lambda X: {"open_acc": torch.minimum(X["open_acc"], X["total_acc"])},
    kind="ineq",
    scale_feature="open_acc",
)

bankruptcies_leq_pub_rec = ConstraintDefinition(  # g3
    name="bankruptcies do not exceed public records",
    penalty_fn=lambda X: X["pub_rec_bankruptcies"] - X["pub_rec"],
    test_fn=lambda X: _to_numpy(X["pub_rec_bankruptcies"] > X["pub_rec"]),
    projection_fn=lambda X: {
        "pub_rec_bankruptcies": torch.minimum(X["pub_rec_bankruptcies"], X["pub_rec"])
    },
    kind="ineq",
    scale_feature="pub_rec_bankruptcies",
)

# A residual quadratic in `term`, hence `scale_power=2`.
term_is_36_or_60 = ConstraintDefinition(  # g4
    name="term is 36 or 60 months",
    penalty_fn=lambda X: (X["term"] - TERM_VALUES[0]) * (X["term"] - TERM_VALUES[1]),
    test_fn=lambda X: ~np.isin(_to_numpy(X["term"]), np.array(TERM_VALUES)),
    projection_fn=lambda X: {"term": _nearest_term(X["term"])},
    kind="eq",
    scale_feature="term",
    scale_power=2,
)

loan_amnt_annual_inc_ratio = ConstraintDefinition(  # g5
    name="loan amount over annual income ratio is consistent",
    penalty_fn=lambda X: _identity_residual(
        X, "ratio_loan_amnt_annual_inc", "loan_amnt", "annual_inc"
    ),
    test_fn=lambda X: _reported_violation(
        _identity_gap(X, "ratio_loan_amnt_annual_inc", "loan_amnt", "annual_inc"),
        X["ratio_loan_amnt_annual_inc"],
    ),
    projection_fn=lambda X: _identity_projection(
        X, "ratio_loan_amnt_annual_inc", "loan_amnt", "annual_inc"
    ),
    kind="eq",
    scale_feature="loan_amnt",
    derived_feature="ratio_loan_amnt_annual_inc",
    deriving_fn=lambda X: _quotient(X, "loan_amnt", "annual_inc"),
    operands=("loan_amnt", "annual_inc"),
)

open_acc_total_acc_ratio = ConstraintDefinition(  # g6
    name="open over total accounts ratio is consistent",
    penalty_fn=lambda X: _identity_residual(
        X, "ratio_open_acc_total_acc", "open_acc", "total_acc"
    ),
    test_fn=lambda X: _reported_violation(
        _identity_gap(X, "ratio_open_acc_total_acc", "open_acc", "total_acc"),
        X["ratio_open_acc_total_acc"],
    ),
    projection_fn=lambda X: _identity_projection(
        X, "ratio_open_acc_total_acc", "open_acc", "total_acc"
    ),
    kind="eq",
    scale_feature="open_acc",
    derived_feature="ratio_open_acc_total_acc",
    deriving_fn=lambda X: _quotient(X, "open_acc", "total_acc"),
    operands=("open_acc", "total_acc"),
)

pub_rec_credit_history_ratio = ConstraintDefinition(  # g8
    name="public records over credit history ratio is consistent",
    penalty_fn=lambda X: _identity_residual(
        X,
        "ratio_pub_rec_month_since_earliest_cr_line",
        "pub_rec",
        "month_since_earliest_cr_line",
    ),
    test_fn=lambda X: _reported_violation(
        _identity_gap(
            X,
            "ratio_pub_rec_month_since_earliest_cr_line",
            "pub_rec",
            "month_since_earliest_cr_line",
        ),
        X["ratio_pub_rec_month_since_earliest_cr_line"],
    ),
    projection_fn=lambda X: _identity_projection(
        X,
        "ratio_pub_rec_month_since_earliest_cr_line",
        "pub_rec",
        "month_since_earliest_cr_line",
    ),
    kind="eq",
    scale_feature="pub_rec",
    derived_feature="ratio_pub_rec_month_since_earliest_cr_line",
    deriving_fn=lambda X: _quotient(X, "pub_rec", "month_since_earliest_cr_line"),
    operands=("pub_rec", "month_since_earliest_cr_line"),
)

bankruptcies_credit_history_ratio = ConstraintDefinition(  # g9
    name="bankruptcies over credit history ratio is consistent",
    penalty_fn=lambda X: _identity_residual(
        X,
        "ratio_pub_rec_bankruptcies_month_since_earliest_cr_line",
        "pub_rec_bankruptcies",
        "month_since_earliest_cr_line",
    ),
    test_fn=lambda X: _reported_violation(
        _identity_gap(
            X,
            "ratio_pub_rec_bankruptcies_month_since_earliest_cr_line",
            "pub_rec_bankruptcies",
            "month_since_earliest_cr_line",
        ),
        X["ratio_pub_rec_bankruptcies_month_since_earliest_cr_line"],
    ),
    projection_fn=lambda X: _identity_projection(
        X,
        "ratio_pub_rec_bankruptcies_month_since_earliest_cr_line",
        "pub_rec_bankruptcies",
        "month_since_earliest_cr_line",
    ),
    kind="eq",
    scale_feature="pub_rec_bankruptcies",
    derived_feature="ratio_pub_rec_bankruptcies_month_since_earliest_cr_line",
    deriving_fn=lambda X: _quotient(
        X, "pub_rec_bankruptcies", "month_since_earliest_cr_line"
    ),
    operands=("pub_rec_bankruptcies", "month_since_earliest_cr_line"),
)

bankruptcies_pub_rec_ratio = ConstraintDefinition(  # g10
    name="bankruptcies over public records ratio is consistent",
    penalty_fn=_bankruptcy_ratio_gap,
    test_fn=lambda X: _reported_violation(
        _bankruptcy_ratio_gap(X), X["ratio_pub_rec_bankruptcies_pub_rec"]
    ),
    projection_fn=lambda X: {
        "ratio_pub_rec_bankruptcies_pub_rec": _derive_bankruptcy_ratio(X)
    },
    kind="eq",
    scale_feature="ratio_pub_rec_bankruptcies_pub_rec",
    derived_feature="ratio_pub_rec_bankruptcies_pub_rec",
    deriving_fn=_derive_bankruptcy_ratio,
    operands=("pub_rec", "pub_rec_bankruptcies"),
)
