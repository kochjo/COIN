#!/usr/bin/env python3
"""
Check that the ADULT driver's baseline arm, which inverts a one-step FedAvg update, matches TabLeak's
`invert_grad` on the same network, batch and seed: TabLeak's experiment 47 (no pooling), or with
`--pooled` its experiment 46 (TabLeak as in its paper).

Run from the repository root:

    python coninv_experiments/verify_adult_setup.py [--pooled]

Exits non-zero if the two disagree by more than the seed-to-seed spread.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch import nn

from attacks.gradient_inversion_attack import invert_grad
from coninv_experiments.custom_types import AdultExperimentConfig
from coninv_experiments.experiment import (
    attack_with_restarts,
    create_model,
    evaluate_attack,
    run_attack,
    sample_batch,
    synthesize_client_update,
)
from coninv_experiments.run_adult_inversion_attacks import build_dataset

# TabLeak experiment 47, "TabLeak w/o pooling" (run_inversion_attacks.py).
TABLEAK_EXPERIMENT_47 = {
    "reconstruction_loss": "cosine_sim",
    "initialization_mode": "uniform",
    "learning_rates": 0.06,
    "max_iterations": 1500,
    "optimization_mode": "naive",
    "refill": "fuzzy",
    "post_selection": 1,
    "sign_trick": True,
    "weight_trick": False,
    "softmax_trick": True,
    "gumbel_softmax_trick": False,
    "temperature_mode": "constant",
    "pooling": None,
    "perfect_pooling": False,
    "sigmoid_trick": True,
}
# TabLeak experiment 46, TabLeak as in its paper.
TABLEAK_EXPERIMENT_46 = {
    **TABLEAK_EXPERIMENT_47,
    "post_selection": 30,
    "pooling": "median+softmax",
}

N_SEEDS = 3


def accuracy(eval_results):
    """TabLeak's accuracy, the share of features recovered."""
    return 100.0 * eval_results["mean_loss_tableak"]


def tableak_attack(dataset, net, X, y, config, seed, experiment):
    """TabLeak's own entry point, inverting the raw gradient."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    criterion = nn.CrossEntropyLoss()
    true_grad = [
        g.detach() for g in torch.autograd.grad(criterion(net(X), y), net.parameters())
    ]
    reconstruction = invert_grad(
        net=net,
        training_criterion=criterion,
        true_grad=true_grad,
        true_label=y,
        true_data=X,
        dataset=dataset,
        alpha=1.0,
        priors=None,
        device=config.device,
        **experiment,
    )
    return evaluate_attack(reconstruction, X, dataset, loss=float("nan"))


def driver_attack(dataset, net, X, y, config, seed):
    """The driver's baseline arm, pooled when the config restarts."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    client_params = synthesize_client_update(net, X, y, nn.CrossEntropyLoss(), config)
    iterations = TABLEAK_EXPERIMENT_47["max_iterations"]
    if config.post_selection > 1:
        [restarts] = attack_with_restarts(
            net, client_params, X, y, dataset, config, [iterations], use_constraints=False, seed=seed
        ).values()
        reconstruction, loss = restarts.pooled, restarts.losses[restarts.best]
    else:
        reconstruction, loss = run_attack(
            net,
            client_params,
            X,
            y,
            dataset,
            config,
            attack_iterations=iterations,
            use_constraints=False,
            sigmoid_trick=TABLEAK_EXPERIMENT_47["sigmoid_trick"],
        )
    return evaluate_attack(reconstruction, X, dataset, loss)


def main():
    parser = argparse.ArgumentParser(description="Check the driver's naive arm against TabLeak.")
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="Compare TabLeak as in its paper (experiment 46) against the pooled naive arm",
    )
    args = parser.parse_args()
    number, experiment = (46, TABLEAK_EXPERIMENT_46) if args.pooled else (47, TABLEAK_EXPERIMENT_47)

    torch.set_num_threads(1)
    config = AdultExperimentConfig(
        iterations_list=[experiment["max_iterations"]],
        device="cpu",
        random_seed=42,
        override=True,
        max_n_cpus=1,
        n_samples=N_SEEDS,
        batch_size=32,
        post_selection=experiment["post_selection"],
    )
    dataset = build_dataset(config)
    net = create_model(dataset, config)

    print(
        f"Comparing TabLeak's invert_grad against the driver's naive arm over {N_SEEDS} batches"
    )
    print(
        f"({experiment['max_iterations']} iterations, batch {config.batch_size}, "
        f"TabLeak experiment {number})\n"
    )

    tableak_scores, driver_scores = [], []
    for sample_id in range(1, N_SEEDS + 1):
        seed = config.random_seed + sample_id
        X, y = sample_batch(dataset, config, seed)
        tableak = accuracy(tableak_attack(dataset, net, X, y, config, seed, experiment))
        driver = accuracy(driver_attack(dataset, net, X, y, config, seed))
        tableak_scores.append(tableak)
        driver_scores.append(driver)
        print(
            f"  batch {sample_id}: TabLeak {tableak:6.2f}%   driver {driver:6.2f}%   "
            f"delta {driver - tableak:+.2f}"
        )

    tableak_scores, driver_scores = np.array(tableak_scores), np.array(driver_scores)
    gap = abs(driver_scores.mean() - tableak_scores.mean())
    # compared against the spread across batches
    spread = max(tableak_scores.std(), driver_scores.std(), 1e-6)

    print(
        f"\nTabLeak mean {tableak_scores.mean():.2f}% (sd {tableak_scores.std():.2f})"
    )
    print(f"driver  mean {driver_scores.mean():.2f}% (sd {driver_scores.std():.2f})")
    print(f"gap {gap:.2f} pp against a batch-to-batch spread of {spread:.2f} pp")

    if gap > spread:
        print(
            "\nFAIL: the driver's naive arm does not track TabLeak's attack. The minimal-FedAvg "
            "reduction to a single gradient does not hold as implemented."
        )
        return 1
    print(
        "\nOK: the driver's naive arm reproduces TabLeak's attack within batch-to-batch spread."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
