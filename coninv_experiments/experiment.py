"""
The experiment protocol shared by the per-dataset drivers: the TabLeak baseline (arm `naive`) and
COIN (arm `constrained`) against the update of a client that trains an untrained network on one
Monte-Carlo batch.
"""

import argparse
import copy
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import NamedTuple

import numpy as np
import torch

from attacks.ensembling import pooled_ensemble
from attacks.fed_avg_inversion_attack import fed_avg_attack
from coninv_experiments.common import (
    clear_unit_outputs,
    process_iteration_list,
    provenance,
    report_progress,
    results_are_complete,
    save_restart_scores,
    save_restarts,
    save_results,
    save_trace,
    setup_output_directory,
)
from coninv_experiments.evaluation import score_final_projection, score_reconstruction
from datasets.constraint import RHO_SCHEDULES
from models import NETWORKS, build_network, training_criterion
from utils.postprocess import post_process_continuous

ATTACK_LEARNING_RATE = 0.06
# Restart r starts from seed + r * RESTART_SEED_STRIDE, so no two restarts of any samples share a seed.
RESTART_SEED_STRIDE = 10_000
AGGREGATIONS = ("pooled", "best", "single")


class Arm(NamedTuple):
    name: str
    use_constraints: bool
    aggregation: str


ARMS = (Arm("naive", False, "pooled"), Arm("constrained", True, "best"))


class Restarts(NamedTuple):
    """An arm's restarts at one checkpoint."""

    members: tuple
    losses: tuple
    # At the last checkpoint the loss of the projected reconstruction, else `losses`.
    selection_losses: tuple
    violations: tuple
    best: int
    pooled: torch.Tensor


def attack_type(arm, aggregation):
    """The arm's name for its reported aggregation, suffixed by the aggregation otherwise."""
    return arm.name if aggregation == arm.aggregation else f"{arm.name}_{aggregation}"


def attack_types(config):
    """The attack types every checkpoint of a sample holds."""
    if config.post_selection == 1:
        return [arm.name for arm in ARMS]
    return [attack_type(arm, aggregation) for arm in ARMS for aggregation in AGGREGATIONS]


def create_model(dataset, config):
    """The untrained network every sample attacks, seeded from the base seed as in TabLeak."""
    torch.manual_seed(config.random_seed)
    return build_network(config.model, dataset, config.network_layout).to(config.device)


def sample_batch(dataset, config, seed):
    """One Monte-Carlo batch, drawn as in TabLeak's `single_inversion_fedsgd.py`."""
    np.random.seed(seed)
    X_train, y_train = dataset.get_Xtrain(), dataset.get_ytrain()
    indices = np.random.randint(X_train.size()[0], size=config.batch_size)
    return X_train[indices].clone().detach(), y_train[indices].clone().detach()


def local_batch_size(config):
    """`config.local_batch_size`, or all of the client's rows."""
    return config.local_batch_size or config.batch_size


def synthesize_client_update(original_net, X, y, criterion, config):
    """The client's parameters after plain local SGD, the update rule `simulate_local_training_for_attack` inverts."""
    client_net = copy.deepcopy(original_net)
    batch_size = local_batch_size(config)
    n_batches = int(np.ceil(X.shape[0] / batch_size))
    for _ in range(config.n_local_epochs):
        for b in range(n_batches):
            batch_slice = slice(b * batch_size, (b + 1) * batch_size)
            loss = criterion(client_net(X[batch_slice]), y[batch_slice])
            gradient = torch.autograd.grad(loss, list(client_net.parameters()))
            with torch.no_grad():
                for parameter, grad in zip(client_net.parameters(), gradient):
                    parameter -= config.local_lr * grad
    return [parameter.detach().clone() for parameter in client_net.parameters()]


def run_attack(
    original_net,
    client_params,
    X,
    y,
    dataset,
    config,
    attack_iterations,
    use_constraints,
    sigmoid_trick,
    checkpoint_iterations=None,
    checkpoint_callback=None,
    trace_callback=None,
    trace_period=10,
):
    """One attack trajectory; returns its reconstruction and loss."""
    rec_x, loss = fed_avg_attack(
        original_net=original_net,
        attacked_clients_params=[client_params],
        n_local_epochs=config.n_local_epochs,
        local_batch_size=local_batch_size(config),
        lr=config.local_lr,
        dataset=dataset,
        per_client_ground_truth_data=[X],
        per_client_ground_truth_labels=[y],
        attack_iterations=attack_iterations,
        attack_learning_rate=ATTACK_LEARNING_RATE,
        reconstruction_loss="cosine_sim",
        priors=None,
        epoch_matching_prior=None,
        initialization_mode="uniform",
        softmax_trick=True,
        gumbel_softmax_trick=False,
        temperature_mode="constant",
        sigmoid_trick=sigmoid_trick,
        sign_trick=True,
        lr_scheduler=config.lr_scheduler,
        device=config.device,
        criterion=training_criterion(config.model),
        use_constraints=use_constraints,
        rho_schedule=config.rho_schedule,
        checkpoint_iterations=checkpoint_iterations,
        checkpoint_callback=checkpoint_callback,
        trace_callback=trace_callback,
        trace_period=trace_period,
    )
    return rec_x[0], float(loss[0])


def _record_checkpoints(trajectory, forward=None):
    """A checkpoint callback storing each checkpoint in `trajectory` and passing it on to `forward`."""

    def _record(iteration, reconstruction, loss):
        trajectory[iteration] = (reconstruction.clone().detach(), loss)
        if forward is not None:
            forward(iteration, reconstruction, loss)

    return _record


def attack_with_restarts(
    original_net,
    client_params,
    X,
    y,
    dataset,
    config,
    checkpoints,
    use_constraints,
    seed,
    single_callback=None,
    trace_callback=None,
    trace_period=10,
):
    """
    `config.post_selection` restarts, aggregated per checkpoint. Restart 0 starts from the sample seed,
    so it is the single attack; only it is traced and passed to `single_callback`.

    :return: (dict) Checkpoint -> `Restarts`.
    """
    final = max(checkpoints)
    trajectories, final_losses = [], []
    for restart in range(config.post_selection):
        restart_seed = seed + restart * RESTART_SEED_STRIDE
        np.random.seed(restart_seed)
        torch.manual_seed(restart_seed)
        first = restart == 0
        trajectory = {}
        _, final_loss = run_attack(
            original_net,
            client_params,
            X,
            y,
            dataset,
            config,
            final,
            use_constraints,
            sigmoid_trick=not use_constraints,
            checkpoint_iterations=checkpoints,
            checkpoint_callback=_record_checkpoints(trajectory, single_callback if first else None),
            trace_callback=trace_callback if first else None,
            trace_period=trace_period,
        )
        trajectories.append(trajectory)
        final_losses.append(final_loss)

    aggregated = {}
    for checkpoint in checkpoints:
        members, losses = zip(*(trajectory[checkpoint] for trajectory in trajectories))
        selection_losses = tuple(final_losses) if checkpoint == final else losses
        violations = tuple(violated_checks(member, dataset) for member in members)
        aggregated[checkpoint] = aggregate_restarts(
            members, losses, selection_losses, violations, dataset, config, use_constraints
        )
    return aggregated


def aggregate_restarts(members, losses, selection_losses, violations, dataset, config, use_constraints):
    """The best restart, by `select_restart` for COIN and the lowest loss for TabLeak, and all restarts
    pooled onto it by `config.pooling`. Also replays restarts read back by `common.load_restarts`."""
    tolerance = config.selection_tolerance if use_constraints else 0.0
    ranked = violations if use_constraints else (0,) * len(members)
    best = select_restart(selection_losses, ranked, tolerance)
    pooled = pooled_ensemble(list(members), members[best], dataset, pooling=config.pooling)
    return Restarts(members, losses, selection_losses, violations, best, pooled)


def select_restart(selection_losses, violations, tolerance):
    """Among the restarts within a factor 1 + `tolerance` of the lowest loss, the one with the fewest
    violated checks, then the lowest loss."""
    bound = (1 + tolerance) * min(selection_losses)
    candidates = [restart for restart, loss in enumerate(selection_losses) if loss <= bound]
    return min(candidates, key=lambda restart: (violations[restart], selection_losses[restart]))


def decode_for_scoring(reconstruction, dataset):
    """
    :return: (torch.tensor, np.ndarray) The reconstruction clamped to the feature bounds, as TabLeak does
        before scoring, and its decoding.
    """
    clamped = post_process_continuous(reconstruction.clone().detach(), dataset)
    return clamped, dataset.decode_batch(clamped, standardized=dataset.standardized)


def violated_checks(reconstruction, dataset):
    """The (row, constraint) checks a reconstruction fails, as CATS counts them."""
    _, decoded = decode_for_scoring(reconstruction, dataset)
    masks = dataset.constraint_violation_masks(decoded, apply_equality_tolerance=True)
    return int(sum(mask.sum() for mask in masks.values()))


def restart_scores(restarts, X, dataset):
    """The selection inputs and scores of every restart at one checkpoint."""
    rows = []
    for restart, member in enumerate(restarts.members):
        scores = evaluate_attack(member, X, dataset, restarts.losses[restart])
        rows.append(
            {
                "restart": restart,
                "loss": restarts.losses[restart],
                "selection_loss": restarts.selection_losses[restart],
                "violated_checks": restarts.violations[restart],
                "mean_loss_tableak": scores["mean_loss_tableak"],
                "mean_loss_cats": scores["mean_loss_cats"],
                "mean_loss_tableak_projected": scores["final_projection"]["mean_loss_tableak"],
                "mean_loss_cats_projected": scores["final_projection"]["mean_loss_cats"],
            }
        )
    return rows


def evaluate_attack(reconstruction, X, dataset, loss):
    """The scores of a reconstruction before and after the final projection."""
    clamped, reconstructed_data = decode_for_scoring(reconstruction, dataset)
    original_data = dataset.decode_batch(
        X.clone().detach(), standardized=dataset.standardized
    )

    return {
        "reconstruction_loss": float(loss),
        **score_reconstruction(original_data, reconstructed_data, dataset),
        "final_projection": score_final_projection(clamped, original_data, dataset),
    }


def run_sample(sample_id, job_name, config, build_dataset):
    """Both arms against one Monte-Carlo batch, from the same seed. `build_dataset` must be picklable."""
    torch.set_num_threads(1)
    seed = config.random_seed + sample_id
    output_dir = setup_output_directory(job_name, f"sample{sample_id}")

    max_iteration = max(config.iterations_list)
    checkpoints = sorted(set(config.iterations_list))
    clear_unit_outputs(output_dir)

    dataset = build_dataset(config)
    original_net = create_model(dataset, config)
    X, y = sample_batch(dataset, config, seed)
    criterion = training_criterion(config.model)
    client_params = synthesize_client_update(original_net, X, y, criterion, config)

    summary = {}
    tracing = config.trace_period > 0

    def make_callback(name):
        def _callback(iteration, reconstruction, loss_value):
            eval_results = evaluate_attack(reconstruction, X, dataset, loss_value)
            save_results(
                output_dir,
                sample_id,
                iteration,
                name,
                eval_results,
                eval_results["reconstructed_data"],
            )
            summary[(iteration, name)] = eval_results["mean_loss_tableak"]

        return _callback

    def make_trace_callback(records):
        def _trace(record):
            records.append(record)

        return _trace

    for arm in ARMS:
        np.random.seed(seed)
        torch.manual_seed(seed)
        trace_records = [] if tracing else None
        trace_callback = make_trace_callback(trace_records) if tracing else None
        if config.post_selection > 1:
            aggregated = attack_with_restarts(
                original_net,
                client_params,
                X,
                y,
                dataset,
                config,
                checkpoints,
                arm.use_constraints,
                seed,
                single_callback=make_callback(attack_type(arm, "single")),
                trace_callback=trace_callback,
                trace_period=config.trace_period,
            )
            for checkpoint, restarts in aggregated.items():
                # saved before the metrics, so that complete metrics imply saved restarts
                if config.score_restarts:
                    save_restart_scores(output_dir, checkpoint, arm.name, restart_scores(restarts, X, dataset))
                if checkpoint == max_iteration:
                    save_restarts(output_dir, checkpoint, arm.name, restarts)
                loss = restarts.losses[restarts.best]
                make_callback(attack_type(arm, "pooled"))(checkpoint, restarts.pooled, loss)
                make_callback(attack_type(arm, "best"))(checkpoint, restarts.members[restarts.best], loss)
        else:
            run_attack(
                original_net,
                client_params,
                X,
                y,
                dataset,
                config,
                attack_iterations=max_iteration,
                use_constraints=arm.use_constraints,
                sigmoid_trick=not arm.use_constraints,
                checkpoint_iterations=checkpoints,
                checkpoint_callback=make_callback(arm.name),
                trace_callback=trace_callback,
                trace_period=config.trace_period,
            )
        if tracing:
            save_trace(output_dir, sample_id, arm.name, trace_records)

    return sample_id, summary


def _run_sample_task(args):
    return run_sample(*args)


def run_experiment(job_name, config, build_dataset, dataset_name, details=()):
    """Attack every sample of a job without complete results; `details` are extra header lines."""
    max_iteration = max(config.iterations_list)
    checkpoints = sorted(set(config.iterations_list))
    expected_attack_types = attack_types(config)
    restart_arms = [arm.name for arm in ARMS] if config.post_selection > 1 else []
    sample_ids = list(range(1, config.n_samples + 1))

    print(
        f"[{datetime.now().isoformat()}] Starting {dataset_name} Constrained Inversion Attack Evaluation"
    )
    print(f"Job name: {job_name}")
    print(f"Samples: {config.n_samples} batches of {config.batch_size}")
    print(f"Iterations: {config.iterations_list}")
    print(f"Device: {config.device}")
    print(f"Random seed: {config.random_seed} (+ sample offset)")
    print(
        f"Model: {config.model}, layout {list(config.network_layout)}, untrained; "
        f"{config.n_local_epochs} local epoch(s) in batches of {local_batch_size(config)} at lr {config.local_lr}"
    )
    print(f"Categorical projection: {config.categorical_projection}")
    for line in details:
        print(line)
    if config.post_selection > 1:
        reported = ", ".join(f"{arm.name} reports {arm.aggregation}" for arm in ARMS)
        print(
            f"Restarts: {config.post_selection} per arm, scored at every checkpoint pooled by "
            f"{config.pooling!r}, as the best restart and as the first restart alone; {reported}"
        )
        selection = (
            "the lowest loss, as TabLeak's"
            if config.selection_tolerance == 0
            else "fewest violated constraint checks within a factor "
            f"{1 + config.selection_tolerance:g} of the lowest loss"
        )
        print(
            f"COIN's best restart: {selection}; the restarts of the last checkpoint are saved"
            + ("; every restart is scored" if config.score_restarts else "")
        )

    output_dir = setup_output_directory(job_name)
    print(f"Output directory: {output_dir}")

    pending, skipped = [], []
    for sample_id in sample_ids:
        sample_dir = setup_output_directory(job_name, f"sample{sample_id}")
        if not config.override and results_are_complete(
            sample_dir, checkpoints, expected_attack_types, restart_arms
        ):
            skipped.append(sample_id)
        else:
            pending.append(sample_id)

    if skipped:
        print(
            f"Skipping {len(skipped)} sample(s) with existing results (set override to redo)."
        )
    if not pending:
        print("Nothing to do.")
        return

    run_record = {
        "job_name": job_name,
        "config": config._asdict(),
        "provenance": provenance(),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_record, indent=2, default=str) + "\n"
    )

    max_workers = max(1, min(config.max_n_cpus, os.cpu_count() or 1, len(pending)))
    print(f"\n{'=' * 70}")
    print(f"Attacks to {max_iteration} iterations; checkpoints: {checkpoints}")
    print(f"Attacking {len(pending)} sample(s) with {max_workers} worker process(es)")
    print(f"{'=' * 70}\n")

    tasks = [(sample_id, job_name, config, build_dataset) for sample_id in pending]

    if max_workers <= 1:
        for done_count, task in enumerate(tasks, start=1):
            sample_id, summary = _run_sample_task(task)
            report_progress(
                f"sample {sample_id}", summary, checkpoints, done_count, len(tasks)
            )
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
            futures = [pool.submit(_run_sample_task, task) for task in tasks]
            for done_count, future in enumerate(as_completed(futures), start=1):
                sample_id, summary = future.result()
                report_progress(
                    f"sample {sample_id}", summary, checkpoints, done_count, len(tasks)
                )

    print(f"\n[{datetime.now().isoformat()}] All attacks completed!")
    print(f"Results saved to: {output_dir}")


def build_parser(dataset_name, config_type):
    """The command line all drivers share, with the dataset's config defaults."""
    defaults = config_type._field_defaults
    parser = argparse.ArgumentParser(
        description=f"{dataset_name} Constrained Inversion Attack Evaluation"
    )
    parser.add_argument(
        "--job-name",
        type=str,
        required=True,
        help="Unique name for this job (used for output directory)",
    )
    parser.add_argument(
        "--iterations",
        type=str,
        default="1500",
        help="Attack iterations as comma-separated list. Default: 1500",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=50,
        help="Number of Monte-Carlo batches to attack. Default: 50",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=defaults["batch_size"],
        help=f"Rows the client holds, which the attack reconstructs. Default: {defaults['batch_size']}",
    )
    parser.add_argument(
        "--local-batch-size",
        type=int,
        default=defaults["local_batch_size"],
        help="The client's local batch size; by default it trains on all its rows at once",
    )
    parser.add_argument(
        "--n-local-epochs",
        type=int,
        default=defaults["n_local_epochs"],
        help=f"Local epochs over the client's rows. Default: {defaults['n_local_epochs']}",
    )
    parser.add_argument(
        "--local-lr",
        type=float,
        default=defaults["local_lr"],
        help=f"The client's local learning rate. Default: {defaults['local_lr']:g}",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=defaults["model"],
        choices=sorted(NETWORKS),
        help=f"Attacked architecture. Default: {defaults['model']}",
    )
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Base random seed; sample N uses seed + N. Default: 42",
    )
    parser.add_argument(
        "--categorical-projection",
        type=str,
        default=defaults["categorical_projection"],
        choices=["ste", "softmax"],
        help="How the penalty reads categorical blocks. "
        f"Default: {defaults['categorical_projection']}",
    )
    parser.add_argument(
        "--rho-max",
        type=float,
        default=defaults["rho_max"],
        help="Upper bound on the augmented-Lagrangian penalty parameter. "
        f"Default: {defaults['rho_max']:g}",
    )
    parser.add_argument(
        "--rho-init",
        type=float,
        default=defaults["rho_init"],
        help="Initial value of the augmented-Lagrangian penalty parameter. "
        f"Default: {defaults['rho_init']:g}",
    )
    parser.add_argument(
        "--rho-schedule",
        type=str,
        default=defaults["rho_schedule"],
        choices=RHO_SCHEDULES,
        help="How the outer step grows the augmented-Lagrangian penalty parameter. "
        f"Default: {defaults['rho_schedule']}",
    )
    parser.add_argument(
        "--lr-scheduler",
        action=argparse.BooleanOptionalAction,
        default=defaults["lr_scheduler"],
        help="Cosine-anneal the attack learning rate. "
        f"Default: {'enabled' if defaults['lr_scheduler'] else 'disabled'}",
    )
    parser.add_argument(
        "--post-selection",
        type=int,
        default=defaults["post_selection"],
        help=f"Independent restarts per attack. Default: {defaults['post_selection']}",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default=defaults["pooling"],
        help="Pooling across restarts, a scheme of pooled_ensemble. "
        f"Default: {defaults['pooling']}",
    )
    parser.add_argument(
        "--selection-tolerance",
        type=float,
        default=defaults["selection_tolerance"],
        help="COIN's best restart has the fewest violated constraint checks among the restarts within "
        "a factor 1 + this of the lowest loss; 0 picks the lowest loss. "
        f"Default: {defaults['selection_tolerance']}",
    )
    parser.add_argument(
        "--score-restarts",
        action=argparse.BooleanOptionalAction,
        default=defaults["score_restarts"],
        help="Also score every restart, to calibrate the selection tolerance. "
        f"Default: {'enabled' if defaults['score_restarts'] else 'disabled'}",
    )
    parser.add_argument(
        "--override",
        action="store_true",
        help="Recompute samples that already have results",
    )
    parser.add_argument(
        "--max-n-cpus",
        type=int,
        default=10,
        help="Maximum number of worker processes. Default: 10",
    )
    parser.add_argument(
        "--trace-period",
        type=int,
        default=defaults["trace_period"],
        help="Emit within-trajectory diagnostics every N inner steps (and on every dual step); "
        f"0 disables tracing. Default: {defaults['trace_period']}",
    )
    return parser


def shared_config_arguments(args):
    """The config fields of the shared command line."""
    return dict(
        iterations_list=process_iteration_list(args.iterations),
        device=args.device,
        random_seed=args.random_seed,
        override=args.override,
        max_n_cpus=args.max_n_cpus,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
        local_batch_size=args.local_batch_size,
        n_local_epochs=args.n_local_epochs,
        local_lr=args.local_lr,
        model=args.model,
        categorical_projection=args.categorical_projection,
        rho_max=args.rho_max,
        rho_init=args.rho_init,
        rho_schedule=args.rho_schedule,
        lr_scheduler=args.lr_scheduler,
        post_selection=args.post_selection,
        pooling=args.pooling,
        selection_tolerance=args.selection_tolerance,
        score_restarts=args.score_restarts,
        trace_period=args.trace_period,
    )
