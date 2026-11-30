"""Saving the notebooks' figures."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
from common import REPO_ROOT


def _figures_directory(results_dir):
    """The results directory mirrored under `figures/`."""
    return (
        REPO_ROOT
        / "figures"
        / Path(results_dir).resolve().relative_to(REPO_ROOT / "results")
    )


def save_figure(results_dir, filename, fig=None, **savefig_kwargs):
    """Save a figure beside its results, and as a PDF under the tracked `figures/`."""
    fig = plt.gcf() if fig is None else fig
    figures_dir = _figures_directory(results_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(os.path.join(results_dir, filename), **savefig_kwargs)
    fig.savefig(figures_dir / Path(filename).with_suffix(".pdf"), **savefig_kwargs)
