# COIN: Constrained Inversion

Code for the paper *Constrained Inversion: Leveraging Constraints On Tabular Data For Model Inversion*.

## Abstract
Federated Learning (FL) was proposed as a privacy-preserving approach to machine learning, as it does not require sharing raw data. However, FL has been shown to be vulnerable to numerous attacks, including the reconstruction of private training data. Existing attacks do not integrate knowledge about the structure of the underlying data and thus likely underestimate the risk of data leakage. 

Focusing on tabular data, we design COIN, a constraint optimization approach to gradient inversion, which leverages the Augmented Lagrangian Method to integrate constraints into the search for the training data. At the end of the reconstruction, COIN furthermore projects the result onto the feasible space, ensuring that all constraints are met. Moreover, we extend the standard evaluation metrics for reconstruction to include a score on how well constraints are satisfied. 

We evaluate COIN on three different datasets and three different models, finding that it outperforms the baseline attack by 6--17\%. 

> **Fork of TabLeak.** This repository is a fork of the code of
> [TabLeak: Tabular Data Leakage in Federated Learning](https://openreview.net/forum?id=mRiDy4qGwB)
> (Vero et al., ICML 2023), on which COIN builds and against which it is compared. TabLeak's original
> README is kept unchanged in [README_TabLeak.md](README_TabLeak.md).

## Repository Structure

| Path | Content |
|---|---|
| `coninv_experiments/` | The COIN experiments: dataset drivers, the paper's experiment runner, tables and figures |
| `attacks/fed_avg_inversion_attack.py` | The attack; COIN is TabLeak's FedAvg attack with `use_constraints=True` |
| `datasets/constraint.py`, `datasets/constraint_dataset.py` | Constraint definitions, the augmented Lagrangian and the final projection |
| `datasets/{ADULT,LCLD}/dataset_constraints.py`, `datasets/fin_data.py` | The constraints of ADULT, LCLD and FinData |
| `paper/figures/` | The paper's figures |
| `tableak_experiments/` | TabLeak's original experiments |
| `attacks/`, `datasets/`, `models/`, `utils/`, `defenses/` | The library of TabLeak, extended for COIN |

## Setup

```bash
conda env create -f environment.yml
conda activate const-tableak
pip install -e .
```

The datasets are included in `datasets/`. Run all commands from the repository root.

## Running COIN

One experiment, TabLeak and COIN on 50 ADULT batches:

```bash
python coninv_experiments/run_adult_inversion_attacks.py \
    --job-name=adult_exp1 --iterations=100,1500,10000 --n-samples=50
```

The paper's experiments, by stage:

```bash
python -m coninv_experiments.run_paper_experiments evaluation --list      # jobs by index
python -m coninv_experiments.run_paper_experiments evaluation --index=0   # one job
python coninv_experiments/paper_figures.py                               # the paper's figures
```

The paper's tables are in `coninv_experiments/COIN_evaluation.ipynb`.
[`coninv_experiments/CONSTRAINT_ATTACK_README.md`](coninv_experiments/CONSTRAINT_ATTACK_README.md)
describes the full workflow, all options, the output format and how to run the stages on a SLURM
cluster.

## TabLeak's Experiments

TabLeak's experiments are described in [README_TabLeak.md](README_TabLeak.md). Its scripts and
notebooks were moved to `tableak_experiments/`, so run them as e.g.
`./tableak_experiments/fedsgd_attacks.sh 'ADULT' 50 42 50 0` from the repository root. They were
written for Python 3.8 and PyTorch 1.7–1.10 and are not re-validated on this environment.

## License

TabLeak is released under the MIT license in [LICENSE.txt](LICENSE.txt), which applies to the code
this repository is forked from.

## Citation
Our Work:
```
TBA
```
---

TabLeak, on which this code builds:

```
@misc{vero2023tableak,
      title={TabLeak: Tabular Data Leakage in Federated Learning},
      author={Mark Vero and Mislav Balunović and Dimitar I. Dimitrov and Martin Vechev},
      year={2023},
      eprint={2210.01785},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}
```
