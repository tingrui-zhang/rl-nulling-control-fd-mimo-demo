# RL Nulling-Control Demo for FD mMIMO

This repository provides a simplified public demo of reinforcement-learning-based nulling-control beamforming for full-duplex massive MIMO (FD mMIMO).

The demo is inspired by research on joint downlink/uplink (DL/UL) nulling-angle control, where an RL agent selects feasible nulling angles to reduce Tx--Rx self-interference (SI) relative to a maximum-directivity beamforming (MDB) baseline.

## Important note

This is a **public educational / portfolio demo**. It does **not** include:

- proprietary measured self-interference channel data,
- S-parameter measurements,
- lab-owned datasets,
- trained research checkpoints,
- unpublished research code,
- third-party SAC implementation code.

The SAC implementation in this repository is a compact from-scratch demo written for portfolio purposes. It is not an exact reproduction of the research training pipeline.

## Demo idea

For each DL/UL steering-angle condition:

- **State:** normalized DL/UL steering angles and current nulling angles.
- **Action:** two continuous values in `[-1, 1]`, mapped to feasible DL/UL nulling angles.
- **Feasible-angle mapping:** skips the forbidden region around each steering angle so the null is not placed too close to the desired main beam.
- **Reward:** MDB-referenced reward based on synthetic SI improvement over a baseline.
- **Agent:** Soft Actor-Critic (SAC) with twin Q-networks and entropy regularization.

## Repository structure

```text
rl-nulling-control-fd-mimo-demo/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── env.py
│   ├── sac.py
│   ├── train_demo.py
│   ├── evaluate_policy.py
│   └── plot_results.py
├── results/
│   └── .gitkeep
└── notebooks/
    └── README.md
```

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train a small SAC demo:

```bash
python src/train_demo.py --episodes 300 --steps-per-episode 5
```

Evaluate a trained checkpoint:

```bash
python src/evaluate_policy.py --checkpoint results/sac_actor.pt --n-points 2000
```

Plot synthetic SI maps:

```bash
python src/plot_results.py --checkpoint results/sac_actor.pt
```

## Expected outputs

The scripts generate files under `results/`, such as:

```text
training_curve.png
evaluation_summary.json
synthetic_si_map.png
```

The numeric values are synthetic demo results and should not be interpreted as measured-channel paper results.

## Related research concept

This demo illustrates the software structure behind:

- continuous-action RL for DL/UL nulling-angle control,
- MDB-referenced reward design,
- feasible-angle mapping,
- synthetic beam-level SI feedback,
- SAC-based policy learning.

