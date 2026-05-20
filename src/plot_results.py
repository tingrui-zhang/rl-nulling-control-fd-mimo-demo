"""Plot synthetic policy behavior over the DL/UL steering plane."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from env import EnvConfig, NullingControlEnv
from sac import Actor


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="results/sac_actor.pt")
    parser.add_argument("--grid-step", type=float, default=2.0)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = EnvConfig(max_steps=5, seed=123)
    env = NullingControlEnv(cfg)

    actor = Actor(env.state_dim, env.action_dim)
    actor.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    actor.eval()

    theta_vals = np.arange(cfg.steering_min_deg, cfg.steering_max_deg + 1e-9, args.grid_step)
    xs, ys, mdb_vals, rl_vals, imp_vals = [], [], [], [], []

    for td in theta_vals:
        for tu in theta_vals:
            env.theta_d = float(td)
            env.theta_u = float(tu)
            env.step_count = 0
            env.best_si = np.inf
            env.null_d = 0.0
            env.null_u = 0.0
            state = env._state()

            mdb_si = None
            best_si = np.inf
            for _ in range(cfg.max_steps):
                state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    action = actor.deterministic(state_t).numpy()[0]
                state, _, done, info = env.step(action)
                mdb_si = info["mdb_si_db"]
                best_si = min(best_si, info["best_si_db"])
                if done:
                    break

            xs.append(td)
            ys.append(tu)
            mdb_vals.append(mdb_si)
            rl_vals.append(best_si)
            imp_vals.append(mdb_si - best_si)

    xs = np.array(xs)
    ys = np.array(ys)
    mdb_vals = np.array(mdb_vals)
    rl_vals = np.array(rl_vals)
    imp_vals = np.array(imp_vals)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sc = plt.scatter(xs, ys, c=mdb_vals, s=16)
    plt.colorbar(sc, label="Synthetic MDB SI (dB)")
    plt.xlabel("DL steering angle (deg)")
    plt.ylabel("UL steering angle (deg)")
    plt.title("Synthetic MDB baseline")

    plt.subplot(1, 2, 2)
    sc = plt.scatter(xs, ys, c=rl_vals, s=16)
    plt.colorbar(sc, label="Synthetic RL SI (dB)")
    plt.xlabel("DL steering angle (deg)")
    plt.ylabel("UL steering angle (deg)")
    plt.title("Synthetic SAC nulling-control policy")
    plt.tight_layout()
    plt.savefig(out_dir / "synthetic_si_map.png", dpi=200)

    plt.figure(figsize=(6, 5))
    sc = plt.scatter(xs, ys, c=imp_vals, s=16)
    plt.colorbar(sc, label="Synthetic SI improvement over MDB (dB)")
    plt.xlabel("DL steering angle (deg)")
    plt.ylabel("UL steering angle (deg)")
    plt.title("Synthetic SAC improvement map")
    plt.tight_layout()
    plt.savefig(out_dir / "synthetic_improvement_map.png", dpi=200)
    print("Saved results/synthetic_si_map.png and results/synthetic_improvement_map.png")


if __name__ == "__main__":
    main()
