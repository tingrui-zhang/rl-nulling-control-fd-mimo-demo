"""Evaluate a trained synthetic SAC policy."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
import torch

from env import EnvConfig, NullingControlEnv
from sac import Actor


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="results/sac_actor.pt")
    parser.add_argument("--n-points", type=int, default=2000)
    parser.add_argument("--steps-per-episode", type=int, default=5)
    parser.add_argument("--seed", type=int, default=11)
    return parser.parse_args()


def main():
    args = parse_args()
    env = NullingControlEnv(EnvConfig(max_steps=args.steps_per_episode, seed=args.seed))
    actor = Actor(env.state_dim, env.action_dim)
    actor.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    actor.eval()

    mdb_vals = []
    best_vals = []
    improvements = []

    for _ in range(args.n_points):
        state = env.reset()
        best_si = np.inf
        mdb_si = None

        for _ in range(args.steps_per_episode):
            state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action = actor.deterministic(state_t).numpy()[0]
            next_state, reward, done, info = env.step(action)
            state = next_state
            best_si = min(best_si, info["best_si_db"])
            mdb_si = info["mdb_si_db"]
            if done:
                break

        mdb_vals.append(mdb_si)
        best_vals.append(best_si)
        improvements.append(mdb_si - best_si)

    summary = {
        "n_points": args.n_points,
        "average_mdb_si_db": float(np.mean(mdb_vals)),
        "average_rl_si_db": float(np.mean(best_vals)),
        "average_improvement_db": float(np.mean(improvements)),
        "median_improvement_db": float(np.median(improvements)),
        "note": "Synthetic public demo results; not measured-channel paper results.",
    }

    Path("results").mkdir(exist_ok=True)
    with open("results/evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
