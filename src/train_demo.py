"""Train the synthetic SAC nulling-control demo."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

from env import EnvConfig, NullingControlEnv
from sac import SACAgent, SACConfig


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps-per-episode", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    env = NullingControlEnv(EnvConfig(max_steps=args.steps_per_episode, seed=args.seed))
    sac_cfg = SACConfig(batch_size=args.batch_size)
    agent = SACAgent(env.state_dim, env.action_dim, sac_cfg)

    total_steps = 0
    episode_returns = []
    episode_best_si = []

    for ep in range(args.episodes):
        state = env.reset()
        ep_return = 0.0
        best_si = np.inf

        for _ in range(args.steps_per_episode):
            if total_steps < args.warmup_steps:
                action = np.random.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
            else:
                action = agent.act(state, deterministic=False)

            next_state, reward, done, info = env.step(action)
            agent.buffer.add(state, action, reward, next_state, done)

            state = next_state
            ep_return += reward
            best_si = min(best_si, info["best_si_db"])
            total_steps += 1

            agent.update()

            if done:
                break

        episode_returns.append(ep_return)
        episode_best_si.append(best_si)

        if (ep + 1) % 50 == 0:
            print(f"Episode {ep+1:4d} | return={ep_return:7.3f} | best SI={best_si:7.2f} dB")

    torch.save(agent.actor.state_dict(), out_dir / "sac_actor.pt")

    with open(out_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "episodes": args.episodes,
                "steps_per_episode": args.steps_per_episode,
                "note": "Synthetic public demo results; not measured-channel paper results.",
            },
            f,
            indent=2,
        )

    plt.figure(figsize=(7, 4))
    plt.plot(episode_returns, linewidth=1.5)
    plt.xlabel("Episode")
    plt.ylabel("Episode return")
    plt.title("Synthetic SAC demo training curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "training_curve.png", dpi=200)
    print("Saved results/sac_actor.pt and results/training_curve.png")


if __name__ == "__main__":
    main()
