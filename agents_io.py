"""Load trained agents from run folders (runs/<name>/best.pt or model.pt)."""

from __future__ import annotations

import json
import os


def run_config(run_dir: str) -> dict:
    """Algorithm + architecture of a run: from config.json, else guessed from the folder name."""
    path = os.path.join(run_dir, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    name = os.path.basename(run_dir.rstrip("/"))
    tokens = name.split("_")
    algo = "ppo" if tokens[0] == "ppo" else "dqn"
    arch = next((t for t in tokens if t in ("mlp", "embed")), "embed" if algo == "ppo" else "mlp")
    hidden = 256
    return {"algo": algo, "arch": arch, "hidden": hidden}


def load_agent(run_dir: str, which: str = "best"):
    cfg = run_config(run_dir)
    weights = os.path.join(run_dir, f"{which}.pt")
    if not os.path.exists(weights):
        weights = os.path.join(run_dir, "model.pt")
    if cfg["algo"] == "ppo":
        from agents.ppo import PPOAgent
        agent = PPOAgent(arch=cfg["arch"], hidden=cfg.get("hidden", 256))
    else:
        from agents.dqn import DQNAgent
        agent = DQNAgent(arch=cfg["arch"], hidden=cfg.get("hidden", 256), buffer_size=1)
        agent.epsilon = 0.0
    agent.load(weights)
    return agent
