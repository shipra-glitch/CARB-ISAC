# Training entrypoint
"""
==========================================================

CARB-ISAC

Training Script

Author : Shipra

==========================================================
"""

import os
import random
import numpy as np
import torch

from config import (
    SEED,
    TOTAL_TIMESTEPS,
)

from env.isac_env import ISACEnvironment
from agent.ppo_agent import PPOAgent


# ==========================================================
# Reproducibility
# ==========================================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed(SEED)

    torch.cuda.manual_seed_all(SEED)


# ==========================================================
# Create folders
# ==========================================================

os.makedirs("models", exist_ok=True)

os.makedirs("results", exist_ok=True)

os.makedirs("results/logs", exist_ok=True)

os.makedirs("results/figures", exist_ok=True)


# ==========================================================
# Main
# ==========================================================

def main():

    print("=" * 60)

    print("CARB-ISAC")

    print("Confidence Adaptive Reinforcement Beamforming")

    print("=" * 60)

    ########################################################

    print("\nCreating Environment...")

    env = ISACEnvironment()

    ########################################################

    print("Initializing PPO Agent...")

    agent = PPOAgent(env)

    ########################################################

    print("\nTraining Started...")

    print(f"Timesteps : {TOTAL_TIMESTEPS}")

    ########################################################

    agent.train(

        total_timesteps=TOTAL_TIMESTEPS

    )

    ########################################################

    print("\nSaving Model...")

    agent.save()

    ########################################################

    print("\nEvaluating Model...")

    metrics = agent.evaluate(

        episodes=10

    )

    ########################################################

    print("\nTraining Complete\n")

    print("=" * 60)

    print("Evaluation")

    print("=" * 60)

    print(

        f"Average Reward : "

        f"{metrics['average_reward']:.3f}"

    )

    print(

        f"Maximum Reward : "

        f"{metrics['maximum_reward']:.3f}"

    )

    print(

        f"Minimum Reward : "

        f"{metrics['minimum_reward']:.3f}"

    )

    print("=" * 60)


# ==========================================================

if __name__ == "__main__":

    main()