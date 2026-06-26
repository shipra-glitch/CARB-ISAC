# Evaluation entrypoint
"""
==========================================================

CARB-ISAC

Model Evaluation

Author : Shipra

==========================================================
"""

import numpy as np

from env.isac_env import ISACEnvironment
from agent.ppo_agent import PPOAgent


def evaluate(episodes=20):

    env = ISACEnvironment()

    agent = PPOAgent(env)

    agent.load()

    rewards = []

    throughputs = []

    sinrs = []

    detections = []

    beam_history = []

    for episode in range(episodes):

        observation, _ = env.reset()

        done = False

        episode_reward = 0

        while not done:

            action = agent.predict(observation)

            observation, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

            episode_reward += reward

            throughputs.append(info["throughput"])

            sinrs.append(info["sinr"])

            detections.append(info["detected_targets"])

            beam_history.append(info["beam"])

        rewards.append(episode_reward)

    print("=" * 60)

    print("Evaluation Results")

    print("=" * 60)

    print(f"Episodes              : {episodes}")

    print(f"Average Reward        : {np.mean(rewards):.3f}")

    print(f"Average Throughput    : {np.mean(throughputs):.2f} Mbps")

    print(f"Average SINR          : {np.mean(sinrs):.2f} dB")

    print(f"Average Detection     : {np.mean(detections):.2f}")

    print(f"Beam Switching Count  : {len(np.unique(beam_history))}")

    print("=" * 60)

    results = {

        "reward": np.mean(rewards),

        "throughput": np.mean(throughputs),

        "sinr": np.mean(sinrs),

        "detection": np.mean(detections),

        "beam_history": beam_history

    }

    return results


if __name__ == "__main__":

    evaluate()