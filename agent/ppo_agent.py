# PPO agent implementation
"""
==========================================================

CARB-ISAC

PPO Agent

==========================================================

Uses Stable-Baselines3 PPO

==========================================================
"""

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

import os


class PPOAgent:

    def __init__(

        self,

        env,

        model_path="models/ppo_carb"

    ):

        self.env = Monitor(env)

        self.model_path = model_path

        self.model = PPO(

            policy="MlpPolicy",

            env=self.env,

            learning_rate=3e-4,

            n_steps=2048,

            batch_size=64,

            n_epochs=10,

            gamma=0.99,

            gae_lambda=0.95,

            clip_range=0.2,

            ent_coef=0.01,

            vf_coef=0.5,

            verbose=1,

            tensorboard_log="results/tensorboard"

        )

    # ----------------------------------------------------

    def train(

        self,

        total_timesteps

    ):

        self.model.learn(

            total_timesteps=total_timesteps,

            progress_bar=True

        )

    # ----------------------------------------------------

    def save(self):

        os.makedirs(

            os.path.dirname(

                self.model_path

            ),

            exist_ok=True

        )

        self.model.save(

            self.model_path

        )

    # ----------------------------------------------------

    def load(self):

        self.model = PPO.load(

            self.model_path,

            env=self.env

        )

    # ----------------------------------------------------

    def predict(

        self,

        observation,

        deterministic=True

    ):

        action, _ = self.model.predict(

            observation,

            deterministic=deterministic

        )

        return int(action)

    # ----------------------------------------------------

    def evaluate(

        self,

        episodes=10

    ):

        rewards = []

        for _ in range(episodes):

            observation, _ = self.env.reset()

            done = False

            total_reward = 0

            while not done:

                action = self.predict(

                    observation

                )

                (

                    observation,

                    reward,

                    terminated,

                    truncated,

                    info,

                ) = self.env.step(action)

                done = terminated or truncated

                total_reward += reward

            rewards.append(total_reward)

        return {

            "average_reward": sum(rewards) / len(rewards),

            "maximum_reward": max(rewards),

            "minimum_reward": min(rewards),

        }