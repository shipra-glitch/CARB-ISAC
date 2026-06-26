"""
==========================================================
CARB-ISAC

Gymnasium Environment

Author : Shipra Prashanth
==========================================================
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from gymnasium import spaces

from config import (
    NUM_BEAMS,
    NUM_USERS,
    NUM_TARGETS,
    MAX_EPISODE_STEPS,
    BASE_STATION,
    TRANSMIT_POWER_DBM,
)

from env.mobility import MobilityEngine
from env.beamforming import Beamformer
from env.channel import WirelessChannel

from carb.carb import CARB


class ISACEnvironment(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self):

        super().__init__()

        #####################################################
        # Core Modules
        #####################################################

        self.mobility = MobilityEngine()

        self.beamformer = Beamformer()

        self.channel = WirelessChannel(
            self.beamformer
        )

        self.carb = CARB()

        #####################################################

        self.current_step = 0

        #####################################################
        # Action Space
        #####################################################

        self.action_space = spaces.Discrete(
            NUM_BEAMS
        )

        #####################################################
        # Observation Space
        #####################################################

        obs_dim = (

            NUM_USERS * 2 +

            NUM_TARGETS * 2 +

            5

        )

        self.observation_space = spaces.Box(

            low=-np.inf,

            high=np.inf,

            shape=(obs_dim,),

            dtype=np.float32

        )

    #########################################################

    def _communication_metrics(self):

        users = self.mobility.user_positions()

        throughputs = []

        sinrs = []

        for user in users:

            metrics = self.channel.communication_metrics(
                user
            )

            throughputs.append(
                metrics["throughput_mbps"]
            )

            sinrs.append(
                metrics["sinr_db"]
            )

        return (

            float(np.mean(throughputs)),

            float(np.mean(sinrs))

        )

    #########################################################

    def _sensing_metrics(self):

        beam_angle = self.beamformer.get_beam_angle()

        detected = 0

        base = np.array(
            [
                BASE_STATION.x,
                BASE_STATION.y
            ]
        )

        targets = self.mobility.target_positions()

        for target in targets:

            target_angle = self.beamformer.calculate_target_angle(
                base,
                target
            )

            gain = self.beamformer.gaussian_gain(
                beam_angle,
                target_angle
            )

            if gain > 5:

                detected += 1

        return detected

    #########################################################

    def _get_state(self):

        users = self.mobility.user_positions()

        targets = self.mobility.target_positions()

        throughput, sinr = self._communication_metrics()

        detected = self._sensing_metrics()

        #################################################
        # Normalization
        #################################################

        beam = self.beamformer.current_beam / (NUM_BEAMS - 1)

        throughput = np.clip(
            throughput / 150.0,
            0,
            1
        )

        sinr = np.clip(
            (sinr + 20) / 60,
            0,
            1
        )

        detected = detected / NUM_TARGETS

        step = self.current_step / MAX_EPISODE_STEPS

        #################################################

        state = np.concatenate(

            [

                users.flatten(),

                targets.flatten(),

                np.array(

                    [

                        beam,

                        sinr,

                        throughput,

                        detected,

                        step

                    ],

                    dtype=np.float32

                )

            ]

        )

        return state.astype(np.float32)

    #########################################################

    def reset(

        self,

        seed=None,

        options=None

    ):

        super().reset(seed=seed)

        self.current_step = 0

        self.mobility.reset()

        self.carb.reset()

        self.beamformer.set_beam(
            NUM_BEAMS // 2
        )

        observation = self._get_state()

        return observation, {}

    #########################################################

    def step(self, action):

        self.current_step += 1

        #################################################
        # Apply Beam
        #################################################

        self.beamformer.set_beam(
            int(action)
        )

        #################################################
        # Move Users
        #################################################

        self.mobility.step()

        #################################################
        # Communication
        #################################################

        throughput, sinr = self._communication_metrics()

        #################################################
        # Sensing
        #################################################

        detected = self._sensing_metrics()

        #################################################
        # Latency Model
        #################################################

        latency = 1 / (1 + throughput)

        #################################################
        # Reward Information
        #################################################

        info = {

            "throughput": throughput,

            "sinr": sinr,

            "latency": latency,

            "detected_targets": detected,

            "total_targets": NUM_TARGETS,

            "tx_power": TRANSMIT_POWER_DBM,

            "beam": self.beamformer.current_beam

        }

        #################################################
        # CARB Reward
        #################################################

        reward = self.carb.compute_reward(
            info
        )

        #################################################

        terminated = (

            self.current_step

            >=

            MAX_EPISODE_STEPS

        )

        truncated = False

        #################################################

        observation = self._get_state()

        return (

            observation,

            reward,

            terminated,

            truncated,

            info

        )

    #########################################################

    def render(self):

        throughput, sinr = self._communication_metrics()

        detected = self._sensing_metrics()

        print("=" * 50)

        print(f"Step           : {self.current_step}")

        print(f"Beam           : {self.beamformer.current_beam}")

        print(f"Throughput     : {throughput:.2f} Mbps")

        print(f"SINR           : {sinr:.2f} dB")

        print(f"Detected       : {detected}/{NUM_TARGETS}")

        print("=" * 50)

    #########################################################

    def close(self):

        pass