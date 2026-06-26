# CARB main module
"""
==========================================================

CARB

Confidence Adaptive Reinforcement Beamforming

Main Algorithm

==========================================================
"""

from __future__ import annotations

import numpy as np

from carb.confidence import ConfidenceEstimator
from carb.scheduler import AdaptiveRewardScheduler
from carb.stability import BeamStability


class CARB:

    """
    CARB Framework

    PPO proposes an action.

    CARB evaluates the quality of that action
    before computing the reward.

    Pipeline

    Environment Metrics
            ↓
    Confidence Estimation
            ↓
    Dynamic Reward Scheduling
            ↓
    Beam Stability Evaluation
            ↓
    Final Reward
    """

    def __init__(self):

        self.confidence = ConfidenceEstimator()

        self.scheduler = AdaptiveRewardScheduler()

        self.stability = BeamStability()

    # -----------------------------------------------------

    @staticmethod
    def normalize(value, minimum, maximum):

        value = np.clip(value, minimum, maximum)

        return (value - minimum) / (maximum - minimum)

    # -----------------------------------------------------

    def communication_score(

        self,

        throughput,

        sinr

    ):

        throughput_score = self.normalize(

            throughput,

            0,

            150

        )

        sinr_score = self.normalize(

            sinr,

            -20,

            40

        )

        return (

            throughput_score +

            sinr_score

        ) / 2

    # -----------------------------------------------------

    def sensing_score(

        self,

        detected,

        total

    ):

        if total == 0:

            return 0

        return detected / total

    # -----------------------------------------------------

    def latency_penalty(

        self,

        latency

    ):

        return self.normalize(

            latency,

            0,

            1

        )

    # -----------------------------------------------------

    def energy_penalty(

        self,

        tx_power

    ):

        return self.normalize(

            tx_power,

            0,

            30

        )

    # -----------------------------------------------------

    def compute_reward(

        self,

        info

    ):

        throughput = info["throughput"]

        sinr = info["sinr"]

        latency = info["latency"]

        tx_power = info["tx_power"]

        detected = info["detected_targets"]

        total = info["total_targets"]

        beam = info["beam"]

        ##################################################
        # Update Modules
        ##################################################

        self.confidence.update(

            sinr,

            throughput,

            beam

        )

        self.stability.update(

            beam

        )

        ##################################################
        # Scores
        ##################################################

        communication = self.communication_score(

            throughput,

            sinr

        )

        sensing = self.sensing_score(

            detected,

            total

        )

        latency = self.latency_penalty(

            latency

        )

        energy = self.energy_penalty(

            tx_power

        )

        ##################################################
        # Confidence
        ##################################################

        confidence = self.confidence.confidence()

        ##################################################
        # Dynamic Scheduler
        ##################################################

        weights = self.scheduler.update(

            throughput,

            sinr,

            sensing,

            latency

        )

        ##################################################
        # Stability
        ##################################################

        stability = self.stability.stability_score()

        ##################################################
        # Multi-objective reward
        ##################################################

        reward = (

            weights["throughput"]

            * communication

            +

            weights["sensing"]

            * sensing

            -

            weights["latency"]

            * latency

            -

            weights["energy"]

            * energy

        )

        ##################################################
        # CARB Enhancement
        ##################################################

        reward = (

            reward

            *

            confidence

            *

            stability

        )

        return float(reward)

    # -----------------------------------------------------

    def metrics(self):

        return {

            "confidence":

                self.confidence.confidence(),

            "weights":

                self.scheduler.get_weights(),

            "stability":

                self.stability.metrics()

        }

    # -----------------------------------------------------

    def reset(self):

        self.confidence.reset()

        self.scheduler.reset()

        self.stability.reset()