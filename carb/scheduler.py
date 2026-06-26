# Scheduling logic
"""
==========================================================

CARB-ISAC

Adaptive Reward Scheduler

==========================================================

Dynamic Reward Weight Scheduler

Instead of using fixed reward weights,
the scheduler adjusts the importance of

• Throughput
• Sensing
• Latency
• Energy

according to the current network state.

==========================================================
"""

from __future__ import annotations

import numpy as np


class AdaptiveRewardScheduler:

    """
    Adaptive reward weighting.
    """

    def __init__(self):

        self.reset()

    # -----------------------------------------------------

    def reset(self):

        self.weights = {

            "throughput": 0.45,

            "sensing": 0.35,

            "latency": 0.10,

            "energy": 0.10

        }

    # -----------------------------------------------------

    @staticmethod
    def normalize(value, minimum, maximum):

        value = np.clip(value, minimum, maximum)

        return (value - minimum) / (maximum - minimum)

    # -----------------------------------------------------

    def update(

        self,

        throughput,

        sinr,

        sensing_ratio,

        latency,

    ):

        """
        Update reward weights.

        Parameters

        throughput      Mbps

        sinr            dB

        sensing_ratio   [0,1]

        latency         seconds
        """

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

        latency_score = 1 - self.normalize(

            latency,

            0,

            1

        )

        communication_quality = (

            throughput_score +

            sinr_score

        ) / 2

        ##################################################

        if communication_quality < 0.45:

            throughput_weight = 0.55

            sensing_weight = 0.25

        elif sensing_ratio < 0.60:

            throughput_weight = 0.35

            sensing_weight = 0.45

        else:

            throughput_weight = 0.45

            sensing_weight = 0.35

        ##################################################

        latency_weight = (

            0.05 +

            0.10 * (1 - latency_score)

        )

        ##################################################

        energy_weight = (

            1 -

            throughput_weight -

            sensing_weight -

            latency_weight

        )

        energy_weight = max(

            energy_weight,

            0.05

        )

        ##################################################

        total = (

            throughput_weight +

            sensing_weight +

            latency_weight +

            energy_weight

        )

        self.weights = {

            "throughput":

                throughput_weight / total,

            "sensing":

                sensing_weight / total,

            "latency":

                latency_weight / total,

            "energy":

                energy_weight / total,

        }

        return self.weights

    # -----------------------------------------------------

    def get_weights(self):

        return self.weights.copy()