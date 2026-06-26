# Confidence estimation module
"""
==========================================================

CARB-ISAC

Confidence Estimator

Author : Shipra

==========================================================

Computes confidence in the beam selected by PPO.

Confidence is based on

1. SINR

2. Throughput Stability

3. Beam Stability

Output

confidence ∈ [0,1]

==========================================================
"""

from collections import deque

import numpy as np


class ConfidenceEstimator:

    def __init__(

        self,

        history_length=10

    ):

        self.sinr_history = deque(

            maxlen=history_length

        )

        self.throughput_history = deque(

            maxlen=history_length

        )

        self.beam_history = deque(

            maxlen=history_length

        )

    # -----------------------------------------------------

    @staticmethod
    def normalize(

        value,

        minimum,

        maximum

    ):

        value = np.clip(

            value,

            minimum,

            maximum

        )

        return (

            value - minimum

        ) / (

            maximum - minimum

        )

    # -----------------------------------------------------

    def beam_stability(self):

        """
        Returns

        1

        perfectly stable

        0

        unstable
        """

        if len(self.beam_history) < 2:

            return 1.0

        switches = np.sum(

            np.diff(

                np.array(

                    self.beam_history

                )

            ) != 0

        )

        stability = 1 - (

            switches /

            (len(self.beam_history) - 1)

        )

        return stability

    # -----------------------------------------------------

    def throughput_stability(self):

        if len(

            self.throughput_history

        ) < 2:

            return 1.0

        std = np.std(

            self.throughput_history

        )

        mean = np.mean(

            self.throughput_history

        )

        if mean == 0:

            return 0

        coefficient = std / mean

        return np.exp(

            -coefficient

        )

    # -----------------------------------------------------

    def average_sinr(self):

        if len(

            self.sinr_history

        ) == 0:

            return 0

        return np.mean(

            self.sinr_history

        )

    # -----------------------------------------------------

    def update(

        self,

        sinr,

        throughput,

        beam

    ):

        self.sinr_history.append(

            sinr

        )

        self.throughput_history.append(

            throughput

        )

        self.beam_history.append(

            beam

        )

    # -----------------------------------------------------

    def confidence(self):

        """
        Final confidence score

        0 to 1
        """

        sinr_score = self.normalize(

            self.average_sinr(),

            -20,

            40

        )

        throughput_score = self.throughput_stability()

        beam_score = self.beam_stability()

        confidence = (

            0.45 * sinr_score +

            0.35 * throughput_score +

            0.20 * beam_score

        )

        return float(

            np.clip(

                confidence,

                0,

                1

            )

        )

    # -----------------------------------------------------

    def reset(self):

        self.sinr_history.clear()

        self.throughput_history.clear()

        self.beam_history.clear()