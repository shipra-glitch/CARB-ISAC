# Stability-related utilities
"""
==========================================================

CARB-ISAC

Beam Stability Module

Author : Shipra Prashanth

==========================================================

Implements

• Angular Beam Switching Cost
• Beam Stability Score
• Beam Oscillation Detection

Output

Stability Score ∈ [0,1]

==========================================================
"""

from collections import deque
import numpy as np


class BeamStability:

    def __init__(self,
                 history_length=10,
                 total_beams=36):

        self.total_beams = total_beams

        self.history = deque(maxlen=history_length)

    # ----------------------------------------------------

    def reset(self):

        self.history.clear()

    # ----------------------------------------------------

    @staticmethod
    def circular_distance(a, b, total):

        """
        Circular beam distance

        Example

        35 -> 0

        distance = 1
        """

        diff = abs(a - b)

        return min(diff, total - diff)

    # ----------------------------------------------------

    def update(self, beam):

        self.history.append(int(beam))

    # ----------------------------------------------------

    def switching_cost(self):

        """
        Average beam switching cost

        Normalized to [0,1]
        """

        if len(self.history) < 2:

            return 0.0

        cost = 0

        for i in range(1, len(self.history)):

            cost += self.circular_distance(

                self.history[i],

                self.history[i - 1],

                self.total_beams

            )

        maximum = (

            (len(self.history) - 1)

            *

            (self.total_beams / 2)

        )

        return cost / maximum

    # ----------------------------------------------------

    def oscillation_score(self):

        """
        Detects

        A

        B

        A

        B

        behaviour
        """

        if len(self.history) < 4:

            return 0

        score = 0

        beams = list(self.history)

        for i in range(3, len(beams)):

            if (

                beams[i] == beams[i - 2]

                and

                beams[i - 1] == beams[i - 3]

            ):

                score += 1

        return score

    # ----------------------------------------------------

    def stability_score(self):

        """
        Returns

        1 = very stable

        0 = unstable
        """

        switch = self.switching_cost()

        oscillation = self.oscillation_score()

        oscillation_penalty = np.exp(

            -oscillation

        )

        stability = (

            (1 - switch)

            *

            oscillation_penalty

        )

        return float(

            np.clip(

                stability,

                0,

                1

            )

        )

    # ----------------------------------------------------

    def metrics(self):

        return {

            "switching_cost":

                self.switching_cost(),

            "oscillation":

                self.oscillation_score(),

            "stability":

                self.stability_score()

        }