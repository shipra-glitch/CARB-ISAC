"""
===========================================================
beamforming.py

CARB-ISAC

Implements

• Gaussian Beam Pattern
• Beam Steering
• Beam Gain
• Beam Refinement Utilities

===========================================================
"""

from __future__ import annotations

import numpy as np

from config import (
    NUM_BEAMS,
    BEAM_RESOLUTION,
    BEAMWIDTH,
    BEAM_SIGMA,
    MAX_BEAM_GAIN,
    SIDE_LOBE_GAIN,
)


class Beamformer:
    """
    Beamforming Engine
    """

    def __init__(self):

        self.current_beam = NUM_BEAMS // 2

    # -------------------------------------------------------

    def set_beam(self, beam_index: int):

        self.current_beam = beam_index % NUM_BEAMS

    # -------------------------------------------------------

    def get_beam_angle(self):

        """
        Current steering angle
        """

        return self.current_beam * BEAM_RESOLUTION

    # -------------------------------------------------------

    @staticmethod
    def calculate_target_angle(base_station, target_position):

        """
        Angle between Base Station and Target
        """

        dx = target_position[0] - base_station[0]
        dy = target_position[1] - base_station[1]

        angle = np.degrees(np.arctan2(dy, dx))

        if angle < 0:
            angle += 360

        return angle

    # -------------------------------------------------------

    @staticmethod
    def angular_error(beam_angle, target_angle):

        """
        Smallest angular difference
        """

        diff = abs(beam_angle - target_angle)

        return min(diff, 360 - diff)

    # -------------------------------------------------------

    def gaussian_gain(self, beam_angle, target_angle):

        """
        Gaussian antenna pattern

        Peak = MAX_BEAM_GAIN

        Falls smoothly with angular error.
        """

        theta = self.angular_error(
            beam_angle,
            target_angle
        )

        gain = np.exp(
            -(theta ** 2) /
            (2 * (BEAM_SIGMA ** 2))
        )

        gain_db = SIDE_LOBE_GAIN + (
            MAX_BEAM_GAIN - SIDE_LOBE_GAIN
        ) * gain

        return gain_db

    # -------------------------------------------------------

    def get_gain(
        self,
        base_station,
        target_position
    ):

        """
        Beam gain toward target.
        """

        beam_angle = self.get_beam_angle()

        target_angle = self.calculate_target_angle(
            base_station,
            target_position
        )

        return self.gaussian_gain(
            beam_angle,
            target_angle
        )

    # -------------------------------------------------------

    def candidate_beams(self):

        """
        Used later by CARB.

        Returns neighbouring beam indices.
        """

        left = (self.current_beam - 1) % NUM_BEAMS

        center = self.current_beam

        right = (self.current_beam + 1) % NUM_BEAMS

        return [left, center, right]

    # -------------------------------------------------------

    def refine_beam(
        self,
        scores
    ):

        """
        CARB Beam Refinement

        scores

        {

        beam_index : score

        }

        """

        best = max(
            scores,
            key=scores.get
        )

        self.current_beam = best

        return best