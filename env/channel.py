"""
==========================================================
channel.py

CARB-ISAC

Wireless Channel Model

Implements

• Log Distance Path Loss
• Shadow Fading
• Beam Gain
• Interference
• Thermal Noise
• SINR
• Shannon Capacity

==========================================================
"""

from __future__ import annotations

import numpy as np

from config import (
    BASE_STATION,
    PATH_LOSS_EXPONENT,
    REFERENCE_DISTANCE,
    TRANSMIT_POWER_DBM,
    NOISE_POWER_DBM,
    INTERFERENCE_POWER_DBM,
    CHANNEL_BANDWIDTH,
)

from env.beamforming import Beamformer
from config import SHADOW_STD_DB


class WirelessChannel:

    def __init__(self, beamformer):

        self.beamformer = beamformer

        self.base_station = np.array(
            [
                BASE_STATION.x,
                BASE_STATION.y
            ],
            dtype=np.float32
        )

        self.shadow_std = SHADOW_STD_DB

    # ----------------------------------------------------

    @staticmethod
    def dbm_to_watt(dbm):

        return 10 ** ((dbm - 30) / 10)

    # ----------------------------------------------------

    @staticmethod
    def watt_to_dbm(watt):

        watt = max(watt, 1e-15)

        return 10 * np.log10(watt) + 30

    # ----------------------------------------------------

    def distance(self, position):

        return np.linalg.norm(
            position - self.base_station
        )

    # ----------------------------------------------------

    def path_loss(self, distance):

        """
        Log-distance path loss model.
        """

        distance = max(
            distance,
            REFERENCE_DISTANCE
        )

        shadow = np.random.normal(
            0,
            self.shadow_std
        )

        loss = (
            20
            + 10
            * PATH_LOSS_EXPONENT
            * np.log10(distance)
            + shadow
        )

        return loss

    # ----------------------------------------------------

    def received_power(

        self,

        target_position

    ):

        """
        Received signal power
        after beamforming.
        """

        distance = self.distance(
            target_position
        )

        beam_gain = self.beamformer.get_gain(

            self.base_station,

            target_position

        )

        power = (

            TRANSMIT_POWER_DBM

            + beam_gain

            - self.path_loss(distance)

        )

        return power

    # ----------------------------------------------------

    def thermal_noise(self):

        return self.dbm_to_watt(
            NOISE_POWER_DBM
        )

    # ----------------------------------------------------

    def interference(self):

        return self.dbm_to_watt(
            INTERFERENCE_POWER_DBM
        )
        # ----------------------------------------------------

    def sinr(

        self,

        target_position

    ):

        """
        Signal to Interference plus Noise Ratio

        Returns

        sinr_linear

        sinr_db
        """

        received_dbm = self.received_power(
            target_position
        )

        signal = self.dbm_to_watt(
            received_dbm
        )

        noise = self.thermal_noise()

        interference = self.interference()

        sinr_linear = signal / (
            noise + interference
        )

        sinr_db = 10 * np.log10(
            sinr_linear
        )

        return sinr_linear, sinr_db

    # ----------------------------------------------------

    def spectral_efficiency(

        self,

        target_position

    ):

        """
        Shannon Spectral Efficiency

        bits/s/Hz
        """

        sinr_linear, _ = self.sinr(
            target_position
        )

        return np.log2(
            1 + sinr_linear
        )

    # ----------------------------------------------------

    def throughput(

        self,

        target_position

    ):

        """
        Throughput

        Mbps
        """

        efficiency = self.spectral_efficiency(
            target_position
        )

        throughput = (
            CHANNEL_BANDWIDTH
            * efficiency
        )

        return throughput / 1e6

    # ----------------------------------------------------

    def communication_metrics(

        self,

        target_position

    ):

        """
        Returns all communication metrics
        for one user.
        """

        distance = self.distance(
            target_position
        )

        received_power = self.received_power(
            target_position
        )

        sinr_linear, sinr_db = self.sinr(
            target_position
        )

        efficiency = self.spectral_efficiency(
            target_position
        )

        throughput = self.throughput(
            target_position
        )

        return {

            "distance": distance,

            "received_power_dbm": received_power,

            "sinr_linear": sinr_linear,

            "sinr_db": sinr_db,

            "spectral_efficiency": efficiency,

            "throughput_mbps": throughput,

        }

    # ----------------------------------------------------

    def evaluate_users(

        self,

        user_positions

    ):

        """
        Evaluate every user
        in the environment.
        """

        metrics = []

        for user in user_positions:

            metrics.append(

                self.communication_metrics(
                    user
                )

            )

        return metrics

    # ----------------------------------------------------

    def average_throughput(

        self,

        user_positions

    ):

        values = [

            self.throughput(user)

            for user in user_positions

        ]

        return np.mean(values)

    # ----------------------------------------------------

    def average_sinr(

        self,

        user_positions

    ):

        values = [

            self.sinr(user)[1]

            for user in user_positions

        ]

        return np.mean(values)

    # ----------------------------------------------------

    def strongest_user(

        self,

        user_positions

    ):

        """
        Returns

        index

        throughput
        """

        throughputs = [

            self.throughput(user)

            for user in user_positions

        ]

        idx = np.argmax(
            throughputs
        )

        return idx, throughputs[idx]