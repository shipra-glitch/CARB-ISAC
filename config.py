"""
==========================================================
CARB-ISAC

Global Configuration File

Author : Shipra Prashanth
Project : Confidence Adaptive Reinforcement Beamforming
==========================================================
"""

from dataclasses import dataclass
import numpy as np



# ==========================================================
# RANDOMNESS
# ==========================================================

SEED = 42

np.random.seed(SEED)



# ==========================================================
# SIMULATION AREA
# ==========================================================

AREA_WIDTH = 100.0      # meters
AREA_HEIGHT = 100.0     # meters

BASE_STATION_X = AREA_WIDTH / 2
BASE_STATION_Y = AREA_HEIGHT / 2



# ==========================================================
# SIMULATION SETTINGS
# ==========================================================

TIME_STEP = 1.0                 # seconds

MAX_EPISODE_STEPS = 300

NUM_USERS = 10

NUM_TARGETS = 4



# ==========================================================
# MOBILITY
# ==========================================================

MIN_SPEED = 0.3                 # m/s

MAX_SPEED = 1.8                 # m/s

MAX_TURN_RATE = np.deg2rad(8)



# ==========================================================
# WIRELESS PARAMETERS
# ==========================================================

CARRIER_FREQUENCY = 28e9        # 28 GHz mmWave

LIGHT_SPEED = 3e8

WAVELENGTH = LIGHT_SPEED / CARRIER_FREQUENCY

TRANSMIT_POWER_DBM = 30

NOISE_POWER_DBM = -90

INTERFERENCE_POWER_DBM = -100

CHANNEL_BANDWIDTH = 20e6        # 20 MHz

PATH_LOSS_EXPONENT = 2.1

REFERENCE_DISTANCE = 1.0

SHADOW_STD_DB = 2.0

MIN_RECEIVER_POWER_DBM = -120

MAX_RECEIVER_POWER_DBM = -20



# ==========================================================
# BEAMFORMING
# ==========================================================

NUM_BEAMS = 36

BEAM_RESOLUTION = 360 / NUM_BEAMS

BEAMWIDTH = 12.0                # degrees

MAX_BEAM_GAIN = 18.0            # dBi

SIDE_LOBE_GAIN = -5.0           # dBi



# Gaussian Beam Pattern

BEAM_SIGMA = BEAMWIDTH / 2.355



# ==========================================================
# SENSING
# ==========================================================

MAX_SENSING_DISTANCE = 70.0

SENSING_THRESHOLD = 0.60



# ==========================================================
# REWARD PARAMETERS
# ==========================================================

THROUGHPUT_WEIGHT = 0.45

SENSING_WEIGHT = 0.35

LATENCY_WEIGHT = 0.10

ENERGY_WEIGHT = 0.10

SWITCHING_COST_WEIGHT = 0.05



# ==========================================================
# CARB PARAMETERS
# ==========================================================

CONFIDENCE_THRESHOLD = 0.75

CONFIDENCE_WINDOW = 5

BEAM_REFINEMENT_WINDOW = 1

MAX_BEAM_SWITCH = 3



# ==========================================================
# PPO PARAMETERS
# ==========================================================

LEARNING_RATE = 3e-4

TOTAL_TIMESTEPS = 150000

GAMMA = 0.99

GAE_LAMBDA = 0.95

CLIP_RANGE = 0.2

ENTROPY_COEF = 0.01

VALUE_FUNCTION_COEF = 0.5



# ==========================================================
# LOGGING
# ==========================================================

SAVE_MODEL_PATH = "models/"

RESULTS_PATH = "results/"

LOG_PATH = "results/logs/"

FIGURE_PATH = "results/figures/"



# ==========================================================
# DATACLASSES
# ==========================================================

@dataclass
class BaseStation:

    x: float = BASE_STATION_X

    y: float = BASE_STATION_Y

    transmit_power: float = TRANSMIT_POWER_DBM


BASE_STATION = BaseStation()