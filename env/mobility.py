"""
==========================================================
mobility.py

Mobility Engine for CARB-ISAC

Implements

• Constant Velocity Mobility
• Smooth Heading Updates
• Boundary Reflection
• User Mobility
• Sensing Target Mobility

==========================================================
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import (
    AREA_WIDTH,
    AREA_HEIGHT,
    MIN_SPEED,
    MAX_SPEED,
    MAX_TURN_RATE,
    TIME_STEP,
    NUM_USERS,
    NUM_TARGETS,
)


# ==========================================================
# MOBILE NODE
# ==========================================================

@dataclass
class MobileNode:

    node_id: int
    x: float
    y: float
    speed: float
    heading: float

    def __post_init__(self):

        self.update_velocity()

    def update_velocity(self):

        self.vx = self.speed * np.cos(self.heading)
        self.vy = self.speed * np.sin(self.heading)

    def move(self):

        """
        Constant velocity model
        """

        # Small heading variation

        self.heading += np.random.uniform(
            -MAX_TURN_RATE,
            MAX_TURN_RATE
        )

        self.update_velocity()

        # Position update

        self.x += self.vx * TIME_STEP
        self.y += self.vy * TIME_STEP

        # Reflect at boundaries

        if self.x <= 0:

            self.x = 0
            self.heading = np.pi - self.heading

        elif self.x >= AREA_WIDTH:

            self.x = AREA_WIDTH
            self.heading = np.pi - self.heading

        if self.y <= 0:

            self.y = 0
            self.heading = -self.heading

        elif self.y >= AREA_HEIGHT:

            self.y = AREA_HEIGHT
            self.heading = -self.heading

        self.heading %= 2 * np.pi

        self.update_velocity()

    @property
    def position(self):

        return np.array(
            [self.x, self.y],
            dtype=np.float32
        )

    @property
    def velocity(self):

        return np.array(
            [self.vx, self.vy],
            dtype=np.float32
        )


# ==========================================================
# USER
# ==========================================================

class User(MobileNode):

    pass


# ==========================================================
# TARGET
# ==========================================================

class Target(MobileNode):

    pass


# ==========================================================
# MOBILITY ENGINE
# ==========================================================

class MobilityEngine:

    """
    Controls all moving objects
    """

    def __init__(self):

        self.users = self._generate_users()

        self.targets = self._generate_targets()

    # ------------------------------------------------------

    def _random_node(self, node_class, idx):

        return node_class(

            node_id=idx,

            x=np.random.uniform(0, AREA_WIDTH),

            y=np.random.uniform(0, AREA_HEIGHT),

            speed=np.random.uniform(
                MIN_SPEED,
                MAX_SPEED
            ),

            heading=np.random.uniform(
                0,
                2 * np.pi
            ),
        )

    # ------------------------------------------------------

    def _generate_users(self):

        return [

            self._random_node(User, i)

            for i in range(NUM_USERS)

        ]

    # ------------------------------------------------------

    def _generate_targets(self):

        return [

            self._random_node(Target, i)

            for i in range(NUM_TARGETS)

        ]

    # ------------------------------------------------------

    def reset(self):

        self.users = self._generate_users()

        self.targets = self._generate_targets()

    # ------------------------------------------------------

    def step(self):

        """
        Advance one simulation step
        """

        for user in self.users:

            user.move()

        for target in self.targets:

            target.move()

    # ------------------------------------------------------

    def user_positions(self):

        return np.array(

            [u.position for u in self.users],

            dtype=np.float32

        )

    # ------------------------------------------------------

    def target_positions(self):

        return np.array(

            [t.position for t in self.targets],

            dtype=np.float32

        )

    # ------------------------------------------------------

    def user_velocities(self):

        return np.array(

            [u.velocity for u in self.users],

            dtype=np.float32

        )

    # ------------------------------------------------------

    def target_velocities(self):

        return np.array(

            [t.velocity for t in self.targets],

            dtype=np.float32

        )

    # ------------------------------------------------------

    def get_state(self):

        """
        Returns complete mobility state.
        """

        return {

            "users": self.user_positions(),

            "targets": self.target_positions(),

            "user_velocity": self.user_velocities(),

            "target_velocity": self.target_velocities()

        }