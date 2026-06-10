"""
Scripted seeker AI.

State machine: patrol ↔ chase
- patrol: sweep at random angles, always moving forward
- chase:  turn toward the nearest visible hider and close the gap
After losing sight, keep heading toward the last known position briefly.
"""

import math
import random
from config import (ACTION_NOTHING, ACTION_TURN_LEFT, ACTION_TURN_RIGHT,
                    ACTION_MOVE_FORWARD)
from game.vision import can_detect


class BaselineSeeker:

    def __init__(self, idx: int):
        self.idx            = idx
        self.state          = "patrol"
        self.patrol_angle   = random.uniform(0, 360)
        self.turn_countdown = random.randint(60, 180)
        self.last_known     = None   # last seen position of a hider
        self.chase_cooldown = 0      # steps to keep heading to last known

    def get_action(self, seeker, hiders: list,
                   world, cover_rects: list) -> int:
        visible = [
            (i, h) for i, h in enumerate(hiders)
            if not h.is_caught
            if can_detect(seeker, h.pos, seeker.fov, seeker.vision_range,
                          world.wall_rects, cover_rects)
        ]

        if visible:
            self.state = "chase"
            _, target  = min(visible,
                             key=lambda x: math.dist(seeker.pos, x[1].pos))
            self.last_known     = target.pos
            self.chase_cooldown = 90
            return self._steer_toward(seeker, target.pos)

        if self.state == "chase":
            if self.chase_cooldown > 0:
                self.chase_cooldown -= 1
                if self.last_known:
                    return self._steer_toward(seeker, self.last_known)
            self.state = "patrol"

        return self._patrol(seeker)

    def _steer_toward(self, seeker, target_pos: tuple) -> int:
        dx = target_pos[0] - seeker.x
        dy = target_pos[1] - seeker.y
        desired = math.degrees(math.atan2(dy, dx)) % 360
        diff    = (desired - seeker.angle + 360) % 360
        if diff > 180:
            diff -= 360
        if abs(diff) > seeker.turn_speed:
            return ACTION_TURN_RIGHT if diff > 0 else ACTION_TURN_LEFT
        return ACTION_MOVE_FORWARD

    def _patrol(self, seeker) -> int:
        self.turn_countdown -= 1
        if self.turn_countdown <= 0:
            self.turn_countdown = random.randint(60, 180)
            self.patrol_angle   = random.uniform(0, 360)

        diff = (self.patrol_angle - seeker.angle + 360) % 360
        if diff > 180:
            diff -= 360
        if abs(diff) > seeker.turn_speed:
            return ACTION_TURN_RIGHT if diff > 0 else ACTION_TURN_LEFT
        return ACTION_MOVE_FORWARD
