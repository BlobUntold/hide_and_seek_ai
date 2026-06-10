"""
Scripted hider AI.

State machine: seek_cover ↔ evade
- seek_cover: move toward the nearest cover object and settle behind it
- evade:      flee directly away from the closest seeker
"""

import math
import random
from config import (ACTION_NOTHING, ACTION_TURN_LEFT, ACTION_TURN_RIGHT,
                    ACTION_MOVE_FORWARD, AGENT_RADIUS)


class BaselineHider:

    THREAT_RADIUS  = 220   # pixels: distance at which a hider starts fleeing
    SETTLED_RADIUS = 40    # pixels: how close to cover centre before stopping

    def __init__(self, idx: int):
        self.idx           = idx
        self.state         = "seek_cover"
        self.wander_angle  = random.uniform(0, 360)
        self.wander_cd     = random.randint(90, 240)
        self.cover_target  = None

    def get_action(self, hider, seekers: list,
                   covers: list, world) -> int:
        # Nearest seeker distance
        if seekers:
            nearest_seeker, dist = min(
                ((s, math.dist(hider.pos, s.pos)) for s in seekers),
                key=lambda x: x[1])
        else:
            nearest_seeker, dist = None, float("inf")

        if hider.is_caught or (nearest_seeker and dist < self.THREAT_RADIUS):
            self.state = "evade"
        else:
            self.state = "seek_cover"

        if self.state == "evade" and nearest_seeker:
            return self._flee(hider, nearest_seeker)
        return self._seek_cover(hider, covers)

    def _flee(self, hider, threat) -> int:
        dx = hider.x - threat.x
        dy = hider.y - threat.y
        flee_angle = math.degrees(math.atan2(dy, dx)) % 360
        return self._steer_toward(hider, flee_angle)

    def _seek_cover(self, hider, covers: list) -> int:
        if not covers:
            return self._wander(hider)

        # Pick closest cover (cache so we don't oscillate)
        if self.cover_target is None or self.cover_target not in covers:
            self.cover_target = min(
                covers,
                key=lambda c: math.dist(hider.pos,
                                        (c.x + c.width * 0.5,
                                         c.y + c.height * 0.5)))

        cx = self.cover_target.x + self.cover_target.width  * 0.5
        cy = self.cover_target.y + self.cover_target.height * 0.5

        if math.dist(hider.pos, (cx, cy)) < self.SETTLED_RADIUS:
            # Settled — occasionally switch to a different cover
            self.cover_target = None
            return self._wander(hider)

        dx = cx - hider.x
        dy = cy - hider.y
        desired = math.degrees(math.atan2(dy, dx)) % 360
        return self._steer_toward(hider, desired)

    def _wander(self, hider) -> int:
        self.wander_cd -= 1
        if self.wander_cd <= 0:
            self.wander_cd    = random.randint(90, 240)
            self.wander_angle = random.uniform(0, 360)
        return self._steer_toward(hider, self.wander_angle)

    def _steer_toward(self, hider, target_angle: float) -> int:
        diff = (target_angle - hider.angle + 360) % 360
        if diff > 180:
            diff -= 360
        if abs(diff) > hider.turn_speed:
            return ACTION_TURN_RIGHT if diff > 0 else ACTION_TURN_LEFT
        return ACTION_MOVE_FORWARD
