import math
import pygame
from config import (AGENT_RADIUS, AGENT_SPEED, AGENT_TURN_SPEED,
                    ACTION_NOTHING, ACTION_TURN_LEFT, ACTION_TURN_RIGHT,
                    ACTION_MOVE_FORWARD, ACTION_MOVE_BACKWARD)


class Agent:
    """
    Base agent: circular body, discrete actions, axis-split collision.
    Subclasses add team-specific fields (fov, vision_range, color, …).
    """

    def __init__(self, x: float, y: float, angle: float = 0.0):
        self.x      = float(x)
        self.y      = float(y)
        self.angle  = float(angle) % 360.0   # degrees; 0 = right
        self.radius = AGENT_RADIUS
        self.speed  = AGENT_SPEED
        self.turn_speed = AGENT_TURN_SPEED

    @property
    def pos(self) -> tuple:
        return (self.x, self.y)

    # ── Actions ──────────────────────────────────────────────────────────────

    def apply_action(self, action: int, world, covers: list) -> None:
        if action == ACTION_TURN_LEFT:
            self.angle = (self.angle - self.turn_speed) % 360.0
        elif action == ACTION_TURN_RIGHT:
            self.angle = (self.angle + self.turn_speed) % 360.0
        elif action == ACTION_MOVE_FORWARD:
            self._move(1.0, world, covers)
        elif action == ACTION_MOVE_BACKWARD:
            self._move(-0.5, world, covers)

    def _move(self, direction: float, world, covers: list) -> None:
        rad = math.radians(self.angle)
        dx  = math.cos(rad) * self.speed * direction
        dy  = math.sin(rad) * self.speed * direction

        # Axis-split so agents slide along walls
        if not self._wall_blocked(self.x + dx, self.y, world):
            if self._cover_clear(self.x + dx, self.y, dx, 0.0, covers, world):
                self.x += dx

        if not self._wall_blocked(self.x, self.y + dy, world):
            if self._cover_clear(self.x, self.y + dy, 0.0, dy, covers, world):
                self.y += dy

    def _wall_blocked(self, x: float, y: float, world) -> bool:
        r = pygame.Rect(x - self.radius, y - self.radius,
                        self.radius * 2, self.radius * 2)
        return any(r.colliderect(wr) for wr in world.wall_rects)

    def _cover_clear(self, x: float, y: float,
                     dx: float, dy: float,
                     covers: list, world) -> bool:
        """
        Returns True if position is clear of covers.
        Tries to push a blocking cover; blocks the agent if push fails.
        """
        r = pygame.Rect(x - self.radius, y - self.radius,
                        self.radius * 2, self.radius * 2)
        for cover in covers:
            if r.colliderect(cover.rect):
                moved = cover.push(dx, dy, world, covers)
                return moved   # blocked if cover couldn't move
        return True

    def get_rect(self) -> pygame.Rect:
        return pygame.Rect(self.x - self.radius, self.y - self.radius,
                           self.radius * 2, self.radius * 2)
