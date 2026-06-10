import pygame
from config import TILE_SIZE


class CoverObject:
    """
    Pushable rectangular box that blocks both movement and line-of-sight.
    """

    def __init__(self, x: float, y: float,
                 width: int = TILE_SIZE, height: int = TILE_SIZE):
        self.x      = float(x)
        self.y      = float(y)
        self.width  = width
        self.height = height

    @property
    def rect(self) -> pygame.Rect:
        return pygame.Rect(int(self.x), int(self.y), self.width, self.height)

    def push(self, dx: float, dy: float,
             world, all_covers: list) -> bool:
        """
        Attempt to move this cover by (dx, dy).
        Returns True if movement succeeded, False if blocked.
        """
        new_x = self.x + dx
        new_y = self.y + dy
        test  = pygame.Rect(int(new_x), int(new_y), self.width, self.height)

        for r in world.wall_rects:
            if test.colliderect(r):
                return False
        for other in all_covers:
            if other is not self and test.colliderect(other.rect):
                return False

        self.x = new_x
        self.y = new_y
        return True

    # ── Serialisation ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y,
                "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, d: dict) -> "CoverObject":
        return cls(d["x"], d["y"],
                   d.get("width", TILE_SIZE), d.get("height", TILE_SIZE))
