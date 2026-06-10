import json
import os
import pygame
from config import TILE_SIZE, TILE_FLOOR, TILE_WALL, MAP_WIDTH, MAP_HEIGHT


class World:
    """Tile-based map. x=column, y=row, origin top-left."""

    def __init__(self):
        self.width  = MAP_WIDTH
        self.height = MAP_HEIGHT
        # tiles[col][row]
        self.tiles  = [[TILE_FLOOR] * self.height for _ in range(self.width)]
        self._wall_rects: list[pygame.Rect] = []

    # ── Tile access ─────────────────────────────────────────────────────────────

    def get_tile(self, tx: int, ty: int) -> int:
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return self.tiles[tx][ty]
        return TILE_WALL   # out-of-bounds counts as solid

    def set_tile(self, tx: int, ty: int, tile_type: int) -> None:
        if 0 <= tx < self.width and 0 <= ty < self.height:
            self.tiles[tx][ty] = tile_type
            self._rebuild_wall_rects()

    def get_tile_at_pixel(self, px: float, py: float) -> int:
        return self.get_tile(int(px // TILE_SIZE), int(py // TILE_SIZE))

    def is_solid_at(self, px: float, py: float) -> bool:
        return self.get_tile_at_pixel(px, py) == TILE_WALL

    # ── Wall rect cache (used for collision + vision) ────────────────────────────

    def _rebuild_wall_rects(self) -> None:
        self._wall_rects = [
            pygame.Rect(tx * TILE_SIZE, ty * TILE_SIZE, TILE_SIZE, TILE_SIZE)
            for tx in range(self.width)
            for ty in range(self.height)
            if self.tiles[tx][ty] == TILE_WALL
        ]

    @property
    def wall_rects(self) -> list[pygame.Rect]:
        return self._wall_rects

    # ── Serialisation ─────────────────────────────────────────────────────────────

    def save(self, filepath: str) -> None:
        dir_name = os.path.dirname(filepath)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump({"width": self.width, "height": self.height,
                       "tiles": self.tiles}, f, indent=2)

    def load(self, filepath: str) -> None:
        with open(filepath, "r") as f:
            data = json.load(f)
        self.width  = data["width"]
        self.height = data["height"]
        self.tiles  = data["tiles"]
        self._rebuild_wall_rects()

    # ── Factory ──────────────────────────────────────────────────────────────────

    @classmethod
    def create_default(cls) -> "World":
        w = cls()
        # Border walls
        for tx in range(w.width):
            w.tiles[tx][0]          = TILE_WALL
            w.tiles[tx][w.height-1] = TILE_WALL
        for ty in range(w.height):
            w.tiles[0][ty]         = TILE_WALL
            w.tiles[w.width-1][ty] = TILE_WALL

        # Horizontal corridor wall with gap
        for ty in range(2, 9):
            w.tiles[10][ty] = TILE_WALL
        for ty in range(11, 18):
            w.tiles[14][ty] = TILE_WALL

        # Small alcoves
        for tx in range(4, 9):
            w.tiles[tx][10] = TILE_WALL
        for tx in range(17, 22):
            w.tiles[tx][9]  = TILE_WALL

        w._rebuild_wall_rects()
        return w
