"""
Built-in tile-based map editor.

Controls
--------
Left-drag    Place selected object
Right-drag   Erase / revert to floor

Mode keys:
  W  → wall tile
  F  → floor tile
  C  → cover object
  S  → seeker spawn  (max 2)
  H  → hider spawn   (max 3)

Ctrl+S  Save map
Ctrl+L  Load map
Esc     Quit editor (returns to caller)
"""

import json
import math
import os
import pygame

from config import (SCREEN_WIDTH, SCREEN_HEIGHT, TILE_SIZE,
                    TILE_FLOOR, TILE_WALL,
                    FLOOR_COLOR, WALL_COLOR, DARK_GRAY, COVER_COLOR,
                    WHITE, YELLOW, RED, BLUE)
from game.world  import World
from game.cover  import CoverObject


class MapEditor:

    MODES = ("wall", "floor", "cover", "seeker_spawn", "hider_spawn")

    def __init__(self, screen: pygame.Surface,
                 map_path: str = "maps/default.json"):
        self.screen   = screen
        self.map_path = map_path
        self.font     = pygame.font.SysFont(None, 22)
        self.running  = True
        self.mode     = "wall"

        self.world         = World()
        self.covers: list  = []
        self.seeker_spawns = []
        self.hider_spawns  = []

        if os.path.exists(map_path):
            self._load()
        else:
            self.world = World.create_default()

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> dict:
        clock = pygame.time.Clock()
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    self._on_key(event)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self._on_click(event)

            # Continuous paint while button held
            mb = pygame.mouse.get_pressed()
            if mb[0] or mb[2]:
                mx, my = pygame.mouse.get_pos()
                if my < SCREEN_HEIGHT - 64:
                    tx, ty = mx // TILE_SIZE, my // TILE_SIZE
                    if mb[0]:
                        self._place(tx, ty)
                    else:
                        self._erase(tx, ty)

            self._draw()
            clock.tick(60)

        return self._to_dict()

    # ── Input ─────────────────────────────────────────────────────────────────

    def _on_key(self, event: pygame.event.Event) -> None:
        ctrl = event.mod & pygame.KMOD_CTRL
        k    = event.key

        if   k == pygame.K_w and not ctrl: self.mode = "wall"
        elif k == pygame.K_f:              self.mode = "floor"
        elif k == pygame.K_c:              self.mode = "cover"
        elif k == pygame.K_s and not ctrl: self.mode = "seeker_spawn"
        elif k == pygame.K_h:              self.mode = "hider_spawn"
        elif k == pygame.K_s and ctrl:     self._save()
        elif k == pygame.K_l and ctrl:     self._load()
        elif k == pygame.K_ESCAPE:         self.running = False

    def _on_click(self, event: pygame.event.Event) -> None:
        mx, my = event.pos
        if my >= SCREEN_HEIGHT - 64:
            return
        tx, ty = mx // TILE_SIZE, my // TILE_SIZE
        if event.button == 1:
            self._place(tx, ty)
        elif event.button == 3:
            self._erase(tx, ty)

    # ── Edit operations ───────────────────────────────────────────────────────

    def _place(self, tx: int, ty: int) -> None:
        px, py = tx * TILE_SIZE, ty * TILE_SIZE
        cx, cy = px + TILE_SIZE // 2, py + TILE_SIZE // 2

        if self.mode == "wall":
            self.world.set_tile(tx, ty, TILE_WALL)
        elif self.mode == "floor":
            self.world.set_tile(tx, ty, TILE_FLOOR)
        elif self.mode == "cover":
            if not any(int(c.x) == px and int(c.y) == py
                       for c in self.covers):
                self.covers.append(CoverObject(px, py))
        elif self.mode == "seeker_spawn" and len(self.seeker_spawns) < 2:
            self.seeker_spawns.append({"x": cx, "y": cy, "angle": 45})
        elif self.mode == "hider_spawn" and len(self.hider_spawns) < 3:
            self.hider_spawns.append({"x": cx, "y": cy, "angle": 180})

    def _erase(self, tx: int, ty: int) -> None:
        px, py = tx * TILE_SIZE, ty * TILE_SIZE
        cx, cy = px + TILE_SIZE // 2, py + TILE_SIZE // 2

        if self.mode in ("wall", "floor"):
            self.world.set_tile(tx, ty, TILE_FLOOR)
        elif self.mode == "cover":
            self.covers = [c for c in self.covers
                           if not (int(c.x) == px and int(c.y) == py)]
        elif self.mode == "seeker_spawn":
            self.seeker_spawns = [
                s for s in self.seeker_spawns
                if math.dist((s["x"], s["y"]), (cx, cy)) > TILE_SIZE
            ]
        elif self.mode == "hider_spawn":
            self.hider_spawns = [
                h for h in self.hider_spawns
                if math.dist((h["x"], h["y"]), (cx, cy)) > TILE_SIZE
            ]

    # ── Drawing ───────────────────────────────────────────────────────────────

    def _draw(self) -> None:
        self.screen.fill(FLOOR_COLOR)

        # Tiles
        for tx in range(self.world.width):
            for ty in range(self.world.height):
                r = pygame.Rect(tx * TILE_SIZE, ty * TILE_SIZE,
                                TILE_SIZE, TILE_SIZE)
                if self.world.tiles[tx][ty] == TILE_WALL:
                    pygame.draw.rect(self.screen, WALL_COLOR, r)
                pygame.draw.rect(self.screen, DARK_GRAY, r, 1)

        # Covers
        for c in self.covers:
            pygame.draw.rect(self.screen, COVER_COLOR, c.rect)
            pygame.draw.rect(self.screen, (95, 72, 48), c.rect, 2)

        # Spawns
        for sp in self.seeker_spawns:
            pygame.draw.circle(self.screen, RED,  (sp["x"], sp["y"]), 10)
            pygame.draw.circle(self.screen, WHITE,(sp["x"], sp["y"]), 10, 2)
        for sp in self.hider_spawns:
            pygame.draw.circle(self.screen, BLUE, (sp["x"], sp["y"]), 10)
            pygame.draw.circle(self.screen, WHITE,(sp["x"], sp["y"]), 10, 2)

        # HUD bar
        hud = pygame.Surface((SCREEN_WIDTH, 64), pygame.SRCALPHA)
        hud.fill((10, 10, 20, 190))
        self.screen.blit(hud, (0, SCREEN_HEIGHT - 64))

        mode_labels = {"wall":"W=Wall","floor":"F=Floor","cover":"C=Cover",
                       "seeker_spawn":"S=Seeker","hider_spawn":"H=Hider"}
        row1 = "  ".join(
            f"[{v}]" if k == self.mode else v
            for k, v in mode_labels.items()
        )
        row2 = (f"Seekers: {len(self.seeker_spawns)}/2   "
                f"Hiders: {len(self.hider_spawns)}/3   "
                "Ctrl+S=Save   Ctrl+L=Load   Esc=Done")

        self.screen.blit(self.font.render(row1, True, WHITE),
                         (10, SCREEN_HEIGHT - 55))
        self.screen.blit(self.font.render(row2, True, YELLOW),
                         (10, SCREEN_HEIGHT - 33))
        pygame.display.flip()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        d = os.path.dirname(self.map_path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(self.map_path, "w") as f:
            json.dump(self._to_dict(), f, indent=2)
        print(f"[editor] saved → {self.map_path}")

    def _load(self) -> None:
        try:
            with open(self.map_path, "r") as f:
                data = json.load(f)
            self.world.width  = data["width"]
            self.world.height = data["height"]
            self.world.tiles  = data["tiles"]
            self.world._rebuild_wall_rects()
            self.covers        = [CoverObject.from_dict(c)
                                  for c in data.get("covers", [])]
            self.seeker_spawns = data.get("seeker_spawns", [])
            self.hider_spawns  = data.get("hider_spawns",  [])
            print(f"[editor] loaded ← {self.map_path}")
        except Exception as e:
            print(f"[editor] load failed: {e}")

    def _to_dict(self) -> dict:
        return {
            "width":         self.world.width,
            "height":        self.world.height,
            "tiles":         self.world.tiles,
            "covers":        [c.to_dict() for c in self.covers],
            "seeker_spawns": self.seeker_spawns,
            "hider_spawns":  self.hider_spawns,
        }
