"""
Core simulation environment.

reset() → observations
step(seeker_actions, hider_actions) → observations, rewards, done, info

Actions are lists of ints (one per agent), using the ACTION_* constants.
"""

import json
import random
import pygame

from game.world  import World
from game.seeker import Seeker
from game.hider  import Hider
from game.cover  import CoverObject
from game.vision import can_detect, get_vision_cone_points
from config import (SCREEN_WIDTH, SCREEN_HEIGHT, TILE_SIZE,
                    EPISODE_TIMEOUT, START_GRACE_STEPS, ACTION_NOTHING,
                    RANDOM_INTERNAL_WALL_TILES, NUM_SEEKERS, NUM_HIDERS)


class HideAndSeekEnv:

    NUM_SEEKERS = NUM_SEEKERS
    NUM_HIDERS  = NUM_HIDERS

    def __init__(self, map_path: str = None):
        self.map_path = map_path
        self.world: World        = None
        self.seekers: list       = []
        self.hiders:  list       = []
        self.covers:  list       = []
        self.step_count          = 0
        self.episode_done        = False
        self.winner              = None   # 'seekers' | 'hiders'
        self.caught_hider_ids: set[int] = set()
        self.newly_caught_ids: set[int] = set()
        self.metrics             = {"episode": 0, "steps": 0,
                        "total_detections": 0,
                        "total_caught": 0}
        self.reset()

    # ── Public API ───────────────────────────────────────────────────────────

    def reset(self) -> dict:
        self.step_count   = 0
        self.episode_done = False
        self.winner       = None
        self.caught_hider_ids = set()
        self.newly_caught_ids = set()
        self.metrics["episode"] += 1

        if self.map_path:
            try:
                self._load_map(self.map_path)
                return self._get_observations()
            except Exception:
                pass
        self._build_default_scene()
        return self._get_observations()

    def step(self, seeker_actions: list, hider_actions: list) -> tuple:
        if self.episode_done:
            return (self._get_observations(), self._get_rewards(),
                    True, self._get_info())

        self.step_count += 1
        in_grace = self.step_count <= START_GRACE_STEPS

        # Apply actions
        if not in_grace:
            for i, seeker in enumerate(self.seekers):
                a = seeker_actions[i] if i < len(seeker_actions) else ACTION_NOTHING
                seeker.apply_action(a, self.world, self.covers)

        for i, hider in enumerate(self.hiders):
            if not hider.is_caught:
                a = hider_actions[i] if i < len(hider_actions) else ACTION_NOTHING
                hider.apply_action(a, self.world, self.covers)

        self._update_detections()
        self._check_done()
        self.metrics["steps"] = self.step_count

        return (self._get_observations(), self._get_rewards(),
                self.episode_done, self._get_info())

    # ── Detection ─────────────────────────────────────────────────────────────

    def _update_detections(self) -> None:
        cover_rects = self.get_cover_rects()
        self.newly_caught_ids = set()

        if self.step_count <= START_GRACE_STEPS:
            for seeker in self.seekers:
                seeker.detected_hiders = set()
            self.metrics["total_detections"] = 0
            return

        for seeker in self.seekers:
            seeker.detected_hiders = set()
            for i, hider in enumerate(self.hiders):
                if i in self.caught_hider_ids:
                    continue
                if can_detect(seeker, hider.pos,
                              seeker.fov, seeker.vision_range,
                              self.world.wall_rects, cover_rects):
                    seeker.detected_hiders.add(i)
                    if i not in self.caught_hider_ids:
                        self.caught_hider_ids.add(i)
                        self.newly_caught_ids.add(i)
                    hider.is_caught = True

        self.metrics["total_detections"] = sum(
            1 for h in self.hiders if h.is_caught)
        self.metrics["total_caught"] = len(self.caught_hider_ids)

    def _check_done(self) -> None:
        if len(self.caught_hider_ids) == len(self.hiders):
            self.episode_done = True
            self.winner = "seekers"
        elif self.step_count >= EPISODE_TIMEOUT:
            self.episode_done = True
            self.winner = "hiders"

    # ── Observations ──────────────────────────────────────────────────────────

    def _get_observations(self) -> dict:
        cover_rects = self.get_cover_rects()
        return {
            "seekers": [self._agent_obs(s, self.hiders, cover_rects)
                        for s in self.seekers],
            "hiders":  [self._agent_obs(h, self.seekers, cover_rects)
                        for h in self.hiders],
        }

    def _agent_obs(self, agent, opponents: list, cover_rects: list) -> list:
        import math
        active_opponents = [opp for opp in opponents
                            if not getattr(opp, "is_caught", False)]
        obs = [
            agent.x / SCREEN_WIDTH,
            agent.y / SCREEN_HEIGHT,
            math.cos(math.radians(agent.angle)),
            math.sin(math.radians(agent.angle)),
        ]
        # Up to 3 opponents: (rel_x, rel_y, visible)
        for i in range(3):
            if i < len(active_opponents):
                opp = active_opponents[i]
                vis = float(can_detect(agent, opp.pos,
                                       agent.fov, agent.vision_range,
                                       self.world.wall_rects, cover_rects))
                obs += [(opp.x - agent.x) / SCREEN_WIDTH,
                        (opp.y - agent.y) / SCREEN_HEIGHT,
                        vis]
            else:
                obs += [0.0, 0.0, 0.0]
        # Up to 5 covers: relative centre
        for i in range(5):
            if i < len(self.covers):
                c = self.covers[i]
                obs += [(c.x + c.width  * 0.5 - agent.x) / SCREEN_WIDTH,
                        (c.y + c.height * 0.5 - agent.y) / SCREEN_HEIGHT]
            else:
                obs += [0.0, 0.0]
        return obs   # length = 4 + 9 + 10 = 23

    # ── Rewards ────────────────────────────────────────────────────────────────

    def _get_rewards(self) -> dict:
        seeker_rewards = []
        for seeker in self.seekers:
            r  = len(self.newly_caught_ids) * 3.0
            r += len(seeker.detected_hiders) * 0.1
            if self.episode_done:
                r += 10.0 if self.winner == "seekers" else -5.0
            seeker_rewards.append(r)

        hider_rewards = []
        for i, hider in enumerate(self.hiders):
            r  = 0.02                                 # small survival reward
            r -= 2.0 if i in self.newly_caught_ids else 0.0
            if self.episode_done:
                r += 10.0 if self.winner == "hiders" else -5.0
            hider_rewards.append(r)

        return {"seekers": seeker_rewards, "hiders": hider_rewards}

    def _get_info(self) -> dict:
        return {
            "step":           self.step_count,
            "winner":         self.winner,
            "caught":         len(self.caught_hider_ids),
            "time_remaining": max(0, EPISODE_TIMEOUT - self.step_count),
            "hide_phase_remaining": max(0, START_GRACE_STEPS - self.step_count),
        }

    # ── Helpers for renderer ──────────────────────────────────────────────────

    def get_cover_rects(self) -> list:
        return [c.rect for c in self.covers]

    def get_vision_cones(self) -> list:
        """Returns list of (type_str, polygon_pts, detected_set) for rendering."""
        cr = self.get_cover_rects()
        cones = []
        for seeker in self.seekers:
            pts = get_vision_cone_points(
                seeker.x, seeker.y, seeker.angle,
                seeker.fov, seeker.vision_range,
                self.world.wall_rects, cr)
            cones.append(("seeker", pts, seeker.detected_hiders))
        for hider in self.hiders:
            if hider.is_caught:
                continue
            pts = get_vision_cone_points(
                hider.x, hider.y, hider.angle,
                hider.fov, hider.vision_range,
                self.world.wall_rects, cr)
            cones.append(("hider", pts, set()))
        return cones

    # ── Scene builders ────────────────────────────────────────────────────────

    def _build_default_scene(self) -> None:
        rng = random.Random()
        self.world = World()

        # Border walls
        for tx in range(self.world.width):
            self.world.tiles[tx][0] = 1
            self.world.tiles[tx][self.world.height - 1] = 1
        for ty in range(self.world.height):
            self.world.tiles[0][ty] = 1
            self.world.tiles[self.world.width - 1][ty] = 1

        # Random internal wall segments with a hard cap on total interior walls.
        interior_walls = set()
        for _ in range(80):
            if len(interior_walls) >= RANDOM_INTERNAL_WALL_TILES:
                break
            horizontal = rng.random() < 0.5
            length = rng.randint(2, 6)
            if horizontal:
                tx = rng.randint(2, self.world.width - length - 2)
                ty = rng.randint(2, self.world.height - 3)
                for k in range(length):
                    if len(interior_walls) >= RANDOM_INTERNAL_WALL_TILES:
                        break
                    px, py = tx + k, ty
                    if self.world.tiles[px][py] == 1:
                        continue
                    self.world.tiles[px][py] = 1
                    interior_walls.add((px, py))
            else:
                tx = rng.randint(2, self.world.width - 3)
                ty = rng.randint(2, self.world.height - length - 2)
                for k in range(length):
                    if len(interior_walls) >= RANDOM_INTERNAL_WALL_TILES:
                        break
                    px, py = tx, ty + k
                    if self.world.tiles[px][py] == 1:
                        continue
                    self.world.tiles[px][py] = 1
                    interior_walls.add((px, py))

        self.world._rebuild_wall_rects()

        # Place random covers on walkable tiles
        blocked_tiles = set()
        self.covers = []
        for _ in range(8):
            tx, ty = self._random_free_tile(rng, blocked_tiles)
            blocked_tiles.add((tx, ty))
            self.covers.append(CoverObject(tx * TILE_SIZE, ty * TILE_SIZE))

        spawn_tiles = self._pick_spawn_tiles(rng, blocked_tiles,
                                             total=self.NUM_SEEKERS + self.NUM_HIDERS,
                                             min_manhattan=6)
        while len(spawn_tiles) < self.NUM_SEEKERS + self.NUM_HIDERS:
            spawn_tiles.append(self._random_free_tile(rng, blocked_tiles))

        self.seekers = []
        self.hiders = []
        for i in range(self.NUM_SEEKERS):
            tx, ty = spawn_tiles[i]
            self.seekers.append(Seeker(tx * TILE_SIZE + TILE_SIZE // 2,
                                       ty * TILE_SIZE + TILE_SIZE // 2,
                                       angle=rng.uniform(0, 360)))

        for i in range(self.NUM_HIDERS):
            tx, ty = spawn_tiles[self.NUM_SEEKERS + i]
            self.hiders.append(Hider(tx * TILE_SIZE + TILE_SIZE // 2,
                                     ty * TILE_SIZE + TILE_SIZE // 2,
                                     angle=rng.uniform(0, 360)))

    def _random_free_tile(self, rng, blocked_tiles: set) -> tuple[int, int]:
        for _ in range(1000):
            tx = rng.randint(1, self.world.width - 2)
            ty = rng.randint(1, self.world.height - 2)
            if self.world.tiles[tx][ty] == 1:
                continue
            if (tx, ty) in blocked_tiles:
                continue
            return tx, ty
        return 2, 2

    def _pick_spawn_tiles(self, rng, blocked_tiles: set,
                          total: int, min_manhattan: int) -> list[tuple[int, int]]:
        free_tiles = [
            (tx, ty)
            for tx in range(1, self.world.width - 1)
            for ty in range(1, self.world.height - 1)
            if self.world.tiles[tx][ty] == 0 and (tx, ty) not in blocked_tiles
        ]
        rng.shuffle(free_tiles)

        picked = []
        for tile in free_tiles:
            if all(abs(tile[0] - p[0]) + abs(tile[1] - p[1]) >= min_manhattan
                   for p in picked):
                picked.append(tile)
                if len(picked) >= total:
                    return picked

        return picked

    def _load_map(self, path: str) -> None:
        with open(path, "r") as f:
            data = json.load(f)

        self.world        = World()
        self.world.width  = data["width"]
        self.world.height = data["height"]
        self.world.tiles  = data["tiles"]
        self.world._rebuild_wall_rects()
        self.covers = [CoverObject.from_dict(c)
                       for c in data.get("covers", [])]

        ss = data.get("seeker_spawns", [])
        hs = data.get("hider_spawns",  [])

        self.seekers = [Seeker(s["x"], s["y"], s.get("angle", 45))
                        for s in ss[:self.NUM_SEEKERS]]
        while len(self.seekers) < self.NUM_SEEKERS:
            self.seekers.append(Seeker(80, 80 + len(self.seekers) * 64))

        self.hiders = [Hider(h["x"], h["y"], h.get("angle", 180))
                       for h in hs[:self.NUM_HIDERS]]
        while len(self.hiders) < self.NUM_HIDERS:
            self.hiders.append(Hider(640, 160 + len(self.hiders) * 80))
