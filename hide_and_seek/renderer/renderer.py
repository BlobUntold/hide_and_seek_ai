import math
import pygame
from game.vision import get_vision_cone_points
from config import (SCREEN_WIDTH, SCREEN_HEIGHT, TILE_SIZE, FPS,
                    EPISODE_TIMEOUT, START_GRACE_STEPS,
                    FLOOR_COLOR, WALL_COLOR, DARK_GRAY, COVER_COLOR,
                    WHITE, YELLOW, RED, BLUE, GREEN,
                    TILE_WALL)


class Renderer:
    """Draws the full simulation frame each tick."""

    def __init__(self, screen: pygame.Surface):
        self.screen       = screen
        self.font         = pygame.font.SysFont(None, 26)
        self.small_font   = pygame.font.SysFont(None, 19)
        # Dedicated alpha surface for vision cones
        self.cone_surf    = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT),
                                           pygame.SRCALPHA)
        self.pov_memory_surf = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT),
                                              pygame.SRCALPHA)
        self.pov_memory_surf.fill((0, 0, 0, 255))
        self.pov_memory_episode = -1

    def render(self, env, stats: dict = None, pov_agent=None) -> None:
        if self.pov_memory_episode != env.metrics["episode"]:
            self.pov_memory_episode = env.metrics["episode"]
            self.pov_memory_surf.fill((0, 0, 0, 255))

        self.screen.fill(FLOOR_COLOR)
        self._draw_tiles(env.world)
        self._draw_vision_cones(env, pov_agent=pov_agent)
        self._draw_covers(env.covers)
        visible_poly = None
        if pov_agent is not None:
            visible_poly = self._apply_pov_visibility(env, pov_agent)
        self._draw_agents(env, pov_agent=pov_agent, visible_poly=visible_poly)
        self._draw_hud(env, stats)
        pygame.display.flip()

    # ── Tiles ─────────────────────────────────────────────────────────────────

    def _draw_tiles(self, world) -> None:
        for tx in range(world.width):
            for ty in range(world.height):
                if world.tiles[tx][ty] == TILE_WALL:
                    r = pygame.Rect(tx * TILE_SIZE, ty * TILE_SIZE,
                                    TILE_SIZE, TILE_SIZE)
                    pygame.draw.rect(self.screen, WALL_COLOR, r)
                    pygame.draw.rect(self.screen, DARK_GRAY, r, 1)

    # ── Vision cones ──────────────────────────────────────────────────────────

    def _draw_vision_cones(self, env, pov_agent=None) -> None:
        self.cone_surf.fill((0, 0, 0, 0))
        for cone_type, pts, detected_set in env.get_vision_cones():
            if pov_agent is not None:
                # In POV mode, only draw the controlled agent's own cone.
                if not pts:
                    continue
                if abs(pts[0][0] - pov_agent.x) > 0.5 or abs(pts[0][1] - pov_agent.y) > 0.5:
                    continue
            if len(pts) < 3:
                continue
            if cone_type == "seeker":
                fill  = (255, 220, 60, 35) if not detected_set else (255, 100, 30, 55)
                edge  = (200, 170, 40) if not detected_set else (255, 80, 30)
            else:
                fill  = (60, 120, 255, 20)
                edge  = None

            pygame.draw.polygon(self.cone_surf, fill, pts)
            if edge:
                pygame.draw.line(self.screen, edge, pts[0], pts[1],  1)
                pygame.draw.line(self.screen, edge, pts[0], pts[-1], 1)

        self.screen.blit(self.cone_surf, (0, 0))

    # ── Cover objects ─────────────────────────────────────────────────────────

    def _draw_covers(self, covers: list) -> None:
        for c in covers:
            r = c.rect
            pygame.draw.rect(self.screen, COVER_COLOR, r)
            pygame.draw.rect(self.screen, (95, 72, 48), r, 2)
            # Grain lines for visual clarity
            pygame.draw.line(self.screen, (100, 78, 54),
                             (r.left + 4, r.top + 4),
                             (r.right - 4, r.top + 4), 1)
            pygame.draw.line(self.screen, (100, 78, 54),
                             (r.left + 4, r.bottom - 5),
                             (r.right - 4, r.bottom - 5), 1)

    # ── Agents ────────────────────────────────────────────────────────────────

    def _draw_agents(self, env, pov_agent=None, visible_poly=None) -> None:
        in_grace = env.step_count <= START_GRACE_STEPS
        for i, hider in enumerate(env.hiders):
            if hider.is_caught:
                continue
            if visible_poly is not None and not self._point_in_poly(hider.x, hider.y, visible_poly):
                continue
            self._draw_circle_agent(hider, hider.color, f"H{i+1}")

        for i, seeker in enumerate(env.seekers):
            if (visible_poly is not None
                    and not in_grace
                    and not self._point_in_poly(seeker.x, seeker.y, visible_poly)):
                continue
            self._draw_circle_agent(seeker, seeker.color, f"S{i+1}")
            if in_grace:
                pygame.draw.circle(self.screen, GREEN,
                                   (int(seeker.x), int(seeker.y)),
                                   seeker.radius + 6, 2)

    def _apply_pov_visibility(self, env, pov_agent):
        """Hide unseen space; keep previously seen space as dim memory."""
        pts = get_vision_cone_points(
            pov_agent.x,
            pov_agent.y,
            pov_agent.angle,
            pov_agent.fov,
            pov_agent.vision_range,
            env.world.wall_rects,
            env.get_cover_rects(),
            num_rays=48,
        )
        if len(pts) >= 3:
            pygame.draw.polygon(self.pov_memory_surf, (0, 0, 0, 155), pts)

        fog = self.pov_memory_surf.copy()
        if len(pts) >= 3:
            pygame.draw.polygon(fog, (0, 0, 0, 0), pts)
            pygame.draw.polygon(self.screen, (230, 230, 230), pts, 1)

        # During hide phase, always reveal seeker positions even outside FOV.
        if env.step_count <= START_GRACE_STEPS:
            for seeker in env.seekers:
                pygame.draw.circle(fog, (0, 0, 0, 0),
                                   (int(seeker.x), int(seeker.y)),
                                   seeker.radius + 14)
                pygame.draw.circle(self.screen, GREEN,
                                   (int(seeker.x), int(seeker.y)),
                                   seeker.radius + 10, 2)
        self.screen.blit(fog, (0, 0))
        return pts

    def _point_in_poly(self, x: float, y: float, poly: list[tuple[float, float]]) -> bool:
        if not poly or len(poly) < 3:
            return False
        inside = False
        j = len(poly) - 1
        for i in range(len(poly)):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-9) + xi
            ):
                inside = not inside
            j = i
        return inside

    def _draw_circle_agent(self, agent, color: tuple, label: str) -> None:
        cx, cy = int(agent.x), int(agent.y)
        pygame.draw.circle(self.screen, color, (cx, cy), agent.radius)
        pygame.draw.circle(self.screen, WHITE,  (cx, cy), agent.radius, 2)
        # Heading arrow
        rad = math.radians(agent.angle)
        ex  = cx + math.cos(rad) * agent.radius
        ey  = cy + math.sin(rad) * agent.radius
        pygame.draw.line(self.screen, WHITE, (cx, cy), (int(ex), int(ey)), 2)
        # Label
        surf = self.small_font.render(label, True, WHITE)
        self.screen.blit(surf, (cx - surf.get_width() // 2,
                                cy - surf.get_height() // 2))

    # ── HUD ───────────────────────────────────────────────────────────────────

    def _draw_hud(self, env, stats: dict) -> None:
        hud_h = 58
        y0    = SCREEN_HEIGHT - hud_h
        hud   = pygame.Surface((SCREEN_WIDTH, hud_h), pygame.SRCALPHA)
        hud.fill((10, 10, 20, 180))
        self.screen.blit(hud, (0, y0))

        # Timer
        secs = max(0, EPISODE_TIMEOUT - env.step_count) // FPS
        self._hud_text(f"Time: {secs:3d}s", 12,  y0 + 8,  WHITE)

        # Detections
        caught = sum(1 for h in env.hiders if h.is_caught)
        self._hud_text(f"Detected: {caught}/{len(env.hiders)}",
                       140, y0 + 8, YELLOW)

        # Episode
        self._hud_text(f"Episode: {env.metrics['episode']}",
                       330, y0 + 8, WHITE)

        # Controls hint
        self._hud_text("R=restart  Space=pause  Esc=quit",
                       12, y0 + 34, (160, 160, 160))

        if env.step_count <= START_GRACE_STEPS:
            hide_secs = max(0, START_GRACE_STEPS - env.step_count) / FPS
            self._hud_text(f"Hide phase: {hide_secs:0.1f}s", 470, y0 + 8, GREEN)

        # Stats panel (top-right)
        if stats:
            sx, sy = SCREEN_WIDTH - 170, 8
            panel  = pygame.Surface((162, len(stats) * 18 + 8), pygame.SRCALPHA)
            panel.fill((10, 10, 20, 160))
            self.screen.blit(panel, (sx - 4, sy - 2))
            for k, v in stats.items():
                self.screen.blit(
                    self.small_font.render(f"{k}: {v}", True, WHITE),
                    (sx, sy))
                sy += 18

        # Episode result overlay
        if env.episode_done:
            msg   = "SEEKERS WIN!" if env.winner == "seekers" else "HIDERS WIN!"
            color = RED           if env.winner == "seekers" else BLUE
            surf  = self.font.render(msg, True, color)
            bx    = SCREEN_WIDTH  // 2 - surf.get_width()  // 2
            by    = SCREEN_HEIGHT // 2 - surf.get_height() // 2
            bg    = pygame.Surface((surf.get_width() + 20,
                                    surf.get_height() + 12), pygame.SRCALPHA)
            bg.fill((0, 0, 0, 160))
            self.screen.blit(bg, (bx - 10, by - 6))
            self.screen.blit(surf, (bx, by))

    def _hud_text(self, text: str, x: int, y: int, color: tuple) -> None:
        self.screen.blit(self.font.render(text, True, color), (x, y))
