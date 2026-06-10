"""
Vision utilities: ray casting, line-of-sight, FOV detection.

All angles are in degrees; coordinate system has +x right, +y down.
"""

import math
import pygame


def _angle_diff(a: float, b: float) -> float:
    """Signed shortest angular distance from b to a (degrees)."""
    d = (a - b) % 360.0
    if d > 180.0:
        d -= 360.0
    return d


def _ray_hits(ox: float, oy: float, angle_deg: float,
              max_range: float,
              wall_rects: list, cover_rects: list) -> float:
    """
    Step a ray from (ox,oy) in direction angle_deg.
    Returns distance to first solid hit, or max_range if clear.
    """
    rad = math.radians(angle_deg)
    dx  = math.cos(rad)
    dy  = math.sin(rad)
    step = 4  # pixels per step

    for dist in range(step, int(max_range) + step, step):
        px = ox + dx * dist
        py = oy + dy * dist
        pt = pygame.Rect(px - 2, py - 2, 4, 4)
        for r in wall_rects:
            if r.colliderect(pt):
                return float(dist)
        for r in cover_rects:
            if r.colliderect(pt):
                return float(dist)
    return float(max_range)


def line_of_sight(origin: tuple, target: tuple,
                  wall_rects: list, cover_rects: list) -> bool:
    """True when no wall or cover blocks the segment origin→target."""
    dx = target[0] - origin[0]
    dy = target[1] - origin[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return True

    steps = max(1, int(dist / 4))
    for i in range(1, steps):
        t  = i / steps
        px = origin[0] + dx * t
        py = origin[1] + dy * t
        pt = pygame.Rect(px - 2, py - 2, 4, 4)
        for r in wall_rects:
            if r.colliderect(pt):
                return False
        for r in cover_rects:
            if r.colliderect(pt):
                return False
    return True


def can_detect(observer, target_pos: tuple,
               fov_deg: float, max_range: float,
               wall_rects: list, cover_rects: list) -> bool:
    """
    True when observer can detect target_pos (range + FOV + LOS).
    observer must expose .x, .y, .angle attributes.
    """
    dx   = target_pos[0] - observer.x
    dy   = target_pos[1] - observer.y
    dist = math.hypot(dx, dy)

    if dist > max_range:
        return False

    angle_to = math.degrees(math.atan2(dy, dx))
    if abs(_angle_diff(angle_to, observer.angle)) > fov_deg * 0.5:
        return False

    return line_of_sight((observer.x, observer.y), target_pos,
                         wall_rects, cover_rects)


def get_vision_cone_points(x: float, y: float,
                           angle_deg: float, fov_deg: float,
                           max_range: float,
                           wall_rects: list, cover_rects: list,
                           num_rays: int = 32) -> list:
    """
    Build a polygon for the visible region (for rendering).
    Returns a list of (px, py) tuples.
    """
    pts = [(x, y)]
    half = fov_deg * 0.5
    for i in range(num_rays + 1):
        ray_angle = angle_deg - half + fov_deg * i / num_rays
        d   = _ray_hits(x, y, ray_angle, max_range, wall_rects, cover_rects)
        rad = math.radians(ray_angle)
        pts.append((x + math.cos(rad) * d, y + math.sin(rad) * d))
    return pts
