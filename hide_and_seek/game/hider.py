from game.agent import Agent
from config import HIDER_FOV, HIDER_RANGE, HIDER_COLOR, HIDER_SPEED


class Hider(Agent):
    def __init__(self, x: float, y: float, angle: float = 180.0):
        super().__init__(x, y, angle)
        self.fov          = HIDER_FOV
        self.vision_range = HIDER_RANGE
        self.speed        = HIDER_SPEED
        self.color        = HIDER_COLOR
        self.is_caught    = False   # True while a seeker has LOS to this hider
