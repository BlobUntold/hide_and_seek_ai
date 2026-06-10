from game.agent import Agent
from config import SEEKER_FOV, SEEKER_RANGE, SEEKER_COLOR


class Seeker(Agent):
    def __init__(self, x: float, y: float, angle: float = 0.0):
        super().__init__(x, y, angle)
        self.fov          = SEEKER_FOV
        self.vision_range = SEEKER_RANGE
        self.color        = SEEKER_COLOR
        self.detected_hiders: set = set()   # indices of currently seen hiders
