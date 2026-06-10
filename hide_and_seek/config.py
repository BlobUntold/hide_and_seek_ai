# ── Screen ─────────────────────────────────────────────────────────────────────
SCREEN_WIDTH  = 800
SCREEN_HEIGHT = 640
TILE_SIZE     = 32
MAP_WIDTH     = SCREEN_WIDTH  // TILE_SIZE   # 25 tiles
MAP_HEIGHT    = SCREEN_HEIGHT // TILE_SIZE   # 20 tiles
FPS           = 60

# ── Episode ─────────────────────────────────────────────────────────────────────
EPISODE_TIMEOUT = 60 * FPS   # 60 seconds of gameplay
START_GRACE_STEPS = 5 * FPS  # first 5 seconds: hiders reposition, no detection
SIM_SPEED_DEFAULT = 20         # default simulation speed multiplier

# ── Agent ───────────────────────────────────────────────────────────────────────
NUM_SEEKERS      = 2
NUM_HIDERS       = 3
AGENT_RADIUS     = 10
AGENT_SPEED      = 2.5
AGENT_TURN_SPEED = 3.0   # degrees per frame
HIDER_SPEED      = 3.1

# ── Vision ──────────────────────────────────────────────────────────────────────
SEEKER_FOV   = 90    # degrees
SEEKER_RANGE = 170   # pixels
HIDER_FOV    = 150
HIDER_RANGE  = 220

# ── Tiles ────────────────────────────────────────────────────────────────────────
TILE_FLOOR = 0
TILE_WALL  = 1
RANDOM_INTERNAL_WALL_TILES = 35

# ── Actions ──────────────────────────────────────────────────────────────────────
ACTION_NOTHING       = 0
ACTION_TURN_LEFT     = 1
ACTION_TURN_RIGHT    = 2
ACTION_MOVE_FORWARD  = 3
ACTION_MOVE_BACKWARD = 4
NUM_ACTIONS = 5

# ── Colors ───────────────────────────────────────────────────────────────────────
WHITE      = (255, 255, 255)
BLACK      = (0,   0,   0)
GRAY       = (128, 128, 128)
DARK_GRAY  = (50,  50,  60)
RED        = (220, 60,  60)
BLUE       = (60,  110, 230)
GREEN      = (60,  200, 80)
YELLOW     = (240, 220, 50)
ORANGE     = (230, 140, 50)

FLOOR_COLOR  = (195, 190, 180)
WALL_COLOR   = (70,  72,  90)
COVER_COLOR  = (130, 100, 70)
SEEKER_COLOR = RED
HIDER_COLOR  = BLUE
DETECTED_COLOR = (255, 80, 0)
