# Hide-and-Seek RL Simulation

Top-down 2D hide-and-seek with scripted baseline agents, a tile map editor,
and a gym-style RL wrapper ready for PPO training.

## Quick start

```bash
cd hide_and_seek
pip install -r requirements.txt

# Watch the baseline agents play
python main.py

# Run 20 episodes then print win stats
python main.py --episodes 20

# Open the map editor
python main.py --editor

# Run with a custom map
python main.py --map maps/my_map.json

# PPO training dependencies
pip install -r requirements-rl.txt

# Train seekers and auto-resume from latest checkpoint
python ppo_train.py --agent-type seeker --timesteps 500000 --resume

# Train hiders and auto-resume
python ppo_train.py --agent-type hider --timesteps 500000 --resume
```

## Runtime controls

| Key | Action |
|-----|--------|
| Space | Pause / unpause |
| R | Restart current episode |
| Esc | Quit |

## File structure

```
hide_and_seek/
├── config.py               # All constants (screen, FPS, vision, rewards)
├── main.py                 # Entry point: simulation + editor launcher
├── rl_env.py               # Gym-style single-agent RL wrapper
├── ppo_train.py            # PPO trainer with checkpoint auto-save/resume
├── requirements.txt
├── requirements-rl.txt
│
├── game/
│   ├── world.py            # Tile map + wall-rect cache
│   ├── vision.py           # Ray casting, LOS, FOV detection
│   ├── agent.py            # Base agent (movement, collision, cover push)
│   ├── seeker.py           # Seeker subclass
│   ├── hider.py            # Hider subclass
│   ├── cover.py            # Pushable rectangular cover object
│   └── environment.py      # Episode loop, observations, rewards
│
├── ai/
│   ├── baseline_seeker.py  # Scripted patrol → chase AI
│   └── baseline_hider.py   # Scripted seek-cover → evade AI
│
├── renderer/
│   └── renderer.py         # Pygame drawing (tiles, cones, HUD, agents)
│
├── editor/
│   └── map_editor.py       # Interactive tile map editor
│
└── maps/                   # JSON map files saved by the editor
```

## How the simulation works

### Detection
A seeker detects a hider when **all three** conditions hold:
1. Distance ≤ `SEEKER_RANGE` (220 px default)
2. Hider is inside the seeker's FOV cone (`SEEKER_FOV` = 90°)
3. No wall tile or cover object blocks the line of sight

Line-of-sight uses ray stepping (4 px stride) from observer to target.

### Win conditions
- **Seekers win** when all 3 hiders are simultaneously detected.
- **Hiders win** if the episode timer runs out (60 s at 60 fps).

### Cover pushing
When an agent walks into a cover object the cover is pushed in the agent's
heading direction. If the cover is blocked by a wall or another cover it
cannot move, and the agent is also blocked.

## Map editor

Draw with left-click, erase with right-click.

| Key | Mode |
|-----|------|
| W | Wall tile |
| F | Floor tile |
| C | Pushable cover |
| S | Seeker spawn (max 2) |
| H | Hider spawn (max 3) |
| Ctrl+S | Save map |
| Ctrl+L | Load map |
| Esc | Exit editor |

## Observation vector (length 23)

```
[0-1]   self x/y (normalised to screen size)
[2-3]   cos(heading), sin(heading)
[4-12]  opponents 0-2: (rel_x, rel_y, visible)
[13-22] cover centres 0-4: (rel_x, rel_y)
```

## Reward functions

**Seeker**
```
+1.0  per visible hider per step
+10.0 episode win bonus
-5.0  episode loss penalty
```

**Hider**
```
+0.02 per step survived (encourages staying alive)
-2.0  while detected by any seeker
+10.0 episode win bonus
-5.0  episode loss penalty
```

## Extending to PPO training

`rl_env.py` contains a `GymWrapper` example in its docstring that wraps
`HideAndSeekRLEnv` for `stable-baselines3`. The steps:

1. Install extras: `pip install stable-baselines3 gymnasium`
2. Copy the `GymWrapper` class from the `rl_env.py` docstring into a new file.
3. Call `check_env(env)` to verify the interface.
4. Train:
   ```python
   from stable_baselines3 import PPO
   model = PPO("MlpPolicy", env, verbose=1,
               n_steps=2048, batch_size=64, n_epochs=10)
   model.learn(total_timesteps=2_000_000)
   model.save("ppo_seeker")
   ```
5. To train a hider, change `agent_type="hider"` and reload baseline
   seekers as opponents.

### Self-play / co-training
Load a previously saved model for opponents and retrain the other team.
Iterate for emergent behaviour (seekers learn to corner, hiders learn to push
cover into corridors, etc.).

### Hyperparameter hints for fast learning
- Reward scale matters — keep episode rewards in the −10 … +10 range (already done).
- Increase `n_steps` (4096–8192) to let the policy see full episodes.
- Use `VecEnv` to run 8–16 parallel environments for faster wall-clock time.
- Add a small entropy coefficient (`ent_coef=0.01`) to encourage exploration.

## PPO checkpoint memory (persists across restarts)

Run with `--resume` to load the latest saved checkpoint automatically:

```bash
python ppo_train.py --agent-type seeker --timesteps 500000 --resume
```

What gets saved in `checkpoints/`:
- `ppo_seeker0_latest.zip` (always overwritten with newest state)
- `ppo_seeker0_<timesteps>.zip` (periodic snapshots)
- `ppo_seeker0_final.zip` (saved at end of run)

You can change save cadence with `--save-freq` (default 50000 steps):

```bash
python ppo_train.py --agent-type seeker --resume --save-freq 20000
```

## Tuning the simulation

All key parameters live in `config.py`:

| Constant | Default | Effect |
|----------|---------|--------|
| `SEEKER_FOV` | 90° | Wider → easier for seekers |
| `SEEKER_RANGE` | 220 px | Larger → seekers detect from far away |
| `EPISODE_TIMEOUT` | 3600 steps | Longer → hiders have more time |
| `AGENT_SPEED` | 2.5 px/frame | Higher → faster, harder to corner |
| `AGENT_TURN_SPEED` | 3°/frame | Lower → sluggish turns, more realistic |
