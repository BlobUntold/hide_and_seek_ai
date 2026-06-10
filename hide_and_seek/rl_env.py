"""
RL Environment Wrapper
======================
Gym-style single-agent wrapper around HideAndSeekEnv.
One agent (seeker or hider) is controlled by RL; the rest run baseline AI.

Observation vector (length 23):
  [0-1]   self x/y  (normalised)
  [2-3]   cos/sin of heading
  [4-12]  up to 3 opponents → (rel_x, rel_y, visible)  per opponent
  [13-22] up to 5 cover centres → (rel_x, rel_y)        per cover

Action space: discrete 0-4  (ACTION_* constants in config.py)

Reward shaping:
  Seeker: +1 per visible hider per step, +10 on win, -5 on loss
  Hider:  +0.02 survival per step, -2 while detected, +10 on win, -5 on loss

Extending to PPO (example with stable-baselines3)
--------------------------------------------------
    from rl_env import HideAndSeekRLEnv
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
    import gymnasium as gym
    import numpy as np

    class GymWrapper(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self._env = HideAndSeekRLEnv(agent_type="seeker", agent_idx=0)
            self.observation_space = gym.spaces.Box(
                low=-1, high=1,
                shape=(self._env.obs_size,), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(self._env.action_size)

        def reset(self, *, seed=None, options=None):
            obs = self._env.reset()
            return np.array(obs, dtype=np.float32), {}

        def step(self, action):
            obs, reward, done, info = self._env.step(int(action))
            truncated = info.get("time_remaining", 1) == 0 and not done
            return np.array(obs, dtype=np.float32), reward, done, truncated, info

    env   = GymWrapper()
    check_env(env)
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=500_000)
    model.save("ppo_seeker")
"""

from game.environment   import HideAndSeekEnv
from ai.baseline_seeker import BaselineSeeker
from ai.baseline_hider  import BaselineHider
from config             import NUM_ACTIONS


class HideAndSeekRLEnv:
    """
    Single-agent RL wrapper.
    All other agents are driven by baseline scripted AI.
    """

    obs_size    = 23
    action_size = NUM_ACTIONS

    def __init__(self, agent_type: str = "seeker", agent_idx: int = 0,
                 map_path: str = None, action_repeat: int = 4):
        assert agent_type in ("seeker", "hider"), \
            "agent_type must be 'seeker' or 'hider'"
        self.agent_type = agent_type
        self.agent_idx  = agent_idx
        self.action_repeat = max(1, action_repeat)
        self._env       = HideAndSeekEnv(map_path=map_path)
        self._init_baselines()

    def reset(self) -> list:
        obs_dict = self._env.reset()
        self._init_baselines()
        return self._pick_obs(obs_dict)

    def step(self, action: int) -> tuple:
        total_reward = 0.0
        done = False
        info = {}
        obs_dict = self._env._get_observations()

        for _ in range(self.action_repeat):
            cr = self._env.get_cover_rects()

            sa = [ai.get_action(self._env.seekers[i], self._env.hiders,
                                self._env.world, cr)
                  for i, ai in enumerate(self._seeker_ais)]

            ha = [ai.get_action(self._env.hiders[i], self._env.seekers,
                                self._env.covers, self._env.world)
                  for i, ai in enumerate(self._hider_ais)]

            if self.agent_type == "seeker":
                sa[self.agent_idx] = action
            else:
                ha[self.agent_idx] = action

            obs_dict, rew_dict, done, info = self._env.step(sa, ha)
            total_reward += self._pick_rew(rew_dict)
            if done:
                break

        return self._pick_obs(obs_dict), total_reward, done, info

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _init_baselines(self) -> None:
        self._seeker_ais = [BaselineSeeker(i)
                            for i in range(self._env.NUM_SEEKERS)]
        self._hider_ais  = [BaselineHider(i)
                            for i in range(self._env.NUM_HIDERS)]

    def _pick_obs(self, obs_dict: dict) -> list:
        key = "seekers" if self.agent_type == "seeker" else "hiders"
        return obs_dict[key][self.agent_idx]

    def _pick_rew(self, rew_dict: dict) -> float:
        key = "seekers" if self.agent_type == "seeker" else "hiders"
        return rew_dict[key][self.agent_idx]

    # ── Expose inner env for debugging ────────────────────────────────────────

    @property
    def inner(self) -> HideAndSeekEnv:
        return self._env
