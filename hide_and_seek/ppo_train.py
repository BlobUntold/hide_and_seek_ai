"""
PPO training with checkpoint auto-save and auto-resume.

Examples
--------
python ppo_train.py --agent-type seeker --timesteps 500000 --resume
python ppo_train.py --agent-type hider  --timesteps 500000 --resume
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from rl_env import HideAndSeekRLEnv
from stats_logger import append_stat

try:
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError as e:
    raise SystemExit(
        "Missing RL dependencies. Install with: pip install -r requirements-rl.txt"
    ) from e


class SingleAgentGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, agent_type: str, agent_idx: int,
                 map_path: str | None, action_repeat: int):
        super().__init__()
        self._env = HideAndSeekRLEnv(
            agent_type=agent_type,
            agent_idx=agent_idx,
            map_path=map_path,
            action_repeat=action_repeat,
        )
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0,
            shape=(self._env.obs_size,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Discrete(self._env.action_size)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self._env.reset()
        return np.array(obs, dtype=np.float32), {}

    def step(self, action):
        obs, reward, done, info = self._env.step(int(action))
        terminated = bool(done)
        truncated = False
        return np.array(obs, dtype=np.float32), float(reward), terminated, truncated, info


class CheckpointCallback(BaseCallback):
    def __init__(self, save_dir: str, prefix: str, save_freq: int,
                 event_log_file: str, run_meta: dict,
                 eval_env_kwargs: dict, rating_path: str):
        super().__init__()
        self.save_dir = save_dir
        self.prefix = prefix
        self.save_freq = max(1, save_freq)
        self.event_log_file = event_log_file
        self.run_meta = run_meta
        self.eval_env_kwargs = eval_env_kwargs
        self.rating_path = rating_path

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq != 0:
            return True

        os.makedirs(self.save_dir, exist_ok=True)
        step_path = os.path.join(
            self.save_dir, f"{self.prefix}_{self.num_timesteps}.zip")
        latest_path = os.path.join(self.save_dir, f"{self.prefix}_latest.zip")
        self.model.save(step_path)
        self.model.save(latest_path)
        print(f"[checkpoint] saved {step_path}")
        metrics = _extract_sb3_metrics(self.model)
        eval_metrics = _evaluate_model(self.model, **self.eval_env_kwargs)
        ratings = _update_ratings(self.rating_path, eval_metrics, self.run_meta)
        append_stat(self.event_log_file, {
            "record_type": "model_checkpoint",
            "checkpoint_path": step_path,
            "latest_path": latest_path,
            "timesteps": self.num_timesteps,
            **metrics,
            **eval_metrics,
            **ratings,
            **self.run_meta,
        })
        return True


def _extract_sb3_metrics(model) -> dict:
    values = dict(getattr(model.logger, "name_to_value", {}))
    keys = [
        "rollout/ep_len_mean",
        "rollout/ep_rew_mean",
        "train/approx_kl",
        "train/clip_fraction",
        "train/clip_range",
        "train/entropy_loss",
        "train/explained_variance",
        "train/learning_rate",
        "train/loss",
        "train/policy_gradient_loss",
        "train/value_loss",
        "train/std",
    ]
    out = {}
    for k in keys:
        v = values.get(k)
        if v is None:
            continue
        try:
            out[k.replace("/", "_")] = float(v)
        except Exception:
            pass
    return out


def _load_ratings(path: str) -> dict:
    default = {"seeker_rating": 1500.0, "hider_rating": 1500.0}
    if not path or not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "seeker_rating": float(data.get("seeker_rating", 1500.0)),
            "hider_rating": float(data.get("hider_rating", 1500.0)),
        }
    except Exception:
        return default


def _save_ratings(path: str, ratings: dict) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ratings, f, indent=2)


def _expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def _update_ratings(path: str, eval_metrics: dict, run_meta: dict) -> dict:
    ratings = _load_ratings(path)
    seeker_rating = ratings["seeker_rating"]
    hider_rating = ratings["hider_rating"]
    seeker_score = float(eval_metrics.get("seeker_strength", 0.0))
    hider_score = float(eval_metrics.get("hider_strength", 0.0))

    k = 24.0
    seeker_expected = _expected_score(seeker_rating, hider_rating)
    hider_expected = _expected_score(hider_rating, seeker_rating)
    seeker_rating += k * (seeker_score - seeker_expected)
    hider_rating += k * (hider_score - hider_expected)

    updated = {
        "seeker_rating": round(seeker_rating, 2),
        "hider_rating": round(hider_rating, 2),
    }
    _save_ratings(path, updated)
    return {
        "seeker_rating": updated["seeker_rating"],
        "hider_rating": updated["hider_rating"],
    }


def _evaluate_model(model, agent_type: str, agent_idx: int, map_path: str | None,
                    action_repeat: int, eval_episodes: int = 10) -> dict:
    env = HideAndSeekRLEnv(
        agent_type=agent_type,
        agent_idx=agent_idx,
        map_path=map_path,
        action_repeat=action_repeat,
    )
    wins = 0
    total_steps = 0
    total_reward = 0.0
    total_caught = 0

    for _ in range(eval_episodes):
        obs = env.reset()
        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(int(action))
            total_reward += float(reward)
            total_steps += 1
        total_caught += int(info.get("caught", 0))
        if agent_type == "seeker" and info.get("winner") == "seekers":
            wins += 1
        if agent_type == "hider" and info.get("winner") == "hiders":
            wins += 1

    strength = wins / max(1, eval_episodes)
    opponent_strength = 1.0 - strength
    return {
        f"{agent_type}_strength": round(strength, 4),
        f"{('hider' if agent_type == 'seeker' else 'seeker')}_strength": round(opponent_strength, 4),
        f"{agent_type}_frozen_opponent_score": round(strength, 4),
        f"{agent_type}_eval_reward_mean": round(total_reward / max(1, eval_episodes), 3),
        f"{agent_type}_eval_steps_mean": round(total_steps / max(1, eval_episodes), 2),
        f"{agent_type}_eval_caught_mean": round(total_caught / max(1, eval_episodes), 2),
        "eval_episodes": eval_episodes,
    }


def _find_latest_checkpoint(save_dir: str, prefix: str) -> str | None:
    latest = Path(save_dir) / f"{prefix}_latest.zip"
    if latest.exists():
        return str(latest)

    p = re.compile(rf"^{re.escape(prefix)}_(\d+)\.zip$")
    best_step = -1
    best_path = None

    if not os.path.isdir(save_dir):
        return None

    for name in os.listdir(save_dir):
        m = p.match(name)
        if not m:
            continue
        step = int(m.group(1))
        if step > best_step:
            best_step = step
            best_path = os.path.join(save_dir, name)
    return best_path


def _build_env(args) -> gym.Env:
    return SingleAgentGymEnv(
        agent_type=args.agent_type,
        agent_idx=args.agent_idx,
        map_path=args.map,
        action_repeat=args.action_repeat,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Train PPO with auto-resume checkpoints")
    p.add_argument("--agent-type", type=str, choices=["seeker", "hider"], default="seeker")
    p.add_argument("--agent-idx", type=int, default=0)
    p.add_argument("--map", type=str, default=None)
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--save-dir", type=str, default="checkpoints")
    p.add_argument("--save-freq", type=int, default=50_000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--event-log-file", type=str, default="stats/model_game_stats.jsonl")
    p.add_argument("--progress-bar", action="store_true",
                   help="Enable SB3 progress bar (requires tqdm and rich)")
    args = p.parse_args()

    prefix = f"ppo_{args.agent_type}{args.agent_idx}"
    os.makedirs(args.save_dir, exist_ok=True)
    t0 = time.time()

    env = _build_env(args)
    run_meta = {
        "agent_type": args.agent_type,
        "agent_idx": args.agent_idx,
        "map_path": args.map,
        "action_repeat": args.action_repeat,
    }
    eval_env_kwargs = {
        "agent_type": args.agent_type,
        "agent_idx": args.agent_idx,
        "map_path": args.map,
        "action_repeat": args.action_repeat,
    }
    rating_path = os.path.join(args.save_dir, "selfplay_ratings.json")
    ckpt_cb = CheckpointCallback(args.save_dir, prefix, args.save_freq,
                                 args.event_log_file, run_meta,
                                 eval_env_kwargs, rating_path)

    append_stat(args.event_log_file, {
        "record_type": "model_train_start",
        "timesteps_target": args.timesteps,
        "save_freq": args.save_freq,
        "resume": args.resume,
        "hyperparams": {
            "learning_rate": args.learning_rate,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "ent_coef": args.ent_coef,
            "clip_range": args.clip_range,
        },
        **run_meta,
    })

    model = None
    loaded = False
    if args.resume:
        latest_path = _find_latest_checkpoint(args.save_dir, prefix)
        if latest_path:
            print(f"[resume] loading {latest_path}")
            model = PPO.load(latest_path, env=env, device=args.device)
            loaded = True
        else:
            print("[resume] no checkpoint found, starting fresh")

    if model is None:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            ent_coef=args.ent_coef,
            clip_range=args.clip_range,
            device=args.device,
        )

    model.learn(
        total_timesteps=args.timesteps,
        callback=ckpt_cb,
        progress_bar=args.progress_bar,
        reset_num_timesteps=not loaded,
    )

    final_path = os.path.join(args.save_dir, f"{prefix}_final.zip")
    latest_path = os.path.join(args.save_dir, f"{prefix}_latest.zip")
    model.save(final_path)
    model.save(latest_path)

    append_stat(args.event_log_file, {
        "record_type": "model_train_end",
        "final_path": final_path,
        "latest_path": latest_path,
        "timesteps": model.num_timesteps,
        "train_seconds": round(time.time() - t0, 2),
        **_extract_sb3_metrics(model),
        **_evaluate_model(model, **eval_env_kwargs),
        **_load_ratings(rating_path),
        **run_meta,
    })

    print(f"[done] final model saved to {final_path}")


if __name__ == "__main__":
    main()
