"""
Hide-and-Seek Simulation — entry point
=======================================

Usage
-----
python main.py                       # baseline AI, runs indefinitely
python main.py --episodes 10         # stop after N episodes
python main.py --map maps/custom.json
python main.py --editor              # launch map editor
python main.py --editor --map maps/custom.json
"""

import sys
import argparse
import json
import os
from collections import deque
from statistics import mean, median
import pygame

from config import (SCREEN_WIDTH, SCREEN_HEIGHT, FPS,
                    ACTION_NOTHING, ACTION_TURN_LEFT, ACTION_TURN_RIGHT,
                    ACTION_MOVE_FORWARD, ACTION_MOVE_BACKWARD, SIM_SPEED_DEFAULT)
from game.environment    import HideAndSeekEnv
from ai.baseline_seeker  import BaselineSeeker
from ai.baseline_hider   import BaselineHider
from renderer.renderer   import Renderer
from stats_logger import append_stat


# ── Simulation ────────────────────────────────────────────────────────────────

def _load_persistent_stats(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {
            "episodes": 0,
            "seeker_wins": 0,
            "hider_wins": 0,
            "recent_results": [],
            "recent_steps": [],
        }
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return {
            "episodes": int(data.get("episodes", 0)),
            "seeker_wins": int(data.get("seeker_wins", 0)),
            "hider_wins": int(data.get("hider_wins", 0)),
            "recent_results": list(data.get("recent_results", []))[-20:],
            "recent_steps": list(data.get("recent_steps", []))[-20:],
        }
    except Exception:
        return {
            "episodes": 0,
            "seeker_wins": 0,
            "hider_wins": 0,
            "recent_results": [],
            "recent_steps": [],
        }


def _save_persistent_stats(path: str, data: dict) -> None:
    if not path:
        return
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _build_hud_stats(persist: dict, sim_speed: int) -> dict:
    episodes = max(1, persist["episodes"])
    total_wr = 100.0 * persist["seeker_wins"] / episodes

    recent_results = persist["recent_results"]
    recent_steps = persist["recent_steps"]
    n_recent = max(1, len(recent_results))
    recent_wr = 100.0 * sum(1 for r in recent_results if r == "seekers") / n_recent
    avg_steps = sum(recent_steps) / max(1, len(recent_steps))

    return {
        "ep": persist["episodes"],
        "speed": f"x{sim_speed}",
        "seek_wr": f"{total_wr:5.1f}%",
        "seek_wr_20": f"{recent_wr:5.1f}%",
        "avg_steps_20": f"{avg_steps:5.1f}",
    }


def _build_episode_analysis(persist: dict) -> dict:
    episodes = max(1, persist["episodes"])
    seeker_wr = persist["seeker_wins"] / episodes
    hider_wr = persist["hider_wins"] / episodes

    recent_results = persist.get("recent_results", [])
    recent_steps = persist.get("recent_steps", [])

    if recent_results:
        recent_seek_wr = sum(1 for r in recent_results if r == "seekers") / len(recent_results)
        recent_hider_wr = 1.0 - recent_seek_wr
    else:
        recent_seek_wr = 0.0
        recent_hider_wr = 0.0

    return {
        "seeker_win_rate_all": round(seeker_wr, 4),
        "hider_win_rate_all": round(hider_wr, 4),
        "seeker_win_rate_recent": round(recent_seek_wr, 4),
        "hider_win_rate_recent": round(recent_hider_wr, 4),
        "avg_steps_recent": round(mean(recent_steps), 2) if recent_steps else 0.0,
        "median_steps_recent": round(median(recent_steps), 2) if recent_steps else 0.0,
        "episode_count": persist["episodes"],
    }


def _get_player_action() -> int:
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        return ACTION_TURN_LEFT
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        return ACTION_TURN_RIGHT
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        return ACTION_MOVE_FORWARD
    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        return ACTION_MOVE_BACKWARD
    return ACTION_NOTHING


def _resolve_player_indices(env, play_mode: str | None, play_index: int) -> tuple[int | None, int | None]:
    if play_mode == "seeker":
        return play_index % max(1, len(env.seekers)), None
    if play_mode == "hider":
        return None, play_index % max(1, len(env.hiders))
    return None, None


def _get_pov_agent(env, play_mode: str | None, seeker_idx: int | None, hider_idx: int | None):
    if play_mode == "seeker" and seeker_idx is not None:
        return env.seekers[seeker_idx]
    if play_mode == "hider" and hider_idx is not None:
        return env.hiders[hider_idx]
    return None


def _interactive_mode_selection() -> tuple[str | None, int]:
    print("\nChoose mode:")
    print("  1) Baseline AI")
    print("  2) Play as Seeker 1")
    print("  3) Play as Seeker 2")
    print("  4) Play as Hider 1")
    print("  5) Play as Hider 2")
    print("  6) Play as Hider 3")
    print("  Enter = 1")

    choice = input("Select mode [1-6]: ").strip() or "1"
    mapping = {
        "1": (None, 0),
        "2": ("seeker", 0),
        "3": ("seeker", 1),
        "4": ("hider", 0),
        "5": ("hider", 1),
        "6": ("hider", 2),
    }
    return mapping.get(choice, (None, 0))

def run_simulation(map_path: str = None, max_episodes: int = 0,
                   sim_speed: int = SIM_SPEED_DEFAULT,
                   stats_file: str = "stats/run_stats.json",
                   event_log_file: str = "stats/model_game_stats.jsonl",
                   play_mode: str | None = None,
                   play_index: int = 0) -> None:
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    if play_mode == "seeker":
        pygame.display.set_caption("Hide and Seek  |  Player Seeker")
    elif play_mode == "hider":
        pygame.display.set_caption("Hide and Seek  |  Player Hider")
    else:
        pygame.display.set_caption("Hide and Seek  |  baseline AI")
    clock  = pygame.time.Clock()

    env      = HideAndSeekEnv(map_path=map_path)
    renderer = Renderer(screen)

    persist = _load_persistent_stats(stats_file)
    recent_results = deque(persist["recent_results"], maxlen=20)
    recent_steps   = deque(persist["recent_steps"], maxlen=20)

    sim_speed = max(1, sim_speed)
    default_sim_speed = 1 if play_mode else sim_speed
    sim_speed = default_sim_speed
    stats = _build_hud_stats(persist, sim_speed)
    if play_mode:
        stats["mode"] = f"player:{play_mode}"
    running = True

    while running:
        # ── Reset ────────────────────────────────────────────────────────────
        env.reset()
        sim_speed = default_sim_speed
        current_ep = persist["episodes"] + 1
        stats["ep"] = current_ep
        stats["speed"] = f"x{sim_speed}"
        if max_episodes and current_ep > max_episodes:
            break

        seeker_ais = [BaselineSeeker(i) for i in range(env.NUM_SEEKERS)]
        hider_ais  = [BaselineHider(i)  for i in range(env.NUM_HIDERS)]
        player_seeker_idx, player_hider_idx = _resolve_player_indices(
            env, play_mode, play_index)
        player_hider_caught = False
        done       = False

        while not done and running:
            # ── Events ───────────────────────────────────────────────────────
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        done = True          # skip to next episode
                    elif event.key == pygame.K_SPACE:
                        pause_pov = _get_pov_agent(env, play_mode,
                                                   player_seeker_idx,
                                                   player_hider_idx)
                        if player_hider_caught:
                            pause_pov = None
                        _pause(
                            screen,
                            renderer,
                            env,
                            stats,
                            pause_pov,
                        )
                    elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                        if player_hider_caught:
                            continue
                        sim_speed = min(20, sim_speed + 1)
                        stats["speed"] = f"x{sim_speed}"
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        if player_hider_caught:
                            continue
                        sim_speed = max(1, sim_speed - 1)
                        stats["speed"] = f"x{sim_speed}"

            if not running:
                break

            # ── AI step ──────────────────────────────────────────────────────
            for _ in range(sim_speed):
                player_action = _get_player_action() if play_mode else ACTION_NOTHING
                cr = env.get_cover_rects()
                sa = [ai.get_action(env.seekers[i], env.hiders,
                            env.world, cr)
                    for i, ai in enumerate(seeker_ais)]
                ha = [ai.get_action(env.hiders[i], env.seekers,
                            env.covers, env.world)
                    for i, ai in enumerate(hider_ais)]

                if play_mode == "seeker" and player_seeker_idx is not None:
                    sa[player_seeker_idx] = player_action
                elif play_mode == "hider" and player_hider_idx is not None:
                    if not env.hiders[player_hider_idx].is_caught:
                        ha[player_hider_idx] = player_action

                _, _, done, _ = env.step(sa, ha)
                if (play_mode == "hider"
                        and player_hider_idx is not None
                        and env.hiders[player_hider_idx].is_caught
                        and not player_hider_caught):
                    player_hider_caught = True
                    sim_speed = 4
                    stats["speed"] = "x4"
                    stats["mode"] = "caught: spectator"
                if done:
                  break

            pov_agent = _get_pov_agent(env, play_mode, player_seeker_idx, player_hider_idx)
            if player_hider_caught:
                pov_agent = None
            renderer.render(
                env,
                stats,
                pov_agent=pov_agent,
            )
            clock.tick(FPS)

        # ── Episode over ─────────────────────────────────────────────────────
        if env.episode_done:
            episode_num = persist["episodes"] + 1
            persist["episodes"] += 1
            if env.winner == "seekers":
                persist["seeker_wins"] += 1
            else:
                persist["hider_wins"] += 1

            recent_results.append(env.winner)
            recent_steps.append(env.step_count)
            persist["recent_results"] = list(recent_results)
            persist["recent_steps"] = list(recent_steps)

            stats = _build_hud_stats(persist, sim_speed)
            if play_mode:
                stats["mode"] = f"player:{play_mode}"
            if player_hider_caught:
                stats["mode"] = "caught: spectator"
            pov_agent = _get_pov_agent(env, play_mode, player_seeker_idx, player_hider_idx)
            if player_hider_caught:
                pov_agent = None
            renderer.render(
                env,
                stats,
                pov_agent=pov_agent,
            )
            _wait_or_quit(2000)

            _save_persistent_stats(stats_file, persist)
            analysis = _build_episode_analysis(persist)
            append_stat(event_log_file, {
                "record_type": "game_episode",
                "episode": episode_num,
                "winner": env.winner,
                "steps": env.step_count,
                "caught_total": len(env.caught_hider_ids),
                "play_mode": play_mode or "baseline_ai",
                "play_index": play_index,
                "final_speed": sim_speed,
                "map_mode": "custom" if map_path else "randomized",
                "map_path": map_path,
                "seeker_wins_total": persist["seeker_wins"],
                "hider_wins_total": persist["hider_wins"],
                **analysis,
            })

    pygame.quit()
    print("\n=== Session summary ===")
    print(f"  Episodes:     {persist['episodes']}")
    print(f"  Seeker wins:  {persist['seeker_wins']}")
    print(f"  Hider  wins:  {persist['hider_wins']}")


def _pause(screen, renderer, env, stats, pov_agent=None) -> None:
    font    = pygame.font.SysFont(None, 36)
    overlay = font.render("PAUSED — press Space to resume", True, (220, 220, 220))
    while True:
        renderer.render(env, stats, pov_agent=pov_agent)
        rx = SCREEN_WIDTH  // 2 - overlay.get_width()  // 2
        ry = SCREEN_HEIGHT // 2 - overlay.get_height() // 2
        screen.blit(overlay, (rx, ry))
        pygame.display.flip()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_SPACE, pygame.K_ESCAPE):
                    return


def _wait_or_quit(ms: int) -> None:
    """Wait ms milliseconds but allow the window to be closed."""
    start = pygame.time.get_ticks()
    while pygame.time.get_ticks() - start < ms:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
        pygame.time.wait(30)


# ── Map editor ────────────────────────────────────────────────────────────────

def run_editor(map_path: str = "maps/default.json") -> None:
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Map Editor")
    from editor.map_editor import MapEditor
    MapEditor(screen, map_path).run()
    pygame.quit()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Hide-and-Seek Simulation")
    p.add_argument("--editor",   action="store_true",
                   help="Launch the map editor")
    p.add_argument("--map",      type=str,  default=None,
                   help="Path to a map JSON file")
    p.add_argument("--episodes", type=int,  default=0,
                   help="Max episodes to run (0 = unlimited)")
    p.add_argument("--sim-speed", type=int, default=SIM_SPEED_DEFAULT,
                   help="Simulation steps per rendered frame (higher=faster)")
    p.add_argument("--stats-file", type=str, default="stats/run_stats.json",
                   help="Path to persistent run stats JSON")
    p.add_argument("--event-log-file", type=str, default="stats/model_game_stats.jsonl",
                   help="JSONL file for episode/model tracking records")
    p.add_argument("--play", type=str, choices=["none", "seeker", "hider"], default="none",
                   help="Play as a seeker or hider with cone-limited vision")
    p.add_argument("--play-index", type=int, default=0,
                   help="Which seeker/hider index to control in play mode")
    args = p.parse_args()

    play_mode = None if args.play == "none" else args.play
    play_index = args.play_index
    sim_speed = args.sim_speed

    if not args.editor and args.play == "none":
        play_mode, play_index = _interactive_mode_selection()

    if play_mode:
        sim_speed = 1

    if args.editor:
        run_editor(args.map or "maps/default.json")
    else:
        run_simulation(map_path=args.map,
                       max_episodes=args.episodes,
                       sim_speed=sim_speed,
                       stats_file=args.stats_file,
                       event_log_file=args.event_log_file,
                       play_mode=play_mode,
                       play_index=play_index)


if __name__ == "__main__":
    main()
