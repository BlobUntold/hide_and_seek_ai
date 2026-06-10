import pygame

from game.environment import HideAndSeekEnv
from ai.baseline_seeker import BaselineSeeker
from ai.baseline_hider import BaselineHider
from rl_env import HideAndSeekRLEnv


def main() -> None:
    pygame.init()

    env = HideAndSeekEnv()
    env.reset()

    seeker_ais = [BaselineSeeker(i) for i in range(2)]
    hider_ais = [BaselineHider(i) for i in range(3)]

    done = False
    for step in range(200):
        cover_rects = env.get_cover_rects()
        seeker_actions = [
            ai.get_action(env.seekers[i], env.hiders, env.world, cover_rects)
            for i, ai in enumerate(seeker_ais)
        ]
        hider_actions = [
            ai.get_action(env.hiders[i], env.seekers, env.covers, env.world)
            for i, ai in enumerate(hider_ais)
        ]
        _, _, done, _ = env.step(seeker_actions, hider_actions)
        if done:
            print(f"Episode finished at step {step}, winner={env.winner}")
            break

    if not done:
        print("200 steps completed fine, no crash")

    rl = HideAndSeekRLEnv("seeker", 0)
    obs = rl.reset()
    assert len(obs) == 23, f"Unexpected obs length: {len(obs)}"
    _, reward, _, _ = rl.step(3)
    print(f"RL wrapper step ok, reward={reward:.3f}")

    pygame.quit()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
