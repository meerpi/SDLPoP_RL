# test_async_env.py - Test AsyncVectorEnv with 4 VISUAL POP environments
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gymnasium.vector import AsyncVectorEnv


def make_pop_env_thunk(seed, headless=False):
    """Create a thunk for AsyncVectorEnv."""
    def thunk():
        from POP_env import POPEnv
        env = POPEnv(headless=headless)
        env.reset(seed=seed)
        return env
    return thunk


def main():
    num_envs = 4
    print(f"Creating {num_envs} VISUAL POPEnv instances (4 game windows!)...")
    envs = AsyncVectorEnv(
        [make_pop_env_thunk(seed=i, headless=False) for i in range(num_envs)],
        context="spawn"
    )

    print("Resetting environments...")
    obs, info = envs.reset()
    print(f"Created {envs.num_envs} environments with visual display!")
    print(f"States: rooms={obs['state'][:, 2]}")

    print("\nTaking 500 steps (watch the 4 windows!)...")
    for i in range(50000):
        actions = [envs.single_action_space.sample() for _ in range(num_envs)]
        obs, rewards, terminated, truncated, info = envs.step(actions)
        done = terminated | truncated
        if done.any():
            print(f"Step {i}: DEATH in env(s) {done.nonzero()[0].tolist()}!")
        elif i % 100 == 0:
            print(f"Step {i}: rooms={obs['state'][:, 2]}")

    envs.close()
    print("\n4-env visual test complete!")


# REQUIRED for spawn context - code must be guarded
if __name__ == '__main__':
    main()
