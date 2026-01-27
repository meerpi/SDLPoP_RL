# test_async_env.py - Test AsyncVectorEnv with spawn context
import os
# Set before any imports that might touch SDL
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

from POP_multienv import make_multi_env


def main():
    print("Creating 2 async POPEnv instances with spawn context...")
    envs = make_multi_env(num_envs=2, headless=True)

    print("Resetting environments...")
    obs, info = envs.reset()
    print(f"Created {envs.num_envs} environments")
    print(f"Observation shapes: pixels={obs['pixels'].shape}, state={obs['state'].shape}")

    print("\nTaking 10 steps...")
    for i in range(10):
        actions = envs.action_space.sample()
        obs, rewards, terminated, truncated, info = envs.step(actions)
        print(f"Step {i}: rewards={rewards}")

    envs.close()
    print("\nAsync multi-env test complete!")


# REQUIRED for spawn context - code must be guarded
if __name__ == '__main__':
    main()
