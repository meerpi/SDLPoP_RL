# test_single_env.py - Test single POPEnv before trying multi-env
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"

from POP_multienv import POPEnv

print("Creating single POPEnv...")
env = POPEnv(headless=True)

print("Calling reset()...")
obs, info = env.reset()
print(f"Observation: pixels={obs['pixels'].shape}, state={obs['state']}")

print("\nTaking 10 steps...")
for i in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Step {i}: reward={reward:.3f}, hp={info['hp']}, terminated={terminated}")
    if terminated:
        obs, info = env.reset()
        print("  -> Reset after death")

env.close()
print("\nDone!")
