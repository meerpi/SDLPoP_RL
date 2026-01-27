# test_reset.py - Test that reset() properly restores level state
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

from POP_multienv import POPEnv

print("Creating POPEnv...")
env = POPEnv(headless=True)

print("\n=== Initial state after creation ===")
obs, info = env.reset()
initial_hp = info['hp']
initial_state = obs['state'].copy()
print(f"HP: {initial_hp}, State: {initial_state}")

print("\n=== Running 1000 steps (may cause death/damage) ===")
import random
for i in range(1000):
    action = random.randint(0, 5)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated:
        print(f"  Kid died at step {i}")
        break
    if i % 200 == 0:
        print(f"  Step {i}: HP={info['hp']}, reward={reward:.3f}")

post_steps_hp = info['hp']
post_steps_state = obs['state'].copy()
print(f"\nAfter steps - HP: {post_steps_hp}, State: {post_steps_state}")

print("\n=== Calling reset() ===")
obs, info = env.reset()
reset_hp = info['hp']
reset_state = obs['state'].copy()
print(f"After reset - HP: {reset_hp}, State: {reset_state}")

print("\n=== Verification ===")
if reset_hp == initial_hp:
    print("✅ HP correctly reset to starting value")
else:
    print(f"❌ HP mismatch: expected {initial_hp}, got {reset_hp}")

# Check if Kid is alive (state[3] == 1.0)
if reset_state[3] == 1.0:
    print("✅ Kid is alive after reset")
else:
    print("❌ Kid is still dead!")

env.close()
print("\nDone!")
