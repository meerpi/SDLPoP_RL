# test_reset_death.py - Test reset after death
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

from POP_multienv import POPEnv

print("Creating POPEnv...")
env = POPEnv(headless=True)

obs, info = env.reset()
print(f"Initial: HP={info['hp']}, alive={obs['state'][3]}")

print("\nRunning until death (max 5000 steps)...")
import random
deaths = 0
for i in range(5000):
    action = random.randint(0, 5)
    obs, reward, terminated, truncated, info = env.step(action)
    
    if terminated:
        deaths += 1
        print(f"\n=== Death #{deaths} at step {i} ===")
        print(f"Before reset: HP={info['hp']}, alive={obs['state'][3]}")
        
        # Reset and verify
        obs, info = env.reset()
        print(f"After reset:  HP={info['hp']}, alive={obs['state'][3]}")
        
        if obs['state'][3] == 1.0 and info['hp'] == 3:
            print("✅ Reset successful!")
        else:
            print("❌ Reset failed!")
            break
        
        if deaths >= 3:
            print("\n3 deaths tested, stopping.")
            break

env.close()
print("\nTest complete!")
