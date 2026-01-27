# test_multienv.py
import os
os.environ["SDL_VIDEODRIVER"] = "dummy"

from POP_multienv import POPEnv
from gymnasium.vector import SyncVectorEnv

# Use SyncVectorEnv (same process) instead of AsyncVectorEnv (subprocess)
# AsyncVectorEnv crashes due to SDL initialization in subprocesses
def make_env():
    return POPEnv(headless=True)

envs = SyncVectorEnv([make_env for _ in range(2)])
obs, info = envs.reset()
print(f"Created {envs.num_envs} environments")
print(f"Observation shapes: pixels={obs['pixels'].shape}, state={obs['state'].shape}")

# Take a few steps
for i in range(10):
    actions = envs.action_space.sample()
    obs, rewards, terminated, truncated, info = envs.step(actions)
    print(f"Step {i}: rewards={rewards}")

envs.close()