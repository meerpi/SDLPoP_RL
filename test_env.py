#!/usr/bin/env python3
"""
Quick test of POPEnv to verify it works before training.
"""
import sys
sys.path.insert(0, '/home/meerpi/curr_project/prince of persia')

from POP_env import POPEnv
import random

print("Creating environment...")
env = POPEnv()

print("Testing reset...")
obs, info = env.reset()
print(f"  Obs pixels shape: {obs['pixels'].shape}")
print(f"  Obs state: {obs['state']}")
print(f"  Info: {info}")

print("\nTesting 100 random steps...")
total_reward = 0
for i in range(10000):
    action = random.randint(0, 5)
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    
    if i % 20 == 0:
        print(f"  Step {i}: action={action}, reward={reward:.3f}, hp={info['hp']}")
    
    if terminated:
        print(f"  DIED at step {i}! Resetting...")
        obs, info = env.reset()

print(f"\nTotal reward: {total_reward:.2f}")
print("Environment test PASSED!")
env.close()
