#!/usr/bin/env python3
"""
test_random.py - Test RL API with random actions
"""
import random
import os
from ctypes import CDLL, c_int, c_uint, Structure, POINTER, byref

# Mirror the C struct
class RLState(Structure):
    _fields_ = [
        ("kid_x", c_int),
        ("kid_y", c_int),
        ("kid_room", c_int),
        ("kid_alive", c_int),
        ("kid_action", c_int),
        ("kid_frame", c_int),
        ("hp_curr", c_int),
        ("hp_max", c_int),
        ("current_level", c_int),
        ("frame_count", c_uint)
    ]

# Load the shared library
if os.path.exists("./SDLPoP/src/libSDLPoP.so"):
    lib = CDLL("./SDLPoP/src/libSDLPoP.so")
else:
    # Fallback if running from inside SDLPoP or if file is elsewhere
    lib = CDLL("./src/libSDLPoP.so")

# Set up function signatures
lib.rl_init.argtypes = [c_int, c_int]
lib.rl_init.restype = c_int

lib.rl_step.argtypes = [c_int]
lib.rl_step.restype = c_int

lib.rl_get_state.argtypes = [POINTER(RLState)]
lib.rl_get_state.restype = None

lib.rl_reset.argtypes = [c_int]
lib.rl_reset.restype = None

# Action constants
RL_ACTION_NONE = 0
RL_ACTION_LEFT = 1
RL_ACTION_RIGHT = 2
RL_ACTION_UP = 3
RL_ACTION_DOWN = 4
RL_ACTION_SHIFT = 5

# Initialize level 1, with window (headless=0)
print("Initializing game...")
lib.rl_init(1, 0)

# Random actions forever - press Ctrl+C to stop
print("Running random actions... (Ctrl+C to stop)")
i = 0
while True:
    action = random.randint(0, 5)
    dead = lib.rl_step(action)
    
    if dead:
        print(f"Died at frame {i}! Resetting...")
        lib.rl_reset(1)  # Reset to level 1
    
    if i % 100 == 0:
        print(f"Frame {i}...")
    
    i += 1
print("Done!")
