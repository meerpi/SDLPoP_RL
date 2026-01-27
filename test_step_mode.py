#!/usr/bin/env python3
"""
test_step_mode.py - Test RL step mode with random actions
Now with frame limiting and death detection!
"""
import random
import os
from ctypes import CDLL, c_int

# Change to SDLPoP directory so game can find data files
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Load the shared library
lib = CDLL("./src/libSDLPoP.so")

# Access the global variables for step mode
rl_step_mode = c_int.in_dll(lib, "rl_step_mode")
rl_action = c_int.in_dll(lib, "rl_action")
rl_kid_dead = c_int.in_dll(lib, "rl_kid_dead")
start_level = c_int.in_dll(lib, "start_level")

# Action constants (must match seg003.c)
RL_ACTION_NONE  = 0
RL_ACTION_LEFT  = 1
RL_ACTION_RIGHT = 2
RL_ACTION_UP    = 3
RL_ACTION_DOWN  = 4
RL_ACTION_SHIFT = 5

print("Enabling step mode...")
rl_step_mode.value = 1

# Set starting level (skip title screen)
start_level.value = 1

print("Calling pop_main() - will return after first frame...")
lib.pop_main()

print("Game initialized! Running random actions...")
print("Press Ctrl+C to stop")
print("(Speed is now limited to game FPS)")

frame = 0
deaths = 0
try:
    while True:
        # Set random action
        rl_action.value = random.randint(0, 5)
        
        # Run one frame
        lib.play_level_2()
        
        # Check if Kid died
        if rl_kid_dead.value == 1:
            deaths += 1
            print(f"Kid died! (death #{deaths} at frame {frame})")
            # Reset by calling pop_main again
            # For now, just continue - let the game handle the reset
            rl_kid_dead.value = 0
        
        frame += 1
        if frame % 500 == 0:
            print(f"Frame {frame}, deaths: {deaths}")
except KeyboardInterrupt:
    print(f"\nStopped at frame {frame}, total deaths: {deaths}")
