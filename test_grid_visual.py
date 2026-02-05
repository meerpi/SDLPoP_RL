#!/usr/bin/env python3
"""
Play Prince of Persia with visual display.
Prints current tile, position, and grid tensor every second.
Press Ctrl+C to exit.
"""

import os
import sys
import time
from ctypes import CDLL, c_int, c_short, c_byte, c_ubyte, Structure
import ctypes
import numpy as np

# Tile definitions
TILE_NAMES = {
    0: "EMPTY", 1: "FLOOR", 2: "SPIKE", 3: "PILLAR", 4: "GATE",
    5: "STUCK", 6: "CLOSER", 7: "DOORTOP_FLOOR", 8: "BIGPILLAR_BOT",
    9: "BIGPILLAR_TOP", 10: "POTION", 11: "LOOSE", 12: "DOORTOP",
    13: "MIRROR", 14: "DEBRIS", 15: "OPENER", 16: "DOOR_L", 
    17: "DOOR_R", 18: "CHOMPER", 19: "TORCH", 20: "WALL",
    21: "SKELETON", 22: "SWORD", 23: "BALCONY_L", 24: "BALCONY_R",
    25: "LATTICE_PILLAR", 26: "LATTICE_DOWN", 27: "LATTICE_SMALL",
    28: "LATTICE_LEFT", 29: "LATTICE_RIGHT", 30: "TORCH_DEBRIS"
}

class CharStruct(Structure):
    _fields_ = [
        ("frame", c_ubyte), ("x", c_ubyte), ("y", c_ubyte),
        ("direction", c_byte), ("curr_col", c_byte), ("curr_row", c_byte),
        ("action", c_ubyte), ("fall_x", c_byte), ("fall_y", c_byte),
        ("room", c_ubyte), ("repeat", c_ubyte), ("charid", c_ubyte),
        ("sword", c_ubyte), ("alive", c_byte), ("curr_seq", ctypes.c_ushort),
    ]

class LinkType(Structure):
    _fields_ = [("left", c_ubyte), ("right", c_ubyte), ("up", c_ubyte), ("down", c_ubyte)]

class LevelType(Structure):
    _fields_ = [
        ("fg", c_ubyte * 720), ("bg", c_ubyte * 720),
        ("doorlinks1", c_ubyte * 256), ("doorlinks2", c_ubyte * 256),
        ("roomlinks", LinkType * 24), ("used_rooms", c_ubyte),
        ("roomxs", c_ubyte * 24), ("roomys", c_ubyte * 24),
        ("fill_1", c_ubyte * 15), ("start_room", c_ubyte),
        ("start_pos", c_ubyte), ("start_dir", c_byte),
        ("fill_2", c_ubyte * 4), ("guards_tile", c_ubyte * 24),
        ("guards_dir", c_ubyte * 24), ("guards_x", c_ubyte * 24),
        ("guards_seq_lo", c_ubyte * 24), ("guards_skill", c_ubyte * 24),
        ("guards_seq_hi", c_ubyte * 24), ("guards_color", c_ubyte * 24),
        ("fill_3", c_ubyte * 18),
    ]

def main():
    # Setup SDL to show window
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    # Don't set SDL_VIDEODRIVER - we want visual!
    
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SDLPoP")
    os.chdir(path)
    lib = CDLL(os.path.join(path, "src/libSDLPoP.so"))
    
    # Bind variables
    rl_step_mode = c_int.in_dll(lib, "rl_step_mode")
    start_level = c_int.in_dll(lib, "start_level")
    rl_kid_dead = c_int.in_dll(lib, "rl_kid_dead")
    Kid = CharStruct.in_dll(lib, "Kid")
    level = LevelType.in_dll(lib, "level")
    hitp_curr = c_short.in_dll(lib, "hitp_curr")
    
    # Controls for random actions
    control_x = c_byte.in_dll(lib, "control_x")
    control_y = c_byte.in_dll(lib, "control_y")
    control_shift = c_byte.in_dll(lib, "control_shift")
    rl_action = c_int.in_dll(lib, "rl_action")  # 0-13 action codes
    
    # Initialize game in RL step mode
    print("Starting Prince of Persia...")
    print("Random actions will be taken. Watch the Kid move!")
    print("Tile info will print every 0.5 seconds. Ctrl+C to exit.")
    print()
    
    rl_step_mode.value = 1  # RL step mode - we control frame advancement
    start_level.value = 1
    lib.pop_main()  # Initialize game
    
    # Main loop - print tile info periodically
    last_print = 0
    frame = 0
    
    # Warm up - skip intro animation
    print("Skipping intro...")
    for _ in range(200):
        lib.play_level_2()
    print("Ready!\n")
    
    action_names = ["NONE", "LEFT", "RIGHT", "UP", "DOWN", "SHIFT"]
    
    try:
        import random
        while True:
            # Take random action every 15 frames using rl_action (0-5)
            # 0=none, 1=left, 2=right, 3=up, 4=down, 5=shift
            if frame % 15 == 0:
                action = random.randint(0, 5)
                rl_action.value = action
            
            lib.play_level_2()
            frame += 1
            
            # Check if dead
            if rl_kid_dead.value == 1:
                print("\\n*** KID DIED! Restarting... ***\\n")
                lib.restore_room_after_quick_load()
                rl_kid_dead.value = 0
            
            now = time.time()
            if now - last_print >= 0.5:  # Print every 0.5 second
                last_print = now
                
                room = Kid.room
                row = Kid.curr_row
                col = Kid.curr_col
                pos = row * 10 + col
                
                if 1 <= room <= 24:
                    offset = (room - 1) * 30
                    tile_raw = level.fg[offset + pos]
                    tile_id = tile_raw & 0x1F
                    tile_flags = tile_raw >> 5
                    modifier = level.bg[offset + pos]
                    
                    tile_name = TILE_NAMES.get(tile_id, f"UNKNOWN({tile_id})")
                    
                    print(f"Act: {action_names[action]:6} | Room {room:2} | Pos ({row},{col}) | "
                          f"Tile: {tile_name:12} | x={Kid.x:3} action={Kid.action}")
                    
                    # Print mini grid for current room
                    print("  Row tiles: ", end="")
                    for c in range(10):
                        p = row * 10 + c
                        t = level.fg[offset + p] & 0x1F
                        marker = ">" if c == col else " "
                        print(f"{marker}{t:2}", end="")
                    print()
                    
            time.sleep(0.016)  # ~60 FPS
            
    except KeyboardInterrupt:
        print("\nExiting...")

if __name__ == "__main__":
    main()
