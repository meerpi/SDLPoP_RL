
import random
import os
from ctypes import CDLL, c_int, c_short, c_byte, c_char_p, Structure

os.chdir(os.path.dirname(os.path.abspath(__file__)))

frames_dir = "rl_frames"
os.makedirs(frames_dir, exist_ok=True)

class CharType(Structure):
    _fields_ = [
        ("x", c_short),
        ("y", c_short),
        ("room", c_byte),
        ("curr_col", c_byte),
        ("curr_row", c_byte),
        ("direction", c_byte),
        ("alive", c_short),
        ("action", c_short),
        ("frame", c_short),
    ]

lib = CDLL("./src/libSDLPoP.so")

rl_step_mode = c_int.in_dll(lib, "rl_step_mode")
rl_action = c_int.in_dll(lib, "rl_action")
rl_kid_dead = c_int.in_dll(lib, "rl_kid_dead")
start_level = c_int.in_dll(lib, "start_level")

# Access game state
Kid = CharType.in_dll(lib, "Kid")
hitp_curr = c_int.in_dll(lib, "hitp_curr")
hitp_max = c_int.in_dll(lib, "hitp_max")

lib.rl_save_frame.argtypes = [c_char_p]
lib.rl_save_frame.restype = None

RL_ACTION_NONE  = 0
RL_ACTION_LEFT  = 1
RL_ACTION_RIGHT = 2
RL_ACTION_UP    = 3
RL_ACTION_DOWN  = 4
RL_ACTION_SHIFT = 5

print("Initializing game...")
rl_step_mode.value = 1
start_level.value = 1
lib.pop_main()

saved_count = 0
for i in range(10000): 
    rl_action.value = random.randint(0, 5)
    lib.play_level_2()
    
    if i % 100 == 0:
        filename = f"{frames_dir}/frame_{i:05d}.png"
        lib.rl_save_frame(filename.encode('utf-8'))
        saved_count += 1
        print(f"Saved {filename} - Kid: x={Kid.x}, y={Kid.y}, HP={hitp_curr.value}")
    
    if rl_kid_dead.value:
        print(f"DIED at frame {i}! Auto-reset...")

print(f"\nDone! Saved {saved_count} frames to {frames_dir}/")
