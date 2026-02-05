
import ctypes
import os
import sys
import threading
import time

# Define the Kid structure matching the C code
class KidStruct(ctypes.Structure):
    _fields_ = [
        ("frame", ctypes.c_ubyte),
        ("x", ctypes.c_ubyte),
        ("y", ctypes.c_ubyte),
        ("direction", ctypes.c_byte),
        ("curr_col", ctypes.c_byte),
        ("curr_row", ctypes.c_byte),
        ("action", ctypes.c_ubyte),
        ("fall_x", ctypes.c_byte),
        ("fall_y", ctypes.c_byte),
        ("room", ctypes.c_ubyte),
        ("repeat", ctypes.c_ubyte),
        ("charid", ctypes.c_ubyte),
        ("sword", ctypes.c_ubyte),
        ("alive", ctypes.c_byte),
        ("curr_seq", ctypes.c_ushort),
    ]

class GameTracker:
    def __init__(self):
        # Locate the SDLPoP directory
        # Assuming we are in the parent directory or same directory as POP_env.py
        # Adjust this path logic as needed based on where the script is run
        base_dir = os.path.dirname(os.path.abspath(__file__))
        sdlpop_dir = os.path.join(base_dir, "SDLPoP")
        
        if not os.path.exists(sdlpop_dir):
            print(f"Error: Could not find SDLPoP directory at {sdlpop_dir}")
            sys.exit(1)
            
        # Change CWD to SDLPoP so it can find assets
        print(f"Changing working directory to {sdlpop_dir}")
        os.chdir(sdlpop_dir)
        
        lib_path = os.path.join("src", "libSDLPoP.so")
        if not os.path.exists(lib_path):
             print(f"Error: Could not find shared library at {lib_path}")
             sys.exit(1)

        print(f"Loading library: {lib_path}")
        self.lib = ctypes.CDLL(lib_path)
        
        # Access the Kid global variable
        try:
            self.Kid = KidStruct.in_dll(self.lib, "Kid")
            # We also need access to rl_step_mode to ensure it's 0
            self.rl_step_mode = ctypes.c_int.in_dll(self.lib, "rl_step_mode")
        except Exception as e:
            print(f"Error accessing DLL variables: {e}")
            sys.exit(1)

    def start(self):
        # Ensure standard game loop behavior
        self.rl_step_mode.value = 0
        
        # Start tracking thread
        tracker_thread = threading.Thread(target=self.track_room, daemon=True)
        tracker_thread.start()
        
        print("Starting game... Check console for Room IDs.")
        # Start game main loop (this blocks until game exit)
        self.lib.pop_main()

    def track_room(self):
        last_room = -1
        while True:
            current_room = self.Kid.room
            if current_room != last_room:
                 print(f"Entered Room: {current_room}")
                 last_room = current_room
            
            # Check periodically
            time.sleep(0.1)

if __name__ == "__main__":
    tracker = GameTracker()
    tracker.start()
