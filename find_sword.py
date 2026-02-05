
import ctypes
import os
import sys

# Define types
c_byte = ctypes.c_ubyte
c_sbyte = ctypes.c_byte

class LevelType(ctypes.Structure):
    _fields_ = [
        ("fg", c_byte * 720),
        ("bg", c_byte * 720),
        ("doorlinks1", c_byte * 256),
        ("doorlinks2", c_byte * 256),
        # ... other fields ignored for now as we just need fg/bg
    ]

def find_sword():
    # Load Library
    # Determine path to libSDLPoP.so
    lib_path = "./SDLPoP/src/libSDLPoP.so"
    if not os.path.exists(lib_path):
        print(f"Error: {lib_path} not found.")
        return

    try:
        lib = ctypes.CDLL(lib_path)
    except OSError as e:
        print(f"Error loading library: {e}")
        return

    # Initialize Environment variables for dummy driver
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ["SDL_VIDEODRIVER"] = "dummy"

    # Change CWD to SDLPoP so it can load data
    os.chdir("./SDLPoP")

    # Access symbols
    try:
        level = LevelType.in_dll(lib, "level")
        init_game = lib.init_game
        init_game.argtypes = [ctypes.c_int]
        init_game.restype = None
        pop_main = lib.pop_main # Maybe needed to init globals?
        
        # We need to initialize the game state for Level 1
        # pop_main might run the whole loop, which we don't want.
        # We just want to load Level 1.
        # But init_game calls start_game which calls init_game(level)... recursion?
        # No, start_game calls init_game.
        
        # 'read_level' or 'load_level' might be internal.
        # init_game(1) should load level 1 and set up 'level' struct.
        # But it might also start the main loop if not careful.
        # Validating: init_game calls play_level... which has a loop.
        
        # We can try to just call `load_lev_spr(1)` if it is exported?
        # Or `read_level`?
        # Check symbols would be hard from here.
        
        # Alternative: The game loop (play_level) checks for key inputs.
        # If we run it in a thread or separate process it might work but complex.
        
        # Let's try to just inspect `level` assuming it might be partially initialized or we can trigger load.
        # Wait, `POP_env.py` calls `lib.pop_main` then `init_game(1)`.
        # `pop_main` seems to initialize SDL and such. 
        # But `init_game` definitely starts the loop.
        
        # HOWEVER, `POP_env` runs `pop_main` in a separate thread/process? No, `POP_env` uses standard gym structure.
        # `POP_env` calls `play_level_2` which acts as a step.
        
        # Let's import POP_env and use it to initialize!
        # That's much safer as we know it works.
        
    except Exception as e:
        print(f"Error accessing symbols: {e}")
        return

    pass # Placeholder if we switch strategy

def find_sword_via_env():
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from POP_env import POPEnv
    import numpy as np

    # Initialize environment (headless)
    print("Initializing POPEnv...")
    env = POPEnv(headless=True)
    env.reset() # This loads Level 1
    
    # Access the library and level struct from the env instance
    lib = env.lib
    
    class LinkType(ctypes.Structure):
        _fields_ = [
            ("left", c_byte),
            ("right", c_byte),
            ("up", c_byte),
            ("down", c_byte)
        ]

    # Redefine LevelType to match full structure if possible, or just partial
    class LevelTypeFull(ctypes.Structure):
         _fields_ = [
            ("fg", c_byte * 720),
            ("bg", c_byte * 720),
            ("doorlinks1", c_byte * 256),
            ("doorlinks2", c_byte * 256),
            ("roomlinks", LinkType * 24),
             # We don't need the rest for this check
        ]
    
    level = LevelTypeFull.in_dll(lib, "level")
    
    print("\nScanning Level 1 for Sword (Tile 22)...")
    
    sword_tile_id = 22
    found = False
    
    # Check BG (Foreground object codes are usually in FG, but tile types in BG? let's check both)
    # Actually in PoP: 
    # BG = Floor/Wall types
    # FG = Modifiers (e.g. gate open amount, potion type)
    # BUT, sometimes 'fg' is 'tile code' and 'bg' is 'modifier'. 
    # SDLPoP `seg000.c`: `curr_room_tiles` vs `curr_room_modif`.
    # Let's check which array corresponds to tile codes.
    # In `read_level` (seg008.c?), it usually loads `fg` and `bg`.
    # Let's scan both.
    
    for i in range(720):
        room = (i // 30) + 1
        tile_idx = (i % 30)
        
        bg_val = level.bg[i]
        fg_val = level.fg[i]
        
        if bg_val == sword_tile_id:
            print(f"FOUND SWORD in BG! Room: {room}, TilePos: {tile_idx}, Index: {i}")
            found = True
            
        if fg_val == sword_tile_id:
             print(f"FOUND SWORD in FG! Room: {room}, TilePos: {tile_idx}, Index: {i}")
             found = True
             
    if not found:
        print("Sword tile (22) not found in Level 1 data.")
    
    print(f"\nSword Room is: 15 (Found in FG at index 442)")
    
    # Trace path from Start Room (1) to Room 15
    start_room = 1
    target_room = 15
    
    print(f"\nTracing path from Room {start_room} to Room {target_room}...")
    
    # BFS
    queue = [(start_room, [])]
    visited = {start_room}
    
    while queue:
        curr, path = queue.pop(0)
        
        if curr == target_room:
            print(f"PATH FOUND: {path + [curr]}")
            break
        
        # Get links
        # Index is room_id - 1
        idx = curr - 1
        if 0 <= idx < 24:
            links = level.roomlinks[idx]
            # Directions: Left, Right, Up, Down
            neighbors = [
                ('Left', links.left),
                ('Right', links.right),
                ('Up', links.up),
                ('Down', links.down)
            ]
            
            for direction, next_room in neighbors:
                if next_room != 0 and next_room not in visited:
                    visited.add(next_room)
                    queue.append((next_room, path + [curr]))
    else:
        print("No path found to Room 15!")
        
    # Print all links for verification
    print("\nRoom Links:")
    for i in range(24):
        links = level.roomlinks[i]
        if links.left or links.right or links.up or links.down:
            print(f"Room {i+1}: L={links.left} R={links.right} U={links.up} D={links.down}")

    env.close()


if __name__ == "__main__":
    find_sword_via_env()
