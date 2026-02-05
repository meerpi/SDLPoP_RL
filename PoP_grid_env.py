from gymnasium import Env, spaces
import numpy as np
from ctypes import CDLL, c_int, c_short, c_byte, c_ubyte, byref, Structure
import ctypes
import ctypes.util
import os
import time

#directly copied from type.h(SDLPoP)
# AI outputs a single integer, wrapper handles key combos
ACT_RUN_LEFT = 0      # Hold LEFT, return immediately (continuous)
ACT_RUN_RIGHT = 1     # Hold RIGHT, return immediately (continuous)
ACT_CAREFUL_STEP = 2  # SHIFT + direction, wait for step complete
ACT_CROUCH = 3        # DOWN, wait for crouch complete
ACT_JUMP = 4          # UP, BLOCK until landing
ACT_INTERACT = 5      # SHIFT (context: grab/pickup/attack)
ACT_BLOCK = 6         # UP in combat (block stance)
ACT_JUMP_LEFT = 7     # UP + LEFT, block until landing
ACT_JUMP_RIGHT = 8    # UP + RIGHT, block until landing

# ============================================================
# KID ACTION STATES (from types.h)
# ============================================================
STATE_STAND = 0           # Ready for new input
STATE_RUN_JUMP = 1        # Running or in jump arc
STATE_HANG_CLIMB = 2      # Hanging/climbing
STATE_MIDAIR = 3          # Mid-air (jump peak)
STATE_FREEFALL = 4        # Falling
STATE_BUMPED = 5          # Hit a wall
STATE_HANG_STRAIGHT = 6   # Hanging straight down
STATE_TURN = 7            # Turning around
STATE_HURT = 99           # Taking damage

# States that block AI control (animation in progress)
LOCKED_STATES = {STATE_RUN_JUMP, STATE_HANG_CLIMB, STATE_MIDAIR, 
                 STATE_FREEFALL, STATE_BUMPED, STATE_HANG_STRAIGHT, 
                 STATE_TURN, STATE_HURT}

# ============================================================
# TILE DEFINITIONS
# ============================================================
TILE_EMPTY = 0
TILE_FLOOR = 1
TILE_SPIKE = 2
TILE_PILLAR = 3
TILE_GATE = 4
TILE_STUCK = 5
TILE_CLOSER = 6
TILE_DOORTOP_FLOOR = 7
TILE_BIGPILLAR_BOTTOM = 8
TILE_BIGPILLAR_TOP = 9
TILE_POTION = 10
TILE_LOOSE = 11
TILE_DOORTOP = 12
TILE_MIRROR = 13
TILE_DEBRIS = 14
TILE_OPENER = 15
TILE_LEVEL_DOOR_LEFT = 16
TILE_LEVEL_DOOR_RIGHT = 17
TILE_CHOMPER = 18
TILE_TORCH = 19
TILE_WALL = 20
TILE_SKELETON = 21
TILE_SWORD = 22
TILE_BALCONY_LEFT = 23
TILE_BALCONY_RIGHT = 24
TILE_LATTICE_PILLAR = 25
TILE_LATTICE_DOWN = 26
TILE_LATTICE_SMALL = 27
TILE_LATTICE_LEFT = 28
TILE_LATTICE_RIGHT = 29
TILE_TORCH_DEBRIS = 30

# Channel indices
CH_SOLIDS = 0
CH_PLATFORMS = 1
CH_DANGERS = 2
CH_INTERACTABLES = 3
CH_ENTITIES = 4

# Tile categories
SOLID_TILES = {TILE_WALL, TILE_BALCONY_LEFT, TILE_BALCONY_RIGHT, TILE_BIGPILLAR_TOP}
PLATFORM_TILES = {
    TILE_FLOOR, TILE_PILLAR, TILE_STUCK, TILE_DOORTOP_FLOOR,
    TILE_BIGPILLAR_BOTTOM, TILE_LOOSE, TILE_DEBRIS,
    TILE_LEVEL_DOOR_LEFT, TILE_LEVEL_DOOR_RIGHT,
    TILE_LATTICE_PILLAR, TILE_LATTICE_DOWN, TILE_LATTICE_SMALL,
    TILE_LATTICE_LEFT, TILE_LATTICE_RIGHT, TILE_TORCH_DEBRIS,
    TILE_CLOSER, TILE_OPENER, TILE_TORCH, TILE_GATE  # Gate handled specially in build_grid
}
INTERACTABLE_TILES = {TILE_OPENER, TILE_CLOSER, TILE_POTION, TILE_SWORD}

class CharStruct(Structure):
    """Character struct matching SDLPoP's char_type"""
    _fields_ = [
        ("frame", c_ubyte),
        ("x", c_ubyte),
        ("y", c_ubyte),
        ("direction", c_byte),  
        ("curr_col", c_byte),
        ("curr_row", c_byte),
        ("action", c_ubyte),     # Current action state
        ("fall_x", c_byte),
        ("fall_y", c_byte),
        ("room", c_ubyte),
        ("repeat", c_ubyte),
        ("charid", c_ubyte),
        ("sword", c_ubyte),
        ("alive", c_byte),
        ("curr_seq", ctypes.c_ushort),
    ]

class LinkType(Structure):
    """Room link struct"""
    _fields_ = [
        ("left", c_ubyte),
        ("right", c_ubyte),
        ("up", c_ubyte),
        ("down", c_ubyte),
    ]

class LevelType(Structure):
    """Level data struct"""
    _fields_ = [
        ("fg", c_ubyte * 720),
        ("bg", c_ubyte * 720),
        ("doorlinks1", c_ubyte * 256),
        ("doorlinks2", c_ubyte * 256),
        ("roomlinks", LinkType * 24),
        ("used_rooms", c_ubyte),
        ("roomxs", c_ubyte * 24),
        ("roomys", c_ubyte * 24),
        ("fill_1", c_ubyte * 15),
        ("start_room", c_ubyte),
        ("start_pos", c_ubyte),
        ("start_dir", c_byte),
        ("fill_2", c_ubyte * 4),
        ("guards_tile", c_ubyte * 24),
        ("guards_dir", c_ubyte * 24),
        ("guards_x", c_ubyte * 24),
        ("guards_seq_lo", c_ubyte * 24),
        ("guards_skill", c_ubyte * 24),
        ("guards_seq_hi", c_ubyte * 24),
        ("guards_color", c_ubyte * 24),
        ("fill_3", c_ubyte * 18),
    ]

class grid_obs:
    def __init__(self,level,kid,guard):
        self.level = level
        self.kid = kid
        self.guard = guard

    def get_room_grid(self,room):
        if room < 1 or room > 24:
            raise ValueError("Invalid room number")

        offset = (room - 1) * 30

        tiles = np.array(self.level.fg[offset:offset+30], dtype=np.uint8)
        modif = np.array(self.level.bg[offset:offset+30], dtype=np.uint8)
        return tiles, modif

    def build_grid(self):
        grid = np.zeros((5,3,10),dtype = np.uint8)
        room = self.kid.room
        if room < 1 or room > 24:
            return grid 
            
        tiles, modif = self.get_room_grid(room)

        for row in range(3):
            for col in range(10):
                pos = row * 10 + col
                tile_id = tiles[pos] & 0x1F
                tile_flags = tiles[pos] >> 5
                bg_val = modif[pos]

                if tile_id in SOLID_TILES:
                    grid[CH_SOLIDS, row, col] = 1
                
                if tile_id in PLATFORM_TILES:
                    if tile_id == TILE_GATE:
                        if bg_val >= 2:  # Gate is at least partially open
                            grid[CH_PLATFORMS, row, col] = 1
                        else:
                            grid[CH_SOLIDS, row, col] = 1  # Closed gate = solid
                    else:
                        grid[CH_PLATFORMS, row, col] = 1
                        # Loose floor: fg bit 5 = 0 means unstable
                        if tile_id == TILE_LOOSE and (tile_flags & 1) == 0:
                            grid[CH_INTERACTABLES, row, col] = 1
                
                if tile_id == TILE_SPIKE:
                    if bg_val > 0:
                        grid[CH_DANGERS, row, col] = 1
                    else:
                        grid[CH_PLATFORMS, row, col] = 1  # Retracted = walkable
                        
                if tile_id == TILE_CHOMPER:
                    if bg_val > 0:
                        grid[CH_DANGERS, row, col] = 1
                    else:
                        grid[CH_PLATFORMS, row, col] = 1  # Open = walkable
                
                if tile_id in INTERACTABLE_TILES:
                    grid[CH_INTERACTABLES, row, col] = 1
                
                if self.kid.curr_row == row and self.kid.curr_col == col:
                    grid[CH_ENTITIES, row, col] = 1  # 1 = Kid
                
                if (self.guard.room == room and 
                    self.guard.curr_row == row and 
                    self.guard.curr_col == col):
                    # If overlapping, use 3 (both). If just guard, use 2.
                    if grid[CH_ENTITIES, row, col] == 1:
                         grid[CH_ENTITIES, row, col] = 3 # Both
                    else:
                         grid[CH_ENTITIES, row, col] = 2 # 2 = Guard
        
        return grid
    
RL_ACTION_NONE = 0
RL_ACTION_LEFT = 1
RL_ACTION_RIGHT = 2
RL_ACTION_UP = 3
RL_ACTION_DOWN = 4
RL_ACTION_SHIFT = 5
RL_ACTION_UP_LEFT = 6      # Jump left
RL_ACTION_UP_RIGHT = 7     # Jump right
RL_ACTION_SHIFT_LEFT = 8   # Careful step left
RL_ACTION_SHIFT_RIGHT = 9  # Careful step right
RL_ACTION_SHIFT_UP = 10    
RL_ACTION_SHIFT_DOWN = 11
RL_ACTION_DOWN_LEFT = 12
RL_ACTION_DOWN_RIGHT = 13

class ActionExecutor:
    """Translates semantic actions to rl_action codes with state-locking"""
    
    MAX_WAIT_FRAMES = 100  # Safety limit
    ACTION_START_TIMEOUT = 10  # Frames to wait for action to start
    
    def __init__(self, lib, kid, rl_action, rl_kid_dead):
        self.lib = lib
        self.kid = kid
        self.rl_action = rl_action
        self.rl_kid_dead = rl_kid_dead
    
    def set_action(self, action_code):
        """Set the rl_action value for C code to decode"""
        self.rl_action.value = action_code
    
    def advance_frame(self):
        """Advance game by one frame"""
        self.lib.play_level_2()
    
    def wait_for_action_start(self, target_states, action_code, timeout=None):
        """Hold input and wait until Kid enters one of target_states, or timeout"""
        timeout = timeout or self.ACTION_START_TIMEOUT
        frames = 0
        while frames < timeout:
            self.set_action(action_code)  # Keep holding the input!
            self.advance_frame()
            frames += 1
            if self.rl_kid_dead.value == 1:
                return False
            if self.kid.action in target_states:
                return True  # Action started!
        return True  # Timeout - proceed anyway
    
    def wait_for_ready(self):
        """Block until Kid.action == 0 (standing) or dead. Release keys while waiting."""
        frames = 0
        while self.kid.action in LOCKED_STATES:
            self.set_action(RL_ACTION_NONE)  # Release input while waiting
            self.advance_frame()
            frames += 1
            if self.rl_kid_dead.value == 1 or frames >= self.MAX_WAIT_FRAMES:
                break
        self.set_action(RL_ACTION_NONE)
        return self.rl_kid_dead.value != 1
    
    def wait_for_ready_keep_input(self, action_code):
        """Block until ready, but KEEP HOLDING the input (for jumps to grab ledges)"""
        frames = 0
        while self.kid.action in LOCKED_STATES:
            self.set_action(action_code)  # Keep holding!
            self.advance_frame()
            frames += 1
            if self.rl_kid_dead.value == 1 or frames >= self.MAX_WAIT_FRAMES:
                break
        self.set_action(RL_ACTION_NONE)  # Release only after landing
        return self.rl_kid_dead.value != 1
    
    def execute(self, action):
        """Execute semantic action, return True if alive"""
        
        if action == ACT_RUN_LEFT:
            if self.kid.action in LOCKED_STATES:
                self.wait_for_ready()
            self.set_action(RL_ACTION_LEFT)
            self.advance_frame()
            return self.rl_kid_dead.value != 1
        
        elif action == ACT_RUN_RIGHT:
            if self.kid.action in LOCKED_STATES:
                self.wait_for_ready()
            self.set_action(RL_ACTION_RIGHT)
            self.advance_frame()
            return self.rl_kid_dead.value != 1
        
        elif action == ACT_CAREFUL_STEP:
            # SHIFT + direction, hold until turn/step starts
            code = RL_ACTION_SHIFT_LEFT if self.kid.direction == -1 else RL_ACTION_SHIFT_RIGHT
            self.wait_for_action_start({STATE_TURN, STATE_RUN_JUMP}, code)
            self.wait_for_ready()
            return self.rl_kid_dead.value != 1
        
        elif action == ACT_CROUCH:
            initial_action = self.kid.action
            frames = 0
            while frames < self.ACTION_START_TIMEOUT:
                self.set_action(RL_ACTION_DOWN)
                self.advance_frame()
                frames += 1
                if self.kid.action != initial_action or self.rl_kid_dead.value == 1:
                    break
            self.wait_for_ready()
            return self.rl_kid_dead.value != 1
        
        elif action == ACT_JUMP:
            self.wait_for_action_start({STATE_RUN_JUMP, STATE_MIDAIR, STATE_FREEFALL}, RL_ACTION_UP)
            self.wait_for_ready_keep_input(RL_ACTION_UP)  # Keep holding UP to grab ledges
            return self.rl_kid_dead.value != 1
        
        elif action == ACT_INTERACT:
            if self.kid.action in (STATE_MIDAIR, STATE_FREEFALL, STATE_RUN_JUMP):
                self.wait_for_action_start({STATE_HANG_CLIMB, STATE_HANG_STRAIGHT}, RL_ACTION_SHIFT)
                self.wait_for_ready()
            else:
                initial_action = self.kid.action
                frames = 0
                while frames < self.ACTION_START_TIMEOUT:
                    self.set_action(RL_ACTION_SHIFT)
                    self.advance_frame()
                    frames += 1
                    if self.kid.action != initial_action or self.rl_kid_dead.value == 1:
                        break
                self.set_action(RL_ACTION_NONE)
                self.wait_for_ready()
            return self.rl_kid_dead.value != 1
        
        elif action == ACT_BLOCK:
            # Combat block (UP), hold for a few frames
            for _ in range(3):
                self.set_action(RL_ACTION_UP)
                self.advance_frame()
            self.set_action(RL_ACTION_NONE)
            return self.rl_kid_dead.value != 1
        
        elif action == ACT_JUMP_LEFT:
            # UP+LEFT, hold until jump starts, keep holding to grab ledges
            self.wait_for_action_start({STATE_RUN_JUMP, STATE_MIDAIR, STATE_FREEFALL}, RL_ACTION_UP_LEFT)
            self.wait_for_ready_keep_input(RL_ACTION_UP_LEFT)
            return self.rl_kid_dead.value != 1
        
        elif action == ACT_JUMP_RIGHT:
            # UP+RIGHT, hold until jump starts, keep holding to grab ledges
            self.wait_for_action_start({STATE_RUN_JUMP, STATE_MIDAIR, STATE_FREEFALL}, RL_ACTION_UP_RIGHT)
            self.wait_for_ready_keep_input(RL_ACTION_UP_RIGHT)
            return self.rl_kid_dead.value != 1
        
        return True


class PoP_env(Env):
    def __init__(self,headless=False, max_steps=10000):

        super().__init__()
        self.headless = headless
        self.max_steps = max_steps
        os.environ['SDL_AUDIODRIVER'] = 'dummy'
        if headless:
            os.environ['SDL_VIDEODRIVER'] = 'dummy' 
        self.path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SDLPoP")
        os.chdir(self.path)
        self.lib = CDLL(os.path.join(self.path, "src/libSDLPoP.so"))

        self.rl_step_mode = c_int.in_dll(self.lib, "rl_step_mode")
        self.rl_action = c_int.in_dll(self.lib, "rl_action")
        self.start_level = c_int.in_dll(self.lib, "start_level")
        self.Kid = CharStruct.in_dll(self.lib, "Kid")

        self.rl_kid_dead = c_int.in_dll(self.lib, "rl_kid_dead")
        self.current_level = c_short.in_dll(self.lib, "current_level")
        self.hitp_curr = c_short.in_dll(self.lib, "hitp_curr")
        self.have_sword = c_short.in_dll(self.lib, "have_sword")
    

        self.control_x = c_byte.in_dll(self.lib, "control_x")      # -1=left, 0=none, 1=right
        self.control_y = c_byte.in_dll(self.lib, "control_y")      # -1=up, 0=none, 1=down
        self.control_shift = c_byte.in_dll(self.lib, "control_shift")  # 0=released, -1=held
    
        self.Kid = CharStruct.in_dll(self.lib, "Kid")
        self.Guard = CharStruct.in_dll(self.lib, "Guard")
        self.level = LevelType.in_dll(self.lib, "level")
        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(
                    low=0, high=255, shape=(5, 3, 10), dtype=np.uint8
                ),
                "state" : spaces.Box(low=0, high=1, shape=(7,), dtype=np.float32)
            }
        )
        self.action_space = spaces.Discrete(9)  # 9 semantic actions

        self.grid = grid_obs(self.level, self.Kid, self.Guard)
        self.executor = ActionExecutor(
            self.lib, self.Kid, 
            self.rl_action,
            self.rl_kid_dead
        )
        self.step_count = 0
        self.initialized = False
        
        # Reward state
        self.visited_rooms = set()
        self.room_visit_counts = {}
        self.steps_in_room = 0
        self.prev_room = None
        self.prev_hp = None
    def _get_state_vector(self, prev_action=0):
        return np.array([
            self.Kid.room / 24.0,
            self.Kid.x / 255.0,
            self.Kid.y / 255.0,
            self.hitp_curr.value / 10.0,
            self.current_level.value / 14.0,
            prev_action / 8.0,
            float(self.have_sword.value > 0),
        ], dtype=np.float32)

    def _get_info(self):
        """Returns more info for hopeful future help."""
        return {
            "room": self.Kid.room,
            "level": self.current_level.value,
            "hp": self.hitp_curr.value,
            "x": self.Kid.x,
            "y": self.Kid.y,
            "grid_x": self.Kid.curr_col,
            "grid_y": self.Kid.curr_row,
            "facing": self.Kid.direction,
            "action_state": self.Kid.action,
            "has_sword": self.have_sword.value,
            "alive": self.rl_kid_dead.value == 0
        }
    def reset(self, seed = None, options = None):
        super().reset(seed = seed)

        if not self.initialized:
            self.rl_step_mode.value = 1
            self.start_level.value = 1
            self.lib.pop_main()
            self.initialized = True
        
        else :
            self.lib.restore_room_after_quick_load()

        self.rl_step_mode.value = 1
        self.start_level.value = 1
        self.rl_kid_dead.value = 0
        self.step_count = 0
        self.prev_level = self.current_level.value # Track level for completion
        self.executor.set_action(RL_ACTION_NONE)
        
        # Reset reward state
        self.visited_rooms = {self.Kid.room}
        self.room_visit_counts = {self.Kid.room: 1}
        self.steps_in_room = 0
        self.prev_room = self.Kid.room
        self.prev_hp = self.hitp_curr.value

        obs = {
            "grid": self.grid.build_grid(),
            "state": self._get_state_vector(0)
        }
        return obs, self._get_info()

    def step(self, action):
        alive = self.executor.execute(action)
        self.step_count += 1
        current_room = self.Kid.room
        
        obs = {
            "grid": self.grid.build_grid(),
            "state": self._get_state_vector(action)
        }
        
        reward = 0.0
        
        # Survival bonus - reward staying alive
        if alive:
            reward += 0.01
        else:
            reward -= 5.0  # Reduced death penalty for fearless exploration
        
        # HP loss
        current_hp = self.hitp_curr.value
        if self.prev_hp is not None and current_hp < self.prev_hp:
            reward -= 0.5 * (self.prev_hp - current_hp)
        self.prev_hp = current_hp
        
        # New room bonus
        if current_room not in self.visited_rooms:
            reward += 10.0
            self.visited_rooms.add(current_room)
        
        # Stagnation in same room
        if current_room == self.prev_room:
            self.steps_in_room += 1
        else:
            self.steps_in_room = 0
            self.prev_room = current_room
        
        if self.steps_in_room > 500:
            reward -= 0.05
        
        # Loop detection - penalize revisiting rooms too often
        self.room_visit_counts[current_room] = self.room_visit_counts.get(current_room, 0) + 1
        if self.room_visit_counts[current_room] > 3:
            reward -= 0.5
        
        # Level completion
        if self.current_level.value > self.prev_level:
            reward += 100.0
            print(f"Level {self.prev_level} Completed!")
            self.prev_level = self.current_level.value
        
        terminated = not alive
        truncated = self.step_count >= self.max_steps
        
        return obs, reward, terminated, truncated, self._get_info()

    def close(self):
        pass 