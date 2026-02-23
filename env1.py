"""Prince of Persia RL Environment - Clean & Simple"""
from __future__ import annotations
from collections import deque

import os
import threading
import time
from ctypes import CDLL, POINTER, RTLD_GLOBAL, byref, cast, c_bool, c_byte, c_char_p, c_int, c_short, c_ubyte, c_ushort, c_uint64, c_void_p, create_string_buffer
import ctypes

import gymnasium as gym
import numpy as np
from gymnasium import spaces

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SDLPoP_DIR = os.path.join(ROOT_DIR, "SDLPoP")
LIB_PATH = os.path.join(SDLPoP_DIR, "libSDLPoP.so")

ACTION_MIN, ACTION_MAX = 0, 13
ACTION_COUNT = ACTION_MAX - ACTION_MIN + 1

TILE_EMPTY, TILE_FLOOR, TILE_SPIKE, TILE_PILLAR = 0, 1, 2, 3
TILE_GATE, TILE_STUCK, TILE_CLOSER, TILE_DOORTOP_FLOOR = 4, 5, 6, 7
TILE_BIGPILLAR_BOTTOM, TILE_BIGPILLAR_TOP, TILE_POTION, TILE_LOOSE = 8, 9, 10, 11
TILE_DOORTOP, TILE_MIRROR, TILE_DEBRIS, TILE_OPENER = 12, 13, 14, 15
TILE_LEVEL_DOOR_LEFT, TILE_LEVEL_DOOR_RIGHT, TILE_CHOMPER = 16, 17, 18
TILE_WALL, TILE_SKELETON, TILE_SWORD = 20, 21, 22

CH_WALLS, CH_PLATFORMS, CH_GATES_CLOSED, CH_GATES_OPEN = 0, 1, 2, 3
CH_DANGER_ACTIVE, CH_DANGER_INACTIVE, CH_PRESSURE, CH_LOOSE = 4, 5, 6, 7
CH_COLLECTIBLES, CH_EXIT, CH_KID, CH_GUARD = 8, 9, 10, 11
NUM_CHANNELS = 12

SOLID_TILES = {TILE_WALL, TILE_SKELETON, 23, 24, TILE_BIGPILLAR_TOP}
PLATFORM_TILES = {TILE_FLOOR, TILE_PILLAR, TILE_STUCK, TILE_DOORTOP_FLOOR, TILE_BIGPILLAR_BOTTOM,
                  TILE_DEBRIS, 25, 26, 27, 28, 29, 30, 19, TILE_DOORTOP, TILE_MIRROR}
COLLECTIBLE_TILES = {TILE_POTION, TILE_SWORD}
EXIT_TILES = {TILE_LEVEL_DOOR_LEFT, TILE_LEVEL_DOOR_RIGHT}
PRESSURE_TILES = {TILE_OPENER, TILE_CLOSER}


class CharStruct(ctypes.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [
        ("frame", c_ubyte), ("x", c_ubyte), ("y", c_ubyte), ("direction", c_byte),
        ("curr_col", c_byte), ("curr_row", c_byte), ("action", c_ubyte),
        ("fall_x", c_byte), ("fall_y", c_byte), ("room", c_ubyte),
        ("repeat", c_ubyte), ("charid", c_ubyte), ("sword", c_ubyte),
        ("alive", c_byte), ("curr_seq", c_ushort),
    ]


class LinkType(ctypes.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [("left", c_ubyte), ("right", c_ubyte), ("up", c_ubyte), ("down", c_ubyte)]


class LevelType(ctypes.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [
        ("fg", c_ubyte * 720), ("bg", c_ubyte * 720),
        ("doorlinks1", c_ubyte * 256), ("doorlinks2", c_ubyte * 256),
        ("roomlinks", LinkType * 24), ("used_rooms", c_ubyte),
        ("roomxs", c_ubyte * 24), ("roomys", c_ubyte * 24), ("fill_1", c_ubyte * 15),
        ("start_room", c_ubyte), ("start_pos", c_ubyte), ("start_dir", c_byte),
        ("fill_2", c_ubyte * 4), ("guards_tile", c_ubyte * 24), ("guards_dir", c_ubyte * 24),
        ("guards_x", c_ubyte * 24), ("guards_seq_lo", c_ubyte * 24), ("guards_skill", c_ubyte * 24),
        ("guards_seq_hi", c_ubyte * 24), ("guards_color", c_ubyte * 24), ("fill_3", c_ubyte * 18),
    ]


class GetData(ctypes.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [
        ("kid", CharStruct), ("guard", CharStruct), ("opp", CharStruct),
        ("level", LevelType), ("current_level", c_ushort),
        ("hitp_curr", c_ushort), ("have_sword", c_ushort),
        ("guardhp_curr", c_ushort), ("guardhp_max", c_ushort),
    ]

SCREEN_W = 320.0
MAX_FRAME = 255.0
MAX_SEQ = 65535.0


def _set_g_argv(lib, argv_list):
    """Set up fake argc/argv so the game thinks it was launched from CLI."""
    argv_buffers = []
    argv = (c_char_p * len(argv_list))()
    for i, s in enumerate(argv_list):
        buf = create_string_buffer(s.encode("utf-8"))
        argv_buffers.append(buf)
        argv[i] = cast(buf, c_char_p)
    c_int.in_dll(lib, "g_argc").value = len(argv_list)
    c_void_p.in_dll(lib, "g_argv").value = cast(argv, c_void_p).value
    return argv_buffers, argv


class GridObs:
    """Builds a multi-room observation grid (12ch, 9h, 30w) in a cross pattern."""
    _CENTER = (slice(3, 6), slice(10, 20))
    _UP     = (slice(0, 3), slice(10, 20))
    _DOWN   = (slice(6, 9), slice(10, 20))
    _LEFT   = (slice(3, 6), slice(0, 10))
    _RIGHT  = (slice(3, 6), slice(20, 30))

    def __init__(self, data: GetData):
        self.data = data
        self._fg = np.ctypeslib.as_array(data.level.fg)
        self._bg = np.ctypeslib.as_array(data.level.bg)

    def _encode_room(self, room_id: int, out: np.ndarray, row_sl: slice, col_sl: slice):
        """Write one room's tile data into the given sub-region of the grid."""
        if room_id < 1 or room_id > 24:
            return

        offset = (room_id - 1) * 30
        tiles = (self._fg[offset:offset + 30] & 0x1F).reshape(3, 10)
        modif = self._bg[offset:offset + 30].reshape(3, 10)

        sub = out[:, row_sl, col_sl]

        sub[CH_WALLS] = np.isin(tiles, list(SOLID_TILES))
        sub[CH_PLATFORMS] = np.isin(tiles, list(PLATFORM_TILES))

        gate_mask = tiles == TILE_GATE
        sub[CH_GATES_OPEN] = gate_mask & (modif >= 2)
        sub[CH_GATES_CLOSED] = gate_mask & (modif < 2)
        sub[CH_PLATFORMS] |= sub[CH_GATES_OPEN]

        spike_mask = tiles == TILE_SPIKE
        sub[CH_DANGER_ACTIVE] |= spike_mask

        chomper_mask = tiles == TILE_CHOMPER
        sub[CH_DANGER_ACTIVE] |= chomper_mask & (modif > 0)
        sub[CH_DANGER_INACTIVE] |= chomper_mask & (modif == 0)
        sub[CH_PLATFORMS] |= chomper_mask & (modif == 0)

        pressure_mask = np.isin(tiles, list(PRESSURE_TILES))
        sub[CH_PRESSURE] = pressure_mask
        sub[CH_PLATFORMS] |= pressure_mask

        sub[CH_LOOSE] = tiles == TILE_LOOSE
        sub[CH_PLATFORMS] |= sub[CH_LOOSE]
        sub[CH_COLLECTIBLES] = np.isin(tiles, list(COLLECTIBLE_TILES))
        sub[CH_EXIT] = np.isin(tiles, list(EXIT_TILES))

    def build_grid(self) -> np.ndarray:
        """Build the full 5-room cross-shaped observation grid around the kid."""
        grid = np.zeros((NUM_CHANNELS, 9, 30), dtype=np.uint8)
        room = self.data.kid.room
        if room < 1 or room > 24:
            return grid

        self._encode_room(room, grid, *self._CENTER)

        link = self.data.level.roomlinks[room - 1]
        if link.up:
            self._encode_room(link.up, grid, *self._UP)
        if link.down:
            self._encode_room(link.down, grid, *self._DOWN)
        if link.left:
            self._encode_room(link.left, grid, *self._LEFT)
        if link.right:
            self._encode_room(link.right, grid, *self._RIGHT)

        kid_row, kid_col = self.data.kid.curr_row, self.data.kid.curr_col
        if 0 <= kid_row < 3 and 0 <= kid_col < 10:
            grid[CH_KID, kid_row + 3, kid_col + 10] = 1

        guard = self.data.guard
        g_room = guard.room
        g_row, g_col = guard.curr_row, guard.curr_col
        if g_room >= 1 and 0 <= g_row < 3 and 0 <= g_col < 10:
            if g_room == room:
                grid[CH_GUARD, g_row + 3, g_col + 10] = 1
            elif link.left and g_room == link.left:
                grid[CH_GUARD, g_row + 3, g_col] = 1
            elif link.right and g_room == link.right:
                grid[CH_GUARD, g_row + 3, g_col + 20] = 1
            elif link.up and g_room == link.up:
                grid[CH_GUARD, g_row, g_col + 10] = 1
            elif link.down and g_room == link.down:
                grid[CH_GUARD, g_row + 6, g_col + 10] = 1

        return grid


class PoPEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, headless=True, visual_mode=False, max_steps=15000, start_room=None, start_pos=0):
        super().__init__()
        self.headless = headless
        self.visual_mode = visual_mode
        self.max_steps = max_steps
        self.start_room = start_room
        self.start_pos = start_pos
        self.frame_count = 0
        self.step_count = 0

        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_RENDER_DRIVER", "software")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

        os.chdir(SDLPoP_DIR)
        self.lib = CDLL(LIB_PATH, mode=RTLD_GLOBAL)

        self.lib.pop_main.argtypes = []
        self.lib.pop_main.restype = None
        self.lib.rl_inject_control.argtypes = [c_int, c_bool]
        self.lib.rl_inject_control.restype = None
        self.lib.rl_get_data.argtypes = [POINTER(GetData)]
        self.lib.rl_get_data.restype = None
        self.lib.rl_set_start_room.argtypes = [c_ubyte, c_ubyte, c_byte]
        self.lib.rl_set_start_room.restype = None
        self.lib.rl_sync_wait.argtypes = [c_int]
        self.lib.rl_sync_wait.restype = None
        self.lib.rl_init_sync.argtypes = []
        self.lib.rl_init_sync.restype = None

        self.lib.rl_init_sync()
        c_int.in_dll(self.lib, "RL_state").value = 1
        self.rl_request_restart_level = c_int.in_dll(self.lib, "rl_request_restart_level")
        self.pop_frame_counter = c_uint64.in_dll(self.lib, "pop_frame_counter")

        c_ubyte.in_dll(self.lib, "enable_info_screen").value = 0
        c_short.in_dll(self.lib, "start_level").value = 1

        self.data = GetData()
        self.grid = GridObs(self.data)

        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(low=0, high=1, shape=(NUM_CHANNELS, 9, 30), dtype=np.uint8),
            "state": spaces.Box(low=-1.0, high=1.0, shape=(13,), dtype=np.float32),
            "action_history": spaces.Box(low=0, high=ACTION_COUNT - 1, shape=(5,), dtype=np.int32),
        })

        self.initialized = False
        self._pop_thread = None
        self.prev_level = 0
        self.prev_hp = None
        self.prev_guard_hp = None
        self.sword_found = False
        self.sword_drawn = False
        self.post_sword_reset_done = False
        self.prev_room = None
        self.visited_rooms = set()
        self.frontier_rooms = set()
        self.visited_states = set()  # non-episodic: persists across episodes
        self.action_history = np.zeros(5, dtype=np.int32)

    def _refresh(self):
        """Pull latest game state from the C engine."""
        self.lib.rl_get_data(byref(self.data))

    def _press(self, action):
        """Hold down an action key."""
        self.lib.rl_inject_control(action, True)

    def _release(self, action):
        """Release an action key."""
        self.lib.rl_inject_control(action, False)

    def _wait_frames(self, frames):
        """Block until N game frames have elapsed (semaphore sync)."""
        self.lib.rl_sync_wait(frames)

    def _wait_until_alive(self, max_frames=600):
        """Advance frames until the kid is alive and in a valid room."""
        for _ in range(max_frames):
            self._wait_frames(1)
            self._refresh()
            if self.data.kid.alive != 0 and self.data.kid.room >= 1:
                return

    def _request_restart(self, level=1):
        """Ask the game loop to restart at the given level."""
        self.rl_request_restart_level.value = level
        for _ in range(30):
            self._wait_frames(1)
            if self.rl_request_restart_level.value < 0:
                return

    def _build_state(self):
        """Build the 13-float state vector: 7 base + 6 combat features."""
        kid = self.data.kid
        guard = self.data.guard

        base = [
            min(int(kid.room), 24) / 24.0,
            min(int(self.data.hitp_curr), 10) / 10.0,
            min(int(self.data.current_level), 15) / 15.0,
            1.0 if kid.direction == 0 else 0.0,
            1.0 if self.data.have_sword else 0.0,
            min(int(kid.curr_col), 9) / 9.0,
            min(int(kid.curr_row), 2) / 2.0,
        ]

        dx = (int(guard.x) - int(kid.x)) / SCREEN_W
        same_dir = float(guard.direction == kid.direction)
        guard_seq = int(guard.curr_seq) / MAX_SEQ
        guard_frame = int(guard.frame) / MAX_FRAME
        kid_frame = int(kid.frame) / MAX_FRAME
        anim_lock = float(kid.action != 0)
        combat = [dx, same_dir, guard_seq, guard_frame, kid_frame, anim_lock]

        return np.array(base + combat, dtype=np.float32)

    def _get_info(self):
        """Return the info dict exposed to the agent/logger."""
        room = int(self.data.kid.room)
        guard_present = (int(self.data.guard.room) == room and int(self.data.guardhp_max) > 0)
        return {
            "room": room,
            "level": int(self.data.current_level),
            "hp": int(self.data.hitp_curr),
            "have_sword": int(self.data.have_sword > 0),
            "guard_hp": int(self.data.guardhp_curr) if guard_present else -1,
            "guard_hp_max": int(self.data.guardhp_max) if guard_present else 0,
            "kid_sword_drawn": int(self.data.kid.sword == 2),
            "grid_x": int(self.data.kid.curr_col),
            "grid_y": int(self.data.kid.curr_row),
            "alive": self.data.kid.alive != 0,
            "visited_rooms_count": len(self.visited_rooms),
            "visited_tiles_count": len(self.visited_states),
        }

    def reset(self, seed=None, options=None):
        """Reset the episode — restart level, wait for kid to be ready."""
        super().reset(seed=seed)

        if hasattr(self, "_held_action") and self._held_action != 0:
            self._release(self._held_action)
        self._held_action = 0

        if not self.initialized:
            prince_exe = os.path.abspath(os.path.join(SDLPoP_DIR, "prince"))
            self._argv_keepalive = _set_g_argv(self.lib, [prince_exe])
            self._pop_thread = threading.Thread(target=self.lib.pop_main, name="pop_main", daemon=True)
            self._pop_thread.start()
            time.sleep(0.1)
            if self.headless:
                c_int.in_dll(self.lib, "rl_headless").value = 1
            self.initialized = True
        else:
            self._request_restart(level=1)

        self._wait_until_alive()

        for _ in range(120):
            self._wait_frames(1)
            self._refresh()
            if self.data.kid.action == 0:
                break

        if self.start_room is not None:
            self.lib.rl_set_start_room(self.start_room, self.start_pos, 0)
            self._wait_frames(3)

        self._refresh()
        self.frame_count = 0
        self.step_count = 0
        self.prev_level = int(self.data.current_level)
        self.prev_hp = int(self.data.hitp_curr)
        self.prev_guard_hp = None
        self.sword_found = self.data.have_sword > 0
        self.sword_drawn = self.data.kid.sword == 2
        self.post_sword_reset_done = False
        self.prev_room = int(self.data.kid.room)
        
        start_room = int(self.data.kid.room)
        self.visited_rooms = {start_room}
        self.frontier_rooms = {start_room}
        self.visited_states = set()
        self.recent_positions = deque(maxlen=50)
        self.action_history = np.zeros(5, dtype=np.int32)
        self._held_action = 0

        return {"grid": self.grid.build_grid(), "state": self._build_state(), "action_history": self.action_history.copy()}, self._get_info()

    def _neighbors(self, room):
        """Return list of connected room IDs for the given room."""
        if room < 1 or room > 24:
            return []
        link = self.data.level.roomlinks[room - 1]
        return [r for r in (link.left, link.right, link.up, link.down) if r != 0]

    def _update_frontier(self, new_room):
        """Track room discovery and return frontier-based exploration reward."""
        if new_room in self.visited_rooms:
            return 0.0

        self.visited_rooms.add(new_room)
        unexplored = [r for r in self._neighbors(new_room) if r not in self.visited_rooms]
        frontier_gain = len(unexplored)

        if frontier_gain > 0:
            self.frontier_rooms.add(new_room)

        self.frontier_rooms -= {
            r for r in self.frontier_rooms
            if all(n in self.visited_rooms for n in self._neighbors(r))
        }

        return 15.0 * frontier_gain

    def step(self, action):
        """Execute one action, advance 15 game frames, return (obs, reward, term, trunc, info)."""
        prev = self._held_action
        if prev != 0 and prev != action:
            self._release(prev)
        if action != 0 and action != prev:
            self._press(action)
        self._held_action = action

        start_frame = self.pop_frame_counter.value
        self._wait_frames(15)
        frames_elapsed = self.pop_frame_counter.value - start_frame

        self._refresh()
        self.frame_count += frames_elapsed
        self.step_count += 1

        self.action_history = np.roll(self.action_history, -1)
        self.action_history[-1] = action

        obs = {"grid": self.grid.build_grid(), "state": self._build_state(), "action_history": self.action_history.copy()}

        reward = 0.0
        room = int(self.data.kid.room)
        hp = int(self.data.hitp_curr)
        level = int(self.data.current_level)
        alive = self.data.kid.alive != 0

        if not alive:
            reward -= 20.0
            if self._held_action != 0:
                self._release(self._held_action)
                self._held_action = 0

        hp_loss_flag = int(hp < self.prev_hp) if self.prev_hp is not None else 0
        if self.prev_hp is not None and hp < self.prev_hp:
            reward -= 0.5 * (self.prev_hp - hp)
        self.prev_hp = hp

        curiosity_state = (room, int(self.data.kid.curr_col), int(self.data.kid.curr_row), hp_loss_flag, int(self.data.have_sword > 0))
        if curiosity_state not in self.visited_states:
            reward += 1.0
            self.visited_states.add(curiosity_state)

        pos = (room, int(self.data.kid.curr_col), int(self.data.kid.curr_row))
        self.recent_positions.append(pos)

        if self.data.have_sword and not self.sword_found:
            reward += 100.0
            self.sword_found = True

        if self.data.have_sword and not self.post_sword_reset_done:
            self.visited_rooms = {room}
            self.frontier_rooms = {room}
            self.post_sword_reset_done = True

        guard_hp = int(self.data.guardhp_curr)
        guard_in_room = (int(self.data.guard.room) == room and int(self.data.guardhp_max) > 0)

        if guard_in_room:
            kid_sword_drawn = self.data.kid.sword == 2
            if kid_sword_drawn and not self.sword_drawn:
                reward += 15.0
            self.sword_drawn = kid_sword_drawn

            if self.prev_guard_hp is not None and self.prev_guard_hp > 0 and guard_hp < self.prev_guard_hp:
                damage = self.prev_guard_hp - guard_hp
                reward += 10.0 * damage
            if self.prev_guard_hp is not None and self.prev_guard_hp > 0 and guard_hp == 0:
                reward += 300.0
            self.prev_guard_hp = guard_hp
        else:
            self.prev_guard_hp = None
            self.sword_drawn = False

        if level > self.prev_level:
            reward += 500.0
            self.prev_level = level

        if room != self.prev_room:
            if alive:
                reward += self._update_frontier(room)
            self.prev_room = room

        terminated = not alive
        truncated = self.step_count >= self.max_steps

        return obs, reward, terminated, truncated, self._get_info()

    def close(self):
        pass


class FrameStackWrapper(gym.Wrapper):
    def __init__(self, env, n_frames=5, warmup_steps=3):
        super().__init__(env)
        self.n_frames = n_frames
        self.warmup_steps = warmup_steps
        orig = env.observation_space["grid"].shape
        stacked = (orig[0] * n_frames, orig[1], orig[2])
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(low=0, high=1, shape=stacked, dtype=np.uint8),
            "state": env.observation_space["state"],
            "action_history": env.observation_space["action_history"],
        })
        self.frames = []

    def _stack(self, obs):
        return {"grid": np.concatenate(self.frames, axis=0), "state": obs["state"], "action_history": obs["action_history"]}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames = [obs["grid"].copy() for _ in range(self.n_frames)]
        for _ in range(self.warmup_steps):
            obs, _, _, _, info = self.env.step(0)
            self.frames.append(obs["grid"].copy())
            self.frames = self.frames[-self.n_frames:]
        return self._stack(obs), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self.frames.append(obs["grid"].copy())
        self.frames = self.frames[-self.n_frames:]
        return self._stack(obs), reward, term, trunc, info
