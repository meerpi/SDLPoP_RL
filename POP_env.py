from gymnasium import Env, spaces
import numpy as np
from ctypes import CDLL, c_int, c_short
import os
import time
import ctypes.util
import sys
import cv2
import mediapy as media

class DummyVecEnv:
    """
    Minimal VectorEnv-like wrapper for a single environment.
    Preserves SDL display by running directly in main thread without any wrapping.
    """
    def __init__(self, env):
        self.env = env
        self.num_envs = 1
        self.single_observation_space = env.observation_space
        self.single_action_space = env.action_space
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.needs_reset = False
        
    def reset(self, seed=None, options=None):
        # Handle list of seeds (VectorEnv interface)
        if isinstance(seed, list):
            seed = seed[0] if seed else None
        obs, info = self.env.reset(seed=seed, options=options)
        # Wrap in batch dimension
        if isinstance(obs, dict):
            obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
        else:
            obs = np.expand_dims(obs, 0)
        return obs, info
    
    def step(self, actions):
        if self.needs_reset:
            # Lazy reset: Ignore action, reset env, return initial obs
            obs, info = self.env.reset()
            self.needs_reset = False
            
            # Wrap in batch dimension
            if isinstance(obs, dict):
                obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
            else:
                obs = np.expand_dims(obs, 0)
            
            # Return as a valid step with 0 reward and done=False
            # This consumes one timestep in the rollout for the reset
            return obs, np.array([0.0]), np.array([False]), np.array([False]), info

        action = actions[0] if hasattr(actions, '__len__') else actions
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        if terminated or truncated:
            self.needs_reset = True
            # Return terminal obs, do NOT auto-reset yet

        # Wrap in batch dimension
        if isinstance(obs, dict):
            obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
        else:
            obs = np.expand_dims(obs, 0)
            
        return obs, np.array([reward]), np.array([terminated]), np.array([truncated]), info
    
    def close(self):
        self.env.close()


class POPEnv(Env):

    def __init__(self, headless: bool = False, save_video: bool = False, video_path: str = ".", max_steps: int = 10000):
        super(POPEnv, self).__init__()
        
        self.headless = headless
        self.save_video = save_video
        self.video_path = video_path
        self.video_writer = None
        self.reset_count = 0
        
        os.environ["SDL_AUDIODRIVER"] = "dummy"
        
        if headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        
        self.path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SDLPoP")
        
        # REQUIRED: Change CWD to SDLPoP directory so it can find data/ assets (sprites, icons)
        os.chdir(self.path)
        
        lib_path = os.path.join(self.path, "src/libSDLPoP.so")
        self.lib = CDLL(lib_path)

        try:
            libc_path = ctypes.util.find_library("c")
            if libc_path:
                self.libc = CDLL(libc_path)
            else:
                 self.libc = CDLL("libc.so.6")
            self.libc.srand.argtypes = [ctypes.c_uint]
        except Exception as e:
            print(f"Warning: Could not load libc for seeding: {e}")
            self.libc = None
        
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
        
        self.rl_step_mode = c_int.in_dll(self.lib, "rl_step_mode")
        self.rl_action = c_int.in_dll(self.lib, "rl_action")
        self.start_level = c_int.in_dll(self.lib, "start_level")
        self.rl_kid_dead = c_int.in_dll(self.lib, "rl_kid_dead")
        self.current_level = c_short.in_dll(self.lib, "current_level")
        self.hitp_curr = c_short.in_dll(self.lib, "hitp_curr")
        self.have_sword = c_short.in_dll(self.lib, "have_sword")
        self.Kid = KidStruct.in_dll(self.lib, "Kid")
        self.frame_buffer = (ctypes.c_ubyte*(320*200*3))()
        self.lib.rl_get_frame.argtypes = [ctypes.POINTER(ctypes.c_ubyte *(320*200*3))]
        self.lib.rl_get_frame.restype = None
        
        # Expose init_game for hard reset
        self.init_game = self.lib.init_game
        self.init_game.argtypes = [c_int]
        self.init_game.restype = None
        
        self.rl_step_mode.value = 1
        self.start_level.value = 1
        self.lib.pop_main()
 
        
        # 0=NONE, 1=LEFT, 2=RIGHT, 3=UP, 4=DOWN, 5=SHIFT
        self.action_space = spaces.Discrete(6)
        
        # State: [hp, level, room, x, y, alive_flag, have_sword, direction]
        self.observation_space = spaces.Dict({
            "pixels": spaces.Box(low=0, high=255, shape=(84, 84, 3), dtype=np.uint8),
            "state": spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
        })
        
        self.total_reward = 0.0
        self.step_count = 0
        self.max_steps = max_steps
        self.prev_hp = None
        self.prev_x = 0
        self.prev_y = 0
        self.has_sword_rewarded = False
    
    def _get_obs(self) -> dict:
        self.lib.rl_get_frame(ctypes.byref(self.frame_buffer))
        state = np.array([
            self.hitp_curr.value / 10.0,
            self.current_level.value,
            self.Kid.room / 24.0,
            self.Kid.x / 255.0,
            self.Kid.y / 255.0,
            1.0 if self.rl_kid_dead.value == 0 else 0.0,
            float(self.have_sword.value),
            float(self.Kid.direction)
        ])
        pixels = np.frombuffer(self.frame_buffer, dtype=np.uint8).reshape((200, 320, 3))
        pixels = cv2.resize(pixels, (84, 84), interpolation=cv2.INTER_LINEAR)
        return {
            "pixels": pixels,
            "state": state.astype(np.float32)
        }
    
    def render(self, mode="rgb_array"):
        self.lib.rl_get_frame(ctypes.byref(self.frame_buffer))
        pixels = np.frombuffer(self.frame_buffer, dtype=np.uint8).reshape((200, 320, 3))
        return pixels

    def start_video(self):
        if self.video_writer is not None:
            self.video_writer.close()
        
        full_path = os.path.join(self.video_path, f"video_reset_{self.reset_count}.mp4")
        if not os.path.exists(self.video_path):
            os.makedirs(self.video_path, exist_ok=True)
            
        self.video_writer = media.VideoWriter(full_path, (200, 320), fps=30)
        self.video_writer.__enter__()

    def add_video_frame(self):
        if self.video_writer:
            self.video_writer.add_image(self.render())

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        
        self.init_game(1)
        
        if self.libc is not None:
             seed_val = seed if seed is not None else 0
             entropy = seed_val ^ int(time.time_ns()) ^ os.getpid()
             entropy = entropy & 0xFFFFFFFF
             self.libc.srand(entropy)
        
        time.sleep(np.random.uniform(0, 0.02))

        if seed is not None:
             entropy = (seed ^ int(time.time_ns()) ^ os.getpid()) & 0xFFFFFFFF
             rng = np.random.default_rng(entropy)
             noop_steps = rng.integers(0, 30)
             for _ in range(noop_steps):
                  random_action = rng.integers(0, 6)
                  self.rl_action.value = random_action
                  self.lib.play_level_2()
        
        self.rl_kid_dead.value = 0
        self.episode_return = 0.0
        self.step_count = 0
        self.prev_hp = self.hitp_curr.value
        self.prev_level = self.current_level.value
        self.reset_count += 1
        
        self.episodic_exploration_reward = 0.0
        self.episodic_death_penalty = 0.0
        self.episodic_sword_reward = 0.0
        self.episodic_oscillation_penalty = 0.0
        self.episodic_stagnation_penalty = 0.0
        self.has_sword_rewarded = False
        
        self.visited_rooms = set()
        self.visited_rooms.add(self.Kid.room)
        self.room_entry_counts = {}
        self.room_step_counts = {}
        self.prev_room = self.Kid.room
        
        self.unique_positions = set()
        
        self.prev_x = self.Kid.x
        self.prev_y = self.Kid.y

        if self.save_video:
            self.start_video()

        obs = self._get_obs()
        info = {"hp": self.hitp_curr.value, "level": self.current_level.value}
        
        return obs, info

    
    def step(self, action: int):
        self.rl_action.value = action
        
        pre_skip_x = self.Kid.x
        pre_skip_y = self.Kid.y
        
        for _ in range(2):
            self.lib.play_level_2()
            self.step_count += 1
            if self.save_video:
                self.add_video_frame()
            if self.rl_kid_dead.value == 1:
                break

        obs = self._get_obs()
        reward = 0.0

        current_hp = self.hitp_curr.value
        current_level = self.current_level.value
        current_room = self.Kid.room

        # EXPLORATION REWARDS
        if current_room not in self.visited_rooms:
            r_explore = 10.0
            reward += r_explore
            self.episodic_exploration_reward += r_explore
            self.visited_rooms.add(current_room)
        
        position = (current_room, self.Kid.curr_row, self.Kid.curr_col)
        if position not in self.unique_positions:
            reward += 0.1
            self.episodic_exploration_reward += 0.1
            self.unique_positions.add(position)

        # OSCILLATION PENALTY
        if current_room != self.prev_room:
            if current_room not in self.room_entry_counts:
                self.room_entry_counts[current_room] = 0
            self.room_entry_counts[current_room] += 1
            
            entry_threshold = 5
            if self.room_entry_counts[current_room] > entry_threshold:
                excess_entries = self.room_entry_counts[current_room] - entry_threshold
                oscillation_penalty = 0.5 * excess_entries
                reward -= oscillation_penalty
                self.episodic_oscillation_penalty += oscillation_penalty
            
            self.prev_room = current_room

        # STAGNATION PENALTY
        if current_room not in self.room_step_counts:
            self.room_step_counts[current_room] = 0
        self.room_step_counts[current_room] += 1
        
        # CONSTANT penalty for spending too many steps in same room
        step_threshold = 200
        if self.room_step_counts[current_room] > step_threshold:
            stagnation_penalty = 0.01
            reward -= stagnation_penalty
            self.episodic_stagnation_penalty += stagnation_penalty

        # MILESTONE REWARDS
        if self.have_sword.value > 0 and not self.has_sword_rewarded:
            r_sword = 50.0
            reward += r_sword
            self.episodic_sword_reward += r_sword
            self.has_sword_rewarded = True

        # PENALTIES
        end = False
        if self.rl_kid_dead.value == 1:
            r_death = -10.0
            reward += r_death
            self.episodic_death_penalty += r_death
            end = True
        
        reward -= 0.002
        
        dx = abs(self.Kid.x - pre_skip_x)
        dy = abs(self.Kid.y - pre_skip_y)
        
        if dx + dy == 0:
            reward -= 0.01
        else:
            reward += 0.01

        self.prev_hp = current_hp
        self.prev_level = current_level
        self.prev_x = self.Kid.x
        self.prev_y = self.Kid.y
        
        episode_end = self.step_count >= self.max_steps
        if episode_end:
            print(f"  [Step {self.step_count}] EPISODE ENDED (TIMEOUT)! MaxSteps: {self.max_steps}")
            reward -= 20.0

        self.total_reward += reward
        
        # Build info dict with detailed tracking
        info = {
            "hp": current_hp,
            "level": current_level,
            "step": self.step_count,
            "total_reward": self.total_reward,
            "episodic_exploration_reward": self.episodic_exploration_reward,
            "episodic_death_penalty": self.episodic_death_penalty,
            "episodic_sword_reward": self.episodic_sword_reward,
            "episodic_oscillation_penalty": self.episodic_oscillation_penalty,
            "episodic_stagnation_penalty": self.episodic_stagnation_penalty,
            "num_visited_rooms": len(self.visited_rooms),
            "num_unique_positions": len(self.unique_positions)
        }
        
        if (end or episode_end) and self.save_video and self.video_writer:
             self.video_writer.close()
             self.video_writer = None

        return obs, reward, end, episode_end, info
    
    def close(self):
        self.rl_step_mode.value = 0
        if self.video_writer:
            self.video_writer.close()