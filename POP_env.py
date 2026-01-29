from gymnasium import Env, spaces
import numpy as np
from ctypes import CDLL, c_int, c_short
import os
from PIL import Image
import ctypes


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
        action = actions[0] if hasattr(actions, '__len__') else actions
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Auto-reset on death or truncation (like VectorEnv does)
        if terminated or truncated:
            obs, _ = self.env.reset()
        
        # Wrap in batch dimension
        if isinstance(obs, dict):
            obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
        else:
            obs = np.expand_dims(obs, 0)
        return obs, np.array([reward]), np.array([terminated]), np.array([truncated]), info
    
    def close(self):
        self.env.close()


class POPEnv(Env):

    def __init__(self, headless: bool = False):
        super(POPEnv, self).__init__()
        
        self.headless = headless
        
        # Always disable audio
        os.environ["SDL_AUDIODRIVER"] = "dummy"
        
        # Set SDL to dummy video mode for headless
        if headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        
        # Use absolute path to SDLPoP
        self.path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SDLPoP")
        os.chdir(self.path)
        
        self.lib = CDLL("./src/libSDLPoP.so")
        
        # Define Kid struct to access x, y, room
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
        self.Kid = KidStruct.in_dll(self.lib, "Kid")  # Access Kid struct
        self.frame_buffer = (ctypes.c_ubyte*(320*200*3))()
        self.lib.rl_get_frame.argtypes = [ctypes.POINTER(ctypes.c_ubyte *(320*200*3))]
        self.lib.rl_get_frame.restype = None
        self.rl_step_mode.value = 1
        self.start_level.value = 1
        self.lib.pop_main()
 
        
        # 0=NONE, 1=LEFT, 2=RIGHT, 3=UP, 4=DOWN, 5=SHIFT
        self.action_space = spaces.Discrete(6)
        
        # State: [hp, level, room, x, y, alive_flag]
        self.observation_space = spaces.Dict({
            "pixels": spaces.Box(low=0, high=255, shape=(84, 84, 3), dtype=np.uint8),
            "state": spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        })
        
        self.total_reward = 0.0
        self.step_count = 0
        self.max_steps = 2000000
        self.prev_hp = None
    
    def _get_obs(self) -> dict:
        self.lib.rl_get_frame(ctypes.byref(self.frame_buffer))
        # State: [hp, level, room, x, y, alive_flag]
        state = np.array([
            self.hitp_curr.value,
            self.current_level.value,
            self.Kid.room,
            self.Kid.x,
            self.Kid.y,
            1.0 if self.rl_kid_dead.value == 0 else 0.0
        ])
        pixels = np.frombuffer(self.frame_buffer, dtype=np.uint8).reshape((200, 320, 3))
        img = Image.fromarray(pixels)
        img = img.resize((84, 84), Image.BILINEAR)
        pixels = np.array(img, dtype=np.uint8)
        return {"pixels": pixels, "state": state.astype(np.float32)}
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)

        self.rl_kid_dead.value = 0
        self.episode_return = 0.0
        self.step_count = 0
        self.prev_hp = self.hitp_curr.value
        self.prev_level = self.current_level.value
        self.tile_visit_counts = {}  # Track visits per tile

        obs = self._get_obs()
        info = {"hp": self.hitp_curr.value, "level": self.current_level.value}

        return obs, info

    
    def step(self, action: int):
        self.rl_action.value = action
        self.lib.play_level_2()
        self.step_count += 1

        obs = self._get_obs()

        reward = 0.0

        current_hp = self.hitp_curr.value
        current_level = self.current_level.value

        reward += 0.01  # Small survival reward per step

        # Reward for level up (+40)
        if current_level > self.prev_level:
            reward += 40.0
            print(f"  [Step {self.step_count}] LEVEL UP! {self.prev_level} -> {current_level}")

        # Penalty for losing health
        if self.prev_hp is not None and current_hp < self.prev_hp:
            reward -= 0.5  # Small penalty for HP loss
        
        # Track tile visits and penalize stagnation
        tile_key = (self.Kid.room, self.Kid.x, self.Kid.y)
        self.tile_visit_counts[tile_key] = self.tile_visit_counts.get(tile_key, 0) + 1
        if self.tile_visit_counts[tile_key] > 400:
            reward -= 0.1  # Small penalty for staying too long

        end = False
        if self.rl_kid_dead.value==1:
            reward -= 5.0
            end = True

        self.prev_hp = current_hp
        self.prev_level = current_level
        self.total_reward += reward
        episode_end = True if self.step_count >= self.max_steps else False
        info = {"hp": current_hp,
                "level": current_level,
                "step": self.step_count,
                "total_reward": self.total_reward}

        return obs, reward, end, episode_end, info
    
    def close(self):
        self.rl_step_mode.value = 0

