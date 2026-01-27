from gymnasium import Env, spaces
from gymnasium.vector import AsyncVectorEnv
import numpy as np
from ctypes import CDLL, c_int, c_short
import os
from PIL import Image
import ctypes


class POPEnv(Env):
    """Prince of Persia RL Environment using ctypes."""
    
    def __init__(self, headless: bool = True):
        super(POPEnv, self).__init__()
        
        self.path = "/home/meerpi/curr_project/prince of persia/SDLPoP"
        os.chdir(self.path)
        
        self.lib = CDLL("./src/libSDLPoP.so",mode = ctypes.RTLD_LOCAL)
        
        self.rl_step_mode = c_int.in_dll(self.lib, "rl_step_mode")
        self.rl_action = c_int.in_dll(self.lib, "rl_action")
        self.start_level = c_int.in_dll(self.lib, "start_level")
        self.rl_kid_dead = c_int.in_dll(self.lib, "rl_kid_dead")
        self.is_restart_level = c_int.in_dll(self.lib, "is_restart_level")
        self.current_level = c_short.in_dll(self.lib, "current_level")
        self.hitp_curr = c_short.in_dll(self.lib, "hitp_curr")
        self.hitp_max = c_short.in_dll(self.lib, "hitp_max")
        self.frame_buffer = (ctypes.c_ubyte*(320*200*3))()
        self.lib.rl_get_frame.argtypes = [ctypes.POINTER(ctypes.c_ubyte*(320*200*3))]
        self.lib.rl_get_frame.restype = None
        self.rl_step_mode.value = 1
        self.start_level.value = 1
        self.lib.pop_main()
        
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Dict({
            "pixels": spaces.Box(low=0, high=255, shape=(84, 84, 3), dtype=np.uint8),
            "state": spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)
        })
        
        self.total_reward = 0.0
        self.step_count = 0
        self.max_steps = 20000
        self.prev_hp = None
    
    def _get_obs(self) -> dict:
        self.lib.rl_get_frame(ctypes.byref(self.frame_buffer))
        state = np.array([self.hitp_curr.value, self.hitp_max.value, 
                         self.current_level.value, 
                         1.0 if self.rl_kid_dead.value == 0 else 0.0])
        pixels = np.frombuffer(self.frame_buffer, dtype=np.uint8).reshape((200, 320, 3))
        img = Image.fromarray(pixels)
        img = img.resize((84, 84), Image.BILINEAR)
        pixels = np.array(img, dtype=np.uint8)
        return {"pixels": pixels, "state": state.astype(np.float32)}
    
    def reset(self, seed=None, options=None):
        """Reset level using game's built-in restart mechanism."""
        super().reset(seed=seed, options=options)
        self.is_restart_level.value = 1
        self.lib.play_level_2()
        self.total_reward = 0.0
        self.step_count = 0
        self.prev_hp = self.hitp_curr.value
        obs = self._get_obs()
        info = {"hp": self.hitp_curr.value}
        return obs, info
    
    def step(self, action: int):
        self.rl_action.value = action
        self.lib.play_level_2()
        self.step_count += 1
        obs = self._get_obs()
        
        reward = 0.01
        current_hp = self.hitp_curr.value
        
        if self.prev_hp is not None and current_hp < self.prev_hp:
            reward -= 1.0
        
        terminated = False
        if self.rl_kid_dead.value == 1:
            reward -= 5.0
            terminated = True
        
        self.prev_hp = current_hp
        self.total_reward += reward
        truncated = self.step_count >= self.max_steps
        
        info = {"hp": current_hp, "step": self.step_count, "total_reward": self.total_reward}
        return obs, reward, terminated, truncated, info
    
    def close(self):
        self.rl_step_mode.value = 0


def make_pop_env(seed=0, headless=True):
    """Factory function for creating POPEnv in subprocesses.
    
    IMPORTANT: SDL_VIDEODRIVER must be set BEFORE importing/loading the library.
    This is handled inside the factory function so it runs in the subprocess.
    """
    def _init():
        # MUST set before any SDL library is loaded
        if headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            os.environ["SDL_AUDIODRIVER"] = "dummy"
        
        env = POPEnv(headless=headless)
        env.reset(seed=seed)
        return env
    return _init


def make_multi_env(num_envs=4, headless=True):
    """Create multiple parallel POPEnv instances using true process isolation.
    
    Uses 'spawn' context instead of 'fork' to ensure each subprocess has
    completely independent SDL initialization.
    """
    return AsyncVectorEnv(
        [make_pop_env(seed=i, headless=headless) for i in range(num_envs)],
        context="spawn"  # Use spawn context for true isolation
    )

