from gymnasium import Env, spaces
import numpy as np
from ctypes import CDLL, c_int, c_short
import os
from PIL import Image
import ctypes

class POPEnv(Env):
    """Prince of Persia RL Environment using ctypes for high-speed execution."""
    
    def __init__(self, headless: bool = True):
        super(POPEnv, self).__init__()
        
        self.path = "/home/meerpi/curr_project/prince of persia/SDLPoP"
        os.chdir(self.path)
        
        self.lib = CDLL("./src/libSDLPoP.so")
        
        # 3. Access C global variables - Control (write)
        self.rl_step_mode = c_int.in_dll(self.lib, "rl_step_mode")
        self.rl_action = c_int.in_dll(self.lib, "rl_action")
        self.start_level = c_int.in_dll(self.lib, "start_level")
        self.rl_kid_dead = c_int.in_dll(self.lib, "rl_kid_dead")
        self.current_level = c_short.in_dll(self.lib, "current_level")
        self.hitp_curr = c_short.in_dll(self.lib, "hitp_curr")
        self.hitp_max = c_short.in_dll(self.lib, "hitp_max")
        self.frame_buffer = (ctypes.c_ubyte*(320*200*3))()
        self.lib.rl_get_frame.argtypes = [ctypes.POINTER(ctypes.c_ubyte *(320*200*3))]
        self.lib.rl_get_frame.restype = None
        self.rl_step_mode.value = 1
        self.start_level.value = 1
        self.lib.pop_main()
 
        
        # 0=NONE, 1=LEFT, 2=RIGHT, 3=UP, 4=DOWN, 5=SHIFT
        self.action_space = spaces.Discrete(6)
        
        # 6. Define observation space: multimodal (pixels + state)
        self.observation_space = spaces.Dict({
            "pixels": spaces.Box(low=0, high=255, shape=(84, 84, 3), dtype=np.uint8),
            "state": spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)
        })
        
        self.total_reward = 0.0
        self.step_count = 0
        self.max_steps = 20000
        self.prev_hp = None
    
    # === YOUR TURN: Implement these methods ===
    
    def _get_obs(self) -> dict:
        """TODO: Return observation dict with 'pixels' and 'state' keys."""
        self.lib.rl_get_frame(ctypes.byref(self.frame_buffer))
        state = np.array([self.hitp_curr.value, self.hitp_max.value, self.current_level.value, 1.0 if self.rl_kid_dead.value == 0 else 0.0])
        pixels = np.frombuffer(self.frame_buffer, dtype=np.uint8).reshape((200, 320, 3))
        # Use PIL for resizing (instead of cv2)
        img = Image.fromarray(pixels)
        img = img.resize((84, 84), Image.BILINEAR)
        pixels = np.array(img, dtype=np.uint8)
        return {"pixels": pixels, "state": state.astype(np.float32)}
    
    def reset(self, seed=None, options=None):
        """TODO: Reset environment and return (obs, info)."""
        super().reset(seed=seed, options=options)

        self.rl_kid_dead.value = 0
        self.episode_return = 0.0
        self.step_count = 0
        self.prev_hp = self.hitp_curr.value

        obs = self._get_obs()
        info = {"hp": self.hitp_curr.value}

        return obs, info

    
    def step(self, action: int):
        """TODO: Execute action and return (obs, reward, terminated, truncated, info)."""
        self.rl_action.value = action
        self.lib.play_level_2()
        self.step_count += 1

        obs = self._get_obs()

        reward = 0.0

        current_hp = self.hitp_curr.value

        reward += 0.01

        if self.prev_hp is not None and current_hp < self.prev_hp:
            reward -= 1.0

        end = False
        if self.rl_kid_dead.value==1:
            reward -= 5.0
            end = True

        self.prev_hp = current_hp
        self.total_reward += reward
        episode_end = True if self.step_count >= self.max_steps else False
        info = {"hp": current_hp,
                "step": self.step_count,
                "total_reward": self.total_reward}

        return obs, reward, end, episode_end, info
    
    def close(self):
        """TODO: Clean up if needed."""
        self.rl_step_mode.value = 0

