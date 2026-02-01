1. Minor Environment Improvements (POP_env.py)
Change #1: Better State Representation (Line 162)
Replace the current state vector to include more useful info:
def _get_obs(self) -> dict:
    self.lib.rl_get_frame(ctypes.byref(self.frame_buffer))
    
    # Enhanced state: [hp, level, room, x, y, alive_flag, has_sword, direction]
    state = np.array([
        self.hitp_curr.value / 10.0,  # Normalize HP (0-1 range)
        self.current_level.value,
        self.Kid.room / 24.0,  # Normalize room (0-1 range, 24 rooms in level 1)
        self.Kid.x / 255.0,  # Normalize x position
        self.Kid.y / 255.0,  # Normalize y position
        1.0 if self.rl_kid_dead.value == 0 else 0.0,
        1.0 if self.have_sword.value > 0 else 0.0,  # Add sword status
        (self.Kid.direction + 1.0) / 2.0  # Normalize direction (-1/1 -> 0/1)
    ])
    
    pixels = np.frombuffer(self.frame_buffer, dtype=np.uint8).reshape((200, 320, 3))
    img = Image.fromarray(pixels)
    img = img.resize((84, 84), Image.BILINEAR)
    pixels = np.array(img, dtype=np.uint8)
    
    return {
        "pixels": pixels,
        "state": state.astype(np.float32)
    }

    Change #2: Update observation space shape (Line 150):
    # State: [hp, level, room, x, y, alive_flag, has_sword, direction]
self.observation_space = spaces.Dict({
    "pixels": spaces.Box(low=0, high=255, shape=(84, 84, 3), dtype=np.uint8),
    "state": spaces.Box(low=0.0, high=1.0, shape=(8,), dtype=np.float32)  # Changed from 6 to 8
})


Change #3: Fix reward structure bugs
def step(self, action: int):
    self.rl_action.value = action
    self.lib.play_level_2()
    self.step_count += 1

    if self.save_video:
        self.add_video_frame()

    obs = self._get_obs()
    reward = 0.0

    current_hp = self.hitp_curr.value
    current_level = self.current_level.value
    current_room = self.Kid.room

    # ============ SURVIVAL ============
    reward += 0.01  # Base survival bonus
    reward -= 0.005  # Time pressure (changed from -0.001)

    # ============ MAJOR REWARDS ============
    if current_level > self.prev_level:
        r_level = 100.0
        reward += r_level
        self.episodic_level_up_reward += r_level
        print(f"  [Step {self.step_count}] LEVEL UP! {self.prev_level} -> {current_level}")
    
    if self.have_sword.value > 0 and not self.has_sword_rewarded:
        r_sword = 30.0  # Changed from 45 (ICM will provide additional intrinsic reward)
        reward += r_sword
        self.episodic_sword_reward += r_sword
        self.has_sword_rewarded = True
        print(f"  [Step {self.step_count}] SWORD OBTAINED!")

    # ============ EXPLORATION ============
    if current_room not in self.visited_rooms:
        r_explore = 2.0 / (1.0 + len(self.visited_rooms) * 0.1)
        reward += r_explore
        self.episodic_exploration_reward += r_explore
        self.visited_rooms.add(current_room)
        print(f"  [Step {self.step_count}] NEW ROOM! Entered Room {current_room} (Reward: {r_explore:.4f})")

    # ============ PENALTIES ============
    if self.prev_hp is not None and current_hp < self.prev_hp:
        hp_lost = self.prev_hp - current_hp
        r_hp = -hp_lost * 3.0  # Changed from -1.0
        reward += r_hp

    if current_room not in self.room_visit_counts:
        self.room_visit_counts[current_room] = 0
    self.room_visit_counts[current_room] += 1
    
    if self.room_visit_counts[current_room] > 500:
        reward -= 0.5  # Increased from 0.1

    end = False
    if self.rl_kid_dead.value == 1:
        r_death = -50.0  # Changed from -18
        reward += r_death
        self.episodic_death_penalty += r_death
        end = True
        print(f"  [Step {self.step_count}] DIED! Room {current_room}")

    self.prev_hp = current_hp
    self.prev_level = current_level
    self.total_reward += reward
    episode_end = True if self.step_count >= self.max_steps else False
    
    if episode_end:
        print(f"  [Step {self.step_count}] EPISODE ENDED (TIMEOUT)!")
        
    info = {
        "hp": current_hp,
        "level": current_level,
        "step": self.step_count,
        "total_reward": self.total_reward,
        "episodic_level_up_reward": self.episodic_level_up_reward,
        "episodic_death_penalty": self.episodic_death_penalty,
        "episodic_sword_reward": self.episodic_sword_reward,
        "episodic_exploration_reward": self.episodic_exploration_reward
    }
    
    if (end or episode_end) and self.save_video and self.video_writer:
        self.video_writer.close()
        self.video_writer = None

    return obs, reward, end, episode_end, info