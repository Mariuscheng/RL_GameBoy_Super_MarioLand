import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

import gymnasium as gym
from gymnasium import spaces
from gymnasium.spaces import Box, Discrete
from gymnasium.wrappers import FrameStackObservation, ReshapeObservation

from pyboy import PyBoy

from collections import namedtuple, deque
import random
import math
from enum import Enum


class Actions(Enum):
    NOOP = 0
    LEFT = 1
    RIGHT = 2
    UP = 3
    # DOWN = 4
    JUMP = 4
    FIRE = 5
    LEFT_PRESS = 6
    RIGHT_PRESS = 7
    JUMP_PRESS = 8
    LEFT_RUN = 9
    RIGHT_RUN = 10
    LEFT_JUMP = 11
    RIGHT_JUMP = 12

# ============================================================
# 狀態對照表（單一來源）:
#   每列 = (名稱, 讀取函式, low, high)
#   - 讀取函式: 資料「從哪個 RAM 位址 / game_wrapper 屬性」來
#   - low/high: 讀回來的數值「範圍」(來源: 官方 wrapper 原始碼、
#     編碼格式、遊戲規則, 最後用 probe_obs.py 實測驗證)
#   Box 與 get_obs() 都由這張表自動產生, 保證永遠對齊。
# ============================================================
FEATURES = [
    # low/high 定案依據: probe_obs.py 實測 5 萬步 min/max + 安全餘量
    ("live",               lambda m: m.mario.lives_left,      0,     10),  # 實測 0~10 (reset 固定設 10)
    ("coins",              lambda m: m.mario.coins,           0,     99),  # 理論 2 位數上限
    ("progress",           lambda m: m.mario.level_progress,  0,   2601),  # 社群實測過關值
    ("score",              lambda m: m.mario.score,           0, 999999),  # 6 位數顯示上限
    ("time",               lambda m: m.mario.time_left,       0,    400),  # 開場 400, 0 即死亡
    ("world",              lambda m: m.mario.world[0],        1,      4),  # 遊戲 4 大關
    ("stage",              lambda m: m.mario.world[1],        1,      3),  # 每關 3 小關
    ("mario_x",            lambda m: m.pyboy.memory[0xC202],  0,    160),  # 實測 46~82, 加餘量
    ("mario_y",            lambda m: m.pyboy.memory[0xC201],  0,    200),  # 實測 37~185, 加餘量
    ("power_status",       lambda m: m.power_status(),       -1,      2),  # -1=未知, 0~2 自訂編碼
    ("enemy_status",       lambda m: m.ENEMY_STATUS(),       -1,      9),  # -1=未知, 0~9 自訂編碼
    ("player_status",      lambda m: m.player_status(),      -1,      2),  # 實測都是 -1 (目前無變化)
    ("superball_status",   lambda m: m.superball_status(),   -1,      1),
    ("is_died",            lambda m: float(m.is_died()),      0,      1),  # bool
    ("stage_over",         lambda m: float(m.stage_over()),   0,      1),  # bool
    ("ground_flag",        lambda m: m.ground_flag(),         0,      1),
    ("power_status_timer", lambda m: m.power_status_timer(), -1,      2),  # 實測會出現 -1!
]

# Box 的 low/high 由對照表自動產生
OBS_LOW = np.array([f[2] for f in FEATURES], dtype=np.float32)
OBS_HIGH = np.array([f[3] for f in FEATURES], dtype=np.float32)

# 強制使用 GPU（如可用）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

class MarioEnv(gym.Env):
    def __init__(self, pyboy):
        super().__init__()
        self.pyboy = pyboy
        self.mario = self.pyboy.game_wrapper
        
        # 觀察空間: 由模組層級的 FEATURES 對照表自動產生
        # low/high = 各維度的數值範圍, 順序與 get_obs() 完全一致
        self.action_space = Discrete(len(Actions))
        self.observation_space = spaces.Box(
            OBS_LOW, OBS_HIGH, shape=(len(FEATURES),), dtype=np.float32
        )
        
        self.mario.start_game()
        self.mario.set_lives_left(10)
        
        # 初始化 reward 追蹤變數
        self.prev_progress = 0
        self.prev_power_state = 0

    def step(self, action):
        
        assert self.action_space.contains(action), "%r (%s) invalid" % (action, type(action))
        

        # if action == Actions.NOOP.value:
        #     pass
        # elif action == Actions.LEFT_PRESS.value:
        #     self.pyboy.button_press("left")
        # elif action == Actions.RIGHT_PRESS.value:
        #     self.pyboy.button_press("right")
        # elif action == Actions.LEFT.value:
        #     self.pyboy.button("left")
        # elif action == Actions.RIGHT.value:
        #     self.pyboy.button("right")
        # elif action == Actions.UP.value:
        #     self.pyboy.button("up")
        # elif action == Actions.JUMP_PRESS.value:
        #     self.pyboy.button_press("b")
        #     self.pyboy.button_press("a")
        #     self.pyboy.button_press("right")
        # elif action == Actions.JUMP.value:
        #     self.pyboy.button("a")
        # elif action == Actions.FIRE.value:
        #     self.pyboy.button("b")
        # elif action == Actions.LEFT_RUN.value:
        #     self.pyboy.button_press("b")
        #     self.pyboy.button_press("left")
        # elif action == Actions.RIGHT_RUN.value:
        #     self.pyboy.button_press("b")
        #     self.pyboy.button_press("right")
        # elif action == Actions.LEFT_JUMP.value:
        #     self.pyboy.button_press("a")
        #     self.pyboy.button_press("left")
        # elif action == Actions.RIGHT_JUMP.value:
        #     self.pyboy.button_press("a")
        #     self.pyboy.button_press("right")
        
        # 定義動作映射字典：鍵為 action 值，值為 lambda 函式執行按鈕操作
        action_map = {
            Actions.NOOP.value: lambda: None,  # 無操作
            Actions.LEFT_PRESS.value: lambda: self.pyboy.button_press("left"),
            Actions.RIGHT_PRESS.value: lambda: self.pyboy.button_press("right"),
            Actions.LEFT.value: lambda: self.pyboy.button("left"),
            Actions.RIGHT.value: lambda: self.pyboy.button("right"),
            Actions.UP.value: lambda: self.pyboy.button("up"),
            # Actions.DOWN.value: lambda: self.pyboy.button("down"),
            Actions.JUMP_PRESS.value: lambda: (
                self.pyboy.button_press("b"),
                self.pyboy.button_press("a"),
                self.pyboy.button_press("right")
            ),  # 多個操作用 tuple 包起來
            Actions.JUMP.value: lambda: self.pyboy.button("a"),
            Actions.FIRE.value: lambda: self.pyboy.button("b"),
            Actions.LEFT_RUN.value: lambda: (
                self.pyboy.button_press("b"),
                self.pyboy.button_press("left")
            ),
            Actions.RIGHT_RUN.value: lambda: (
                self.pyboy.button_press("b"),
                self.pyboy.button_press("right")
            ),
            Actions.LEFT_JUMP.value: lambda: (
                self.pyboy.button_press("a"),
                self.pyboy.button_press("left")
            ),
            Actions.RIGHT_JUMP.value: lambda: (
                self.pyboy.button_press("a"),
                self.pyboy.button_press("right")
            ),
        }

        # 執行對應的動作（若 action 不在字典中，會拋 KeyError）
        action_map[action]()
        
        reward = self.calculate_reward()

        # advance emulator for frame_skip ticks, accumulate reward
        
        info = self.pyboy.game_wrapper
        # 根據 README.md 的 terminated 條件
        # terminated(Rest)：生命值=0 或 時間=0 時重置遊戲
        terminated = (self.live() == 0 or self.time() == 0)
        # terminated(Stop)：進度=2601 時停止遊戲
        truncated = (self.progress() == 2601)

        state = self.get_obs()
        
        if truncated:
            self.pyboy.stop()
            
        # 根據終止類型決定是否重置
        if terminated:
            self.mario.reset_game()
            self.mario.set_lives_left(10)
        # 如果是 terminated_stop 則不重置，遊戲真正結束
            
        return state, reward, terminated, truncated, info
    
    def mario_x(self):
        return self.pyboy.memory[0xC202]
    
    def mario_y(self):
        return self.pyboy.memory[0xC201]
    
    def live(self):
        return self.mario.lives_left
    
    def score(self):
        return self.mario.score
    
    def time(self):
        return self.mario.time_left
    
    def progress(self):
        return self.mario.level_progress
    
    def coins(self):
        return self.mario.coins
    
    def world(self):
        return self.mario.world[0]
    
    def stage(self):
        return self.mario.world[1]
    
    def stage_over(self):
        return self.progress() == 2601
    
    def is_died(self):
        return self.pyboy.memory[0xFFA6] == 0x90
    
    def power_status(self):
        status_map = {0x00: 0, 0x01: 1, 0x02: 2}
        return status_map.get(self.pyboy.memory[0xFF99], -1)
    
    def superball_status(self):
        status_map = {0x00: 0, 0x02: 1}
        return status_map.get(self.pyboy.memory[0xFF99], -1)
    
    def ENEMY_STATUS(self):
        enemy_map = {0x00: 0, 0x01: 1, 0x02: 2, 0x03: 3, 0x04: 4, 0x05: 5, 0x06: 6, 0x42: 7, 0x08: 8, 0x61: 9}
        return enemy_map.get(self.pyboy.memory[0xD100], -1)
          
    def player_status(self):
        player_map = {0x09: 0, 0x1B: 1, 0x1D: 2}
        return player_map.get(self.pyboy.memory[0xD100], -1)
        
    def power_status_timer(self):
        power_map = {0x40: 0, 0x50: 1, 0x90: 2}
        return power_map.get(self.pyboy.memory[0xFFA6], -1)
        
            
    def ground_flag(self):
        # 0x01 → 1 (著地), 其餘(含未知值) → 0, 避免回傳 None 讓 np.array 壞掉
        return 1 if self.pyboy.memory[0xC20A] == 0x01 else 0
    
    def calculate_reward(self):
        reward = 0.0
        
        # 根據 README.md 的 Reward System
        
        # 1. Game Over 懲罰: if pyboy.memory[0xC0A4] == 0x39
        if self.pyboy.memory[0xC0A4] == 0x39:
            reward -= 100
        
        # 2. 死亡/重生懲罰: if pyboy.memory[0xFFA6] == 0x90
        if self.pyboy.memory[0xFFA6] == 0x90:
            reward -= 100
        
        # 3. 進度獎勵: if level_progress + 1
        current_progress = self.progress()
        if not hasattr(self, 'prev_progress'):
            self.prev_progress = current_progress
        
        progress_delta = current_progress - self.prev_progress
        if progress_delta > 0:
            reward += progress_delta  # 每前進一個單位給 +1 分
        self.prev_progress = current_progress
        
        # 4. 硬幣獎勵
        current_coins = self.coins()
        if not hasattr(self, 'prev_coins'):
            self.prev_coins = current_coins
        
        coins_delta = current_coins - self.prev_coins
        if coins_delta > 0:
            reward += coins_delta * 10  # 每收集一個硬幣 +10 分
        self.prev_coins = current_coins
        
        # 5. 變大/超級球獎勵: if pyboy.memory[0xFF99] == 0x02
        if not hasattr(self, 'prev_power_state'):
            self.prev_power_state = self.pyboy.memory[0xFF99]
        
        current_power_state = self.pyboy.memory[0xFF99]
        # 當從小變大時（0x00 → 0x02）給獎勵
        if current_power_state == 0x02 and self.prev_power_state != 0x02:
            reward += 100
        self.prev_power_state = current_power_state
        
        # 6. 擊敗敵人獎勵
        if not hasattr(self, 'prev_enemy_status'):
            self.prev_enemy_status = self.ENEMY_STATUS()
        
        current_enemy_status = self.ENEMY_STATUS()
        if current_enemy_status == 0 and self.prev_enemy_status != 0:
            reward += 50  # 擊敗敵人給 +50 分
        self.prev_enemy_status = current_enemy_status
        
        # 7. 完成關卡獎勵
        if self.stage_over():
            reward += 1000  # 完成關卡給 +1000 分
        
        # 8. 時間懲罰：鼓勵快速完成
        reward -= 0.1
        
        return reward

    def reset(self, *, seed=42, options=None):
        super().reset(seed=seed)
        
        # 添加重置
        self.mario.set_lives_left(10)
        
        # 初始化追蹤變數
        self.prev_progress = self.progress()
        self.prev_power_state = self.pyboy.memory[0xFF99]
        self.prev_coins = self.coins()
        self.prev_enemy_status = self.ENEMY_STATUS()
        
        state = self.get_obs()
        info = self.mario
        return state, info
    
    def get_obs(self):
        # 依 FEATURES 表順序逐項讀值 → 原始 state (未正規化)
        # 每列格式: (名稱, 讀取函式, low, high), 取第 2 個欄位當讀取函式
        return np.array([fn(self) for _, fn, _, _ in FEATURES], dtype=np.float32)

    def normalize(self, obs):
        # (obs - low) / (high - low) → [0, 1], clip 兜底防止跑出範圍
        return np.clip((obs - OBS_LOW) / (OBS_HIGH - OBS_LOW), 0.0, 1.0)


Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward'))


class ReplayMemory(object):

    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


def select_action(state):
    global steps_done
    sample = random.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * \
        math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.
            return policy_net(state).max(1).indices.view(1, 1)
    else:
        return torch.tensor([[np.random.randint(n_actions)]], device=device, dtype=torch.long)


def optimize_model():
    if len(memory) < BATCH_SIZE:
        return
    transitions = memory.sample(BATCH_SIZE)
    # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
    # detailed explanation). This converts batch-array of Transitions
    # to Transition of batch-arrays.
    batch = Transition(*zip(*transitions))

    # 防禦: 正常流程不會有 state=None 的樣本 (done 後會立刻 break),
    # 但保險起見濾掉, 避免 torch.cat 遇到 NoneType
    valid_indices = [i for i, s in enumerate(batch.state) if s is not None]
    batch = Transition(*[tuple(field[i] for i in valid_indices) for field in batch])
    if len(batch.state) == 0:
        return

    # Compute a mask of non-final states and concatenate the batch elements
    # (a final state would've been the one after which simulation ended)
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                          batch.next_state)), device=device, dtype=torch.bool)
    non_final_next_states = torch.cat([s for s in batch.next_state
                                                if s is not None])
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
    # columns of actions taken. These are the actions which would've been taken
    # for each batch state according to policy_net
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # Compute V(s_{t+1}) for all next states.
    # Expected values of actions for non_final_next_states are computed based
    # on the "older" target_net; selecting their best reward with max(1).values
    # This is merged based on the mask, such that we'll have either the expected
    # state value or 0 in case the state was final.
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        next_state_values[non_final_mask] = target_net(non_final_next_states).max(1).values
    # Compute the expected Q values
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    # Compute Huber loss
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # Optimize the model
    optimizer.zero_grad()
    loss.backward()
    # In-place gradient clipping
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()


if __name__ == "__main__":
    pyboy = PyBoy("rom.gb", window="SDL2", sound_volume=0)
    env = MarioEnv(pyboy)
    # print(env.observation_space.shape)

    BATCH_SIZE = 128
    GAMMA = 0.99
    EPS_START = 1.0
    EPS_END = 0.1          # 保留 10% 隨機
    EPS_DECAY = 500000      # 增加衰減步數，讓探索持續更長
    TAU = 0.001
    LR = 1e-4

    state, info = env.reset()
    print("Initial observation:", state)

    n_observations = len(FEATURES)   # 由對照表決定, 而不是 len(state)
    n_actions = env.action_space.n  # type: ignore[attr-defined]

    print("Observation space:", n_observations)
    print("Action space:", n_actions)

    class DQN(nn.Module):

        def __init__(self, n_observations, n_actions):
            super(DQN, self).__init__()
            self.layer1 = nn.Linear(n_observations, 128)
            self.layer2 = nn.Linear(128, 128)
            self.layer3 = nn.Linear(128, n_actions)

        # Called with either one element to determine next action, or a batch
        # during optimization. Returns tensor([[left0exp,right0exp]...]).
        def forward(self, x):
            x = F.relu(self.layer1(x))
            x = F.relu(self.layer2(x))
            return self.layer3(x)

    policy_net = DQN(n_observations, n_actions).to(device)
    target_net = DQN(n_observations, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
    memory = ReplayMemory(10000)

    steps_done = 0

    # ============ 訓練迴圈 ============
    if torch.cuda.is_available() or torch.backends.mps.is_available():
        num_episodes = 600
    else:
        num_episodes = 50

    for i_episode in range(num_episodes):
        episode_reward = 0
        # Initialize the environment and get its state
        state, info = env.reset()
        state = torch.tensor(env.normalize(state), dtype=torch.float32, device=device).unsqueeze(0)
        done = False   # 初始化 (while 可能一次都不執行)
        while pyboy.tick():
            action = select_action(state)
            observation, reward, terminated, truncated, _ = env.step(action.item())
            episode_reward += reward
            done = terminated or truncated

            if done:
                next_state = None
            else:
                next_state = torch.tensor(env.normalize(observation), dtype=torch.float32, device=device).unsqueeze(0)

            reward = torch.tensor([reward], device=device)

            # Store the transition in memory
            memory.push(state, action, next_state, reward)

            # Move to the next state
            state = next_state

            # Perform one step of the optimization (on the policy network)
            optimize_model()

            # Soft update of the target network's weights
            # θ′ ← τ θ + (1 −τ )θ′
            target_net_state_dict = target_net.state_dict()
            policy_net_state_dict = policy_net.state_dict()
            for key in policy_net_state_dict:
                target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
            target_net.load_state_dict(target_net_state_dict)

            if done:
                # 關鍵: 結束後立刻跳出, 不讓 next_state=None 進到下一輪
                break

        print(f"Episode {i_episode + 1}: Total reward {episode_reward}")

        if not done:
            # while 迴圈因 pyboy 被停止而結束 (訓練中關閉視窗 / 過關時 env 呼叫 pyboy.stop())
            # 之後 pyboy.tick() 永遠回傳 False, 繼續跑只會印出無意義的 0 分
            print("PyBoy 已被停止(視窗被關閉或過關), 提前結束訓練")
            break
