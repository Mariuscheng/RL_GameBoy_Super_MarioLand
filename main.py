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
import logging
import io

def setup_logger(log_file="train.log"):
    logger = logging.getLogger("mario_rl")
    logger.setLevel(logging.INFO)
    logger.propagate = False  # 隔離其他套件（如 PyBoy）的 log，不讓 train.log 被洗版

    if not logger.handlers:   # 防止重複加入 handler 導致同一行印兩次
        formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")

        # 輸出到 train.log（mode="w" 每次重跑覆蓋舊檔；想接著往下寫就改 "a"）
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)

        # 同時輸出到終端機讓你即時看進度
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

    return logger

logger = setup_logger("train.log")

ACTION_MAP = [
    (),                  # 0: NOOP
    ("right",),          # 1: RIGHT
    ("left",),           # 2: LEFT
    ("a",),              # 3: JUMP
    ("b",),              # 4: FIRE
    ("right", "b"),      # 5: RIGHT_RUN
    ("right", "a"),      # 6: RIGHT_JUMP
    ("right", "a", "b"), # 7: RIGHT_RUN_JUMP
]

class MarioEnv(gym.Env):

    def __init__(self, pyboy, frame_skip=4, max_stuck_steps=150, debug=False):
        super().__init__()
        self.pyboy = pyboy
        self.frame_skip = frame_skip
        self.max_stuck_steps = max_stuck_steps

        self.prev_score = 0
        self.max_progress = 0
        self.prev_lives = 0
        self.start_world = (1, 1)
        self.stuck_steps = 0
        self.debug = debug
        self.pressed_buttons = set()

        if not self.debug:
            self.pyboy.set_emulation_speed(0)

        self.action_space = spaces.Discrete(len(ACTION_MAP))
        self.observation_space = spaces.Box(low=0, high=4, shape=(16, 20), dtype=np.uint8)

        self.pyboy.game_wrapper.start_game()
        self.pyboy.game_wrapper.game_area_mapping(self.pyboy.game_wrapper.mapping_minimal, 0)

    def step(self, action):
        assert self.action_space.contains(action), f"Invalid action: {action}"

         # 1. 套用按鍵並推進 frame_skip 幀
        target = set(ACTION_MAP[action])
        remain_frames = self.frame_skip

        # 如果已經落地且上一幀還按著 A，先放開 1 幀再重按，避免遊戲無視長按 A
        if "a" in target and "a" in self.pressed_buttons and self.pyboy.memory[0xC20A] == 1:
            self.pyboy.button_release("a")
            self.pressed_buttons.discard("a")
            self.pyboy.tick(1, render=self.debug, sound=self.debug)
            remain_frames - 1

        # 1. 套用按鍵並推進 frame_skip 幀（非 debug 時關閉畫面與聲音加速）
        self._apply_action(action)
        self.pyboy.tick(self.frame_skip - 1, render=self.debug, sound=self.debug)
        obs_prev = self._get_obs()
        self.pyboy.tick(1, render=self.debug, sound=self.debug)
        obs = self._get_obs()
        if not (obs == 1).any():
            obs = obs_prev

        # 2. 讀取遊戲目前狀態
        gw = self.pyboy.game_wrapper
        progress = gw.level_progress
        lives = gw.lives_left
        world = gw.world
        time_left = gw.time_left

        # 3. 計算獎勵與終止條件
        reward = -0.01  # 每步時間懲罰
        terminated = False
        truncated = False

        score = gw.score
        if score > self.prev_score:
            reward += min((score - self.prev_score) * 0.005, 2.0)  # 踩死 100 分的怪 -> +0.5
        self.prev_score = score

        if progress > self.max_progress:
            reward += (progress - self.max_progress) * 0.1
            self.max_progress = progress
            self.stuck_steps = 0
        else:
            self.stuck_steps += 1

        if world != self.start_world:
            reward += 15.0
            terminated = True
        elif self.pyboy.memory[0xFFB3] == 0x04 or lives < self.prev_lives or gw.game_over():
            reward -= 15.0
            terminated = True

        if not terminated and (self.stuck_steps >= self.max_stuck_steps or time_left == 0):
            truncated = True

        self.prev_lives = lives

        # 4. 回傳 Gymnasium 標準 5 元組
        return obs, reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._release_all_buttons()
        self.pyboy.game_wrapper.reset_game()

        # 開局隨機待機 0~8 幀，讓怪物每次出場節奏略微不同，強迫 CNN 看畫面反應而不是死背！
        for _ in range(random.randint(0, 8)):
            self.pyboy.tick(1, render=False, sound=False)

        gw = self.pyboy.game_wrapper
        self.max_progress = gw.level_progress
        self.prev_lives = gw.lives_left
        self.prev_score = gw.score
        self.start_world = gw.world
        self.stuck_steps = 0

        return self._get_obs(), {}

    def _get_obs(self):
        return self.pyboy.game_wrapper.game_area().astype(np.uint8)

    def _release_all_buttons(self):
        for btn in self.pressed_buttons:
            self.pyboy.button_release(btn)
        self.pressed_buttons.clear()

    def _apply_action(self, action):
        target = set(ACTION_MAP[action])
        # 放開「上次有按、這次不按」的鍵
        for btn in self.pressed_buttons - target:
            self.pyboy.button_release(btn)
        # 按下「這次要按、上次沒按」的鍵
        for btn in target - self.pressed_buttons:
            self.pyboy.button_press(btn)
        self.pressed_buttons = target

    def save_snapshot(self):
        buf = io.BytesIO()
        self.pyboy.save_state(buf)
        return (
            buf,
            self.max_progress,
            self.prev_lives,
            self.prev_score,
            self.start_world,
            self.stuck_steps,
            set(self.pressed_buttons),
        )

    def load_snapshot(self, snap):
        buf, max_prog, prev_lives, prev_score, start_world, stuck, pressed = snap
        buf.seek(0)  # 關鍵：每次讀檔前把游標歸零，同一份快照才能重複讀 8 次！
        self.pyboy.load_state(buf)
        self.pyboy.game_wrapper.post_tick()  # 關鍵：刷新 PyBoy 的地圖與分數快取
        self.max_progress = max_prog
        self.prev_lives = prev_lives
        self.prev_score = prev_score
        self.start_world = start_world
        self.stuck_steps = stuck
        self.pressed_buttons = set(pressed)    

    def close(self):
        self.pyboy.stop()


BATCH_SIZE = 64
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 100_000   # 指數衰減常數（約 30 萬步會降到 0.05 左右，比 50 萬更快看到起色）
TAU = 0.005
LR = 1e-4
MEMORY_SIZE = 100_000
LEARN_START = 5_000   # 先收集 5000 筆經驗再開始訓練，避免剛開始對少數幾局過擬合
TRAIN_FREQ = 4        # 每走 4 步環境才更新 1 次網路（DeepMind 標準做法，訓練快 3~4 倍且更穩！）
FRAME_STACK = 4
FRAME_SKIP = 4
MAX_STUCK_STEPS = 150



def select_action(state, policy_net, steps_done, n_actions, device,
                  eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY):
    eps = eps_end + (eps_start - eps_end) * math.exp(-steps_done / eps_decay)
    if random.random() < eps:
        return random.randrange(n_actions), eps
    with torch.no_grad():  # 只是推論選動作，關掉梯度節省記憶體與時間
        state_t = torch.from_numpy(np.array(state)).unsqueeze(0).to(device)
        action = policy_net(state_t).argmax(dim=1).item()
        return action, eps

class DQN(nn.Module):
    def __init__(self, n_actions, frame_stack=4):
        super().__init__()
        in_channels = frame_stack * 4

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Dueling 雙支線：把「局面分數 V」跟「動作優劣 A」分開學！
        self.value_stream = nn.Sequential(
            nn.Linear(64 * 4 * 5, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(64 * 4 * 5, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        x = F.one_hot(x.long(), num_classes=5)[..., 1:].float()
        x = x.permute(0, 1, 4, 2, 3)
        x = x.reshape(x.size(0), -1, 16, 20)
        feat = self.conv(x)

        value = self.value_stream(feat)              # (B, 1)
        advantage = self.advantage_stream(feat)      # (B, n_actions)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, terminated):
        self.buffer.append((
            np.array(state, dtype=np.uint8, copy=True),
            action,
            reward,
            np.array(next_state, dtype=np.uint8, copy=True),
            terminated,
        ))

    def sample(self, batch_size, device):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.from_numpy(np.stack(states)).to(device),
            torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1),
            torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
            torch.from_numpy(np.stack(next_states)).to(device),
            torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)

def optimize_model(policy_net, target_net, buffer, optimizer, device):
    states, actions, rewards, next_states, dones = buffer.sample(BATCH_SIZE, device)

    # 1. 目前網路對「當時實際選的動作」預測的 Q 值 -> (B, 1)
    q_values = policy_net(states).gather(1, actions)

    # 2. Double DQN 計算目標 Q 值（policy_net 挑動作，target_net 打分數）
    with torch.no_grad():
        next_actions = policy_net(next_states).argmax(dim=1, keepdim=True)
        next_q = target_net(next_states).gather(1, next_actions)
        target_q = rewards + GAMMA * next_q * (1.0 - dones)

    # 3. 用 Huber Loss（對 -15/+15 這種大獎勵比 MSE 更穩定）並做梯度裁剪
    loss = F.smooth_l1_loss(q_values, target_q)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
    optimizer.step()

    # 4. 軟更新 Target Network：target = (1 - TAU) * target + TAU * policy
    with torch.no_grad():
        for target_param, policy_param in zip(target_net.parameters(), policy_net.parameters()):
            target_param.data.lerp_(policy_param.data, TAU)

    return loss.item()

def train(num_episodes=500, save_path="mario_dqn.pth",resume_path=None,
    lr=LR,
    eps_start=EPS_START,
    eps_end=EPS_END,
    eps_decay=EPS_DECAY,):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    pyboy = PyBoy("Super_Mario_Land.gb", window="null")
    env = MarioEnv(pyboy, frame_skip=FRAME_SKIP, max_stuck_steps=MAX_STUCK_STEPS, debug=False)
    env = FrameStackObservation(env, stack_size=FRAME_STACK)

    recent_progs = deque(maxlen=20)

    n_actions = env.action_space.n
    policy_net = DQN(n_actions, frame_stack=FRAME_STACK).to(device)
    target_net = DQN(n_actions, frame_stack=FRAME_STACK).to(device)
    if resume_path is not None:
        policy_net.load_state_dict(torch.load(resume_path, map_location=device, weights_only=True))
        logger.info(f"Resumed model from {resume_path}")
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    buffer = ReplayBuffer(MEMORY_SIZE)

    best_avg = 0
    steps_done = 0
    best_progress = 0

    for ep in range(1, num_episodes + 1):
        obs, _ = env.reset()
        ep_reward = 0.0
        ep_losses = []
        ep_steps = 0

        while True:
            action, eps = select_action(
            obs, policy_net, steps_done, n_actions, device, eps_start, eps_end, eps_decay)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            buffer.push(obs, action, reward, next_obs, terminated)

            obs = next_obs
            ep_reward += reward
            steps_done += 1
            ep_steps += 1

            # 累積夠多經驗後，每 TRAIN_FREQ 步更新一次網路
            if len(buffer) >= LEARN_START and steps_done % TRAIN_FREQ == 0:
                loss = optimize_model(policy_net, target_net, buffer, optimizer, device)
                ep_losses.append(loss)

            if terminated or truncated:
                break

        max_prog = env.unwrapped.max_progress
        recent_progs.append(max_prog)
        avg_prog = sum(recent_progs) / len(recent_progs)
        avg_loss = sum(ep_losses) / len(ep_losses) if ep_losses else 0.0

        # 打破最遠紀錄就存檔！
        if max_prog > best_progress:
            best_progress = max_prog
            torch.save(policy_net.state_dict(), save_path)

        if len(recent_progs) == 20 and avg_prog > best_avg:
            best_avg = avg_prog
            torch.save(policy_net.state_dict(), "mario_dqn_ft_best_avg.pth")

        if ep % 10 == 0 or ep == 1:
            logger.info(
                f"Ep {ep:4d} | Steps: {steps_done:7d} | EpSteps: {ep_steps:3d} | "
                f"MaxProg: {max_prog:4d} | AvgProg: {avg_prog:6.1f} | (Best: {best_progress:4d}) | "
                f"Reward: {ep_reward:6.2f} | Eps: {eps:.3f} | Loss: {avg_loss:.4f}"
            )

    torch.save(policy_net.state_dict(), "mario_dqn_last.pth")
    env.close()

def select_action_lookahead(env, obs, policy_net, device, depth=4):
    base_env = env.unwrapped

    # 1. 先取得 CNN 的直覺動作排名（由高到低）
    with torch.no_grad():
        state_t = torch.from_numpy(np.array(obs)).unsqueeze(0).to(device)
        q_vals = policy_net(state_t)[0]
        ranked_actions = torch.argsort(q_vals, descending=True).tolist()

    # 2. 拍快照，切到無頭全速思考模式
    snap = base_env.save_snapshot()
    orig_debug = base_env.debug
    base_env.debug = False
    base_env.pyboy.set_emulation_speed(0)

    def simulate(first_action):
        """模擬做完 first_action 後跟著 CNN 跑 depth 步，回傳 (是否安全, 累積獎勵)"""
        base_env.load_snapshot(snap)
        sim_frames = deque(obs, maxlen=FRAME_STACK)
        total_r = 0.0
        for step_i in range(depth):
            if step_i == 0:
                a = first_action
            else:
                with torch.no_grad():
                    s_t = torch.from_numpy(np.array(sim_frames)).unsqueeze(0).to(device)
                    a = policy_net(s_t).argmax(dim=1).item()
            frame, r, term, trunc, _ = base_env.step(a)
            sim_frames.append(frame)
            total_r += r
            if term:
                return (r > 0), total_r  # 過關(r>0)算安全，死亡(r<0)算危險！
            if trunc:
                return False, total_r
        return True, total_r

    # 3. 先試 CNN 最想做的第 1 名：安全就直接出招！（快 8 倍、不會發呆）
    chosen_action = ranked_actions[0]
    safe, _ = simulate(chosen_action)

    # 4. 只有偵測到快死時，才展開其他動作尋找生路！
    if not safe:
        best_r = -float("inf")
        for candidate in ranked_actions[1:]:
            c_safe, c_r = simulate(candidate)
            if c_safe and c_r > best_r:
                best_r = c_r
                chosen_action = candidate

    # 5. 還原快照與正常畫面速度
    base_env.load_snapshot(snap)
    base_env.debug = orig_debug
    base_env.pyboy.set_emulation_speed(1 if orig_debug else 0)

    return chosen_action

def play(model_path="mario_dqn_best_avg.pth", episodes=20):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pyboy = PyBoy("Super_Mario_Land.gb", window="SDL2")
    env = MarioEnv(pyboy, frame_skip=FRAME_SKIP, max_stuck_steps=MAX_STUCK_STEPS, debug=True)
    env = FrameStackObservation(env, stack_size=FRAME_STACK)

    policy_net = DQN(env.action_space.n, frame_stack=FRAME_STACK).to(device)
    policy_net.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    policy_net.eval()

    for ep in range(1, episodes + 1):
        obs, _ = env.reset()
        ep_reward = 0.0
        while True:
            action = select_action_lookahead(env, obs, policy_net, device, depth=5)
            # 幾乎完全照 CNN 決策（留 2% 隨機避免卡在同一個動作死循環）
            #if random.random() < 0.02:
            #    action = env.action_space.sample()
            #else:
            #    with torch.no_grad():
            #        state_t = torch.from_numpy(np.array(obs)).unsqueeze(0).to(device)
            #        action = policy_net(state_t).argmax(dim=1).item()

            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            if terminated or truncated:
                logger.info(f"Play Ep {ep} | MaxProg: {env.unwrapped.max_progress} | Reward: {ep_reward:.2f}")
                break

    env.close()

if __name__ == "__main__":
    #train(
    #    num_episodes=1000,
    #    save_path="mario_dqn_ft.pth",
    #    resume_path="mario_dqn_best_avg.pth",
    #    lr=3e-5,
    #    eps_start=0.10,
    #    eps_end=0.02,
    #    eps_decay=50_000,
    #)
    play("mario_dqn_ft_best_avg.pth", episodes=5)