# DQN Super Mario Land

這個項目使用深度Q網路 (DQN) 訓練AI代理玩Super Mario Land遊戲。使用PyBoy模擬器、Gymnasium強化學習框架和PyTorch神經網路庫。

## 功能特點

- 使用CNN架構的DQN代理
- 自定義的Mario環境，基於PyBoy和Gymnasium
- 經驗回放記憶體
- ε-貪婪策略進行動作選擇
- 目標網路更新

## 依賴項

- Python 3.15
- PyTorch 2.16.0(cuda 13.2)
- Gymnasium 1.4.0
- PyBoy 2.9.1
- NumPy 2.5.5
- pillow

## 安裝

1. 安裝Python依賴項：

   ```bash
   pip install gymnasium pyboy numpy pillow
   pip3 install torch --index-url https://download.pytorch.org/whl/cu132
   ```
2. 確保有Super Mario Land ROM文件 (`Super_Mario_Land.gb`) 在項目根目錄。

## 使用方法

運行訓練腳本：

```bash
python main.py
```

腳本將開始訓練DQN代理玩Super Mario Land。

## 環境描述

### 觀察空間 (Observation Space)

使用 PyBoy 的 `game_area()` 並套用內建的 `mapping_minimal`，將遊戲畫面（不含頂部計分列）簡化為 `16 × 20` 的語意網格，再透過 Gymnasium 的 `FrameStackObservation` 堆疊連續 4 幀，以捕捉移動方向與速度。

- **單幀形狀**：`(16, 20)，dtype=uint8`，數值範圍 `0 ~ 4`
- **疊幀後形狀**：`4 幀 × 4 語意圖層 = (16, 16, 20)）`（輸入神經網路前再進行前處理／編碼）


### 網格數值對照表 (`mapping_minimal`)
來源根據GameWrapperSuperMarioLand API

| 數值 | 類別 | 包含物件 |
| ---- | ---- | -------- |
| 0 | 空氣 / 背景 | 空白區域、純背景裝飾 |
| 1 | 玩家 | Mario（含飛機／潛水艇形態） |
| 2 | 獎勵道具 | 金幣、香菇、愛心、星星、過關拉桿 |
| 3 | 實體方塊 | 地板、磚塊、問號磚、水管、移動平台 |
| 4 | 敵人與危險物 | 敵人、子彈、刺、爆炸等 |


### 動作空間 (Action Space)

動作空間是離散的，有8個可能動作：

| 動作值 | 動作名稱    | 描述              |
| ------ | ----------- | ----------------- |
| 0      | NOOP        | 無操作            |
| 1      | RIGHT       | 向右移動          |
| 2      | LEFT        | 向左移動         |
| 3      | JUMP        | 跳 (A鍵)        |
| 4      | FIRE      | 發射 (B鍵)            |
| 5      | RIGHT_RUN | 跑步向右 (右 + B)            |
| 6      | RIGHT_JUMP  | 跳躍向右 (右 + A)」          |
| 7     | RIGHT_RUN_JUMP   | 跑步向右 (右 + A + B) |

說明：Frame Skip = 4（每次決策按住該按鍵組合推進 4 幀）


### 獎勵系統 (Reward System)

說明：獎勵由環境內部讀取 PyBoy game_wrapper 狀態（level_progress、lives_left、world）計算，與給 CNN 看的 game_area 分離。

| 條件                                     | 獎勵         |
| ---------------------------------------- | ------------ |
| 突破最遠進度 (level_progress > max_progress) | +(level_progress - max_progress) * 0.1         |
| 通關（world 或 stage 改變，即 world tuple 變化） | +15.0 |
| 死亡 (lives_left 減少) | -15.0 |
| 每步時間懲罰                             | -0.01         |


### 終止條件 (Termination Conditions)

- **terminated**: 死亡（失去 1 條命即結束本局）或成功通關。過一關就給 +15.0 並 terminated = True（先確保能穩定通 1-1）。
- **truncated**: 卡關（連續 150 步未突破最遠進度）或關卡時間歸零。


### DQN架構

One-Hot + CNN 架構

- **輸入**: (batch, 4, 16, 20) → One-Hot（去 0）→ (batch, 16, 16, 20)
- **Conv1**: 16 → 32，3×3, stride=1, padding=1 + ReLU（輸出 32×16×20）
- **Conv2**: 32 → 64，3×3, stride=2, padding=1 + ReLU（輸出 64×8×10）
- **Conv3**: 64 → 64，3×3, stride=2, padding=1 + ReLU（輸出 64×4×5）
- **Flatten**: 1280
- **FC1**: 1280 → 256 + ReLU
- **FC2**: （輸出）：256 → 8


### 訓練參數

- **BATCH_SIZE**: 64
- **GAMMA**: 0.99
- **EPS_START**: 1.0
- **EPS_END**: 0.05
- **EPS_DECAY**: 500000
- **TAU**: 0.005
- **LR**: 1e-4
- **MEMORY_SIZE**: 100000
- **FRAME_STACK**: 4
- **FRAME_SKIP**: 4
- **MAX_STUCK_STEPS**: 150
- **LEARN_START**: 5_000
- **TRAIN_FREQ**: 4


## 參考資料

- [Gymnasium](https://gymnasium.farama.org/)
- [PyBoy Documentation](https://docs.pyboy.dk/)
- [PyBoy Mario Land API](https://docs.pyboy.dk/plugins/game_wrapper_super_mario_land.html)
- [Super Mario Land RAM Map](https://datacrystal.tcrf.net/wiki/Super_Mario_Land/RAM_map)
- [PyTorch DQN Tutorial](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)
