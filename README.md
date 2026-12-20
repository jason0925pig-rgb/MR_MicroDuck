# MR MicroDuck

> 在 PICO 4 Ultra 的混合现实里，把整个房间变成 Microduck 机器人的游乐场。  
> A WebXR mixed-reality robot pet powered by MuJoCo WASM and open-source PPO policies.

**MR MicroDuck** 是一个运行在 PICO 4 Ultra 浏览器里的 WebXR 混合现实应用。它把开源双足机器人 **Microduck** 放进你的真实房间：小鸭由 MuJoCo WASM 实时物理仿真驱动，动作来自开源 PPO 策略的神经网络推理，而不是预录动画；你可以用双手手势托起它、推倒它、给它抹布，也可以用中文语音让它鞠躬、单脚站、跳两下、转两圈。

## 演示视频

https://github.com/user-attachments/assets/84847e6a-eb96-491d-a688-5e3085b1cfb6

<sub>PICO 4 Ultra 实机录屏，98 秒中文字幕版。备用下载：[assets/demo.mp4](assets/demo.mp4)（720p，约 8 MB）。</sub>

## 功能特性

- **真实物理仿真**：MuJoCo WASM 在浏览器内以 5 ms 子步长运行，15 个关节角（含嘴部）由物理引擎积分，不是关键帧动画。
- **开源 PPO 策略驱动**：站立/行走、坐下/起立、前滚翻、低头捡拾、礼貌鞠躬、开心跳、金鸡独立共 7 套开源策略，经 50 Hz MLP 推理直接输出关节控制。
- **WebXR 混合现实**：PICO 4 Ultra 透视画面 + 手部追踪，虚拟小鸭站在真实床面、桌面、箱顶和地板上，支持抓取、抛下、物理碰撞、摔倒与自主翻身。
- **房间感知与碰撞**：读取 WebXR 实时平面，并把内置扫描房间几何对齐到真实空间；墙壁、床、桌子等表面参与碰撞与落点判断。
- **手势交互**：右手单捏指定目标点走过去；右手双捏放下抹布，小鸭会走过去用嘴叼起并送回到你手边；左手单捏坐下/起立；左手双捏前滚翻。
- **触觉与情绪反馈**：从任意方向碰到小鸭会产生物理接触；轻抚头部触发官方 `excited` 情绪与真实叫声，快速推碰则会把小鸭推倒。
- **头显内离线语音**：基于 Vosk 中文小模型 + Vosklet WASM，使用闭集语法识别「你好 / 金鸡独立 / 跳两下 / 转两圈 / 小鸭小鸭」，不依赖云端。
- **桌面调试模式**：没有头显也能在浏览器里预览、操作和调试。

## 交互方式

### MR 手势（PICO 4 Ultra）

| 手势 | 效果 |
| --- | --- |
| 右手单捏地面 / 表面 | 把小鸭放到该位置；已放下时指定目标点走过去 |
| 右手双捏 | 在指向位置放一块抹布，小鸭走过去叼起来并送回你手边 |
| 右手捏住小鸭 | 抓起小鸭；松手后掉落，可放到桌面/箱顶 |
| 手从任意方向接触小鸭 | 物理推碰；慢了是轻抚（`excited` 情绪 + 叫声），快了会推倒它，它会自己翻身站起来 |
| 左手单捏 | 坐下 / 重新站起来 |
| 左手双捏 | 前滚翻 |

> 进入 MR 时需要先允许麦克风权限（语音监听会随 MR 会话自动启动）。

### 离线语音口令

| 口令 | 动作 |
| --- | --- |
| 「你好」 | 礼貌鞠躬后回到站姿 |
| 「金鸡独立」 | 单脚站立并保持约 2 秒 |
| 「跳两下」 | 原地 Happy Hop 两次 |
| 「转两圈」 | 原地逆时针转两圈 |
| 「小鸭小鸭」 | 点头张嘴、发出叫声，头顶显示「我在」 |

语音识别在头显浏览器内离线运行，只匹配上述口令；环境嘈杂时会直接忽略而非误触发。

### 桌面预览

- 鼠标左键点击地面：让小鸭走到目标点
- 按住小鸭拖动并松开：抓起 / 丢下
- 快捷键与按钮：`Q` 放抹布、`C` 坐 / 站、`F` 前滚翻、`P` 推一把、`R` 重置
- 页面按钮：启用/暂停语音识别（需要麦克风权限）

## 快速开始

### 环境要求

- **桌面调试**：Node.js 20+ 与 npm，现代浏览器
- **PICO 4 Ultra**：已开启 USB 调试的 PICO 4 Ultra、Android `adb`
- 语音功能需要允许麦克风权限

### 1. 桌面预览

```bash
cd web
npm install
npm run dev
```

打开 <http://localhost:5173/microduck.html>。

### 2. 部署到 PICO 4 Ultra

保持头显通过 USB 连接电脑并已授权调试，然后在仓库根目录运行：

```powershell
pwsh ./scripts/launch_pico.ps1
```

脚本会自动完成三件事：执行 `adb reverse tcp:5173 tcp:5173`、启动 `vite preview` 服务、用 PICO 浏览器打开 `http://localhost:5173/microduck.html`。首次运行如果还没有 `web/dist`，会先自动执行 `npm install` 和 `npm run build`。

也可以手动启动：

```bash
cd web
npm install
npm run build
npm run preview
# 另开终端：
adb reverse tcp:5173 tcp:5173
adb shell am start -a android.intent.action.VIEW -d http://localhost:5173/microduck.html
```

> WebXR 需要安全上下文（HTTPS 或 localhost），通过 `adb reverse` 访问 `http://localhost:5173` 即可满足；直接访问电脑局域网 IP 的 HTTP 页面通常无法进入 MR。

戴过头显后，在页面中点击「进入 PICO 4 Ultra MR 空间」，按提示允许麦克风，然后用右手单捏把第一次出现的小鸭放到地面或床面。

## 项目结构

```text
.
├── assets/
│   ├── demo.mp4                 # README 演示视频（720p 中文字幕）
│   └── poster.jpg               # 视频封面
├── scripts/
│   └── launch_pico.ps1          # 一键构建 / 启动服务 / 推送到 PICO
├── web/
│   ├── microduck.html           # 页面骨架与 HUD / 控制面板
│   ├── package.json
│   ├── src/microduck/
│   │   ├── main.ts              # 场景、交互逻辑、手势与语音事件编排
│   │   ├── mujocoDuck.ts        # MuJoCo WASM 仿真封装
│   │   ├── controller.ts        # 50 Hz 策略控制器、步态与情绪裁剪
│   │   ├── policyNet.ts         # MLP 推理（读取策略 .bin 权重）
│   │   ├── brain.ts             # 小鸭行为状态机（走、叼抹布、掉落、推倒……）
│   │   ├── xr.ts                # WebXR 会话、手部追踪与捏合识别
│   │   ├── hands.ts             # 透视画面上的虚拟手骨架
│   │   ├── room.ts              # 房间几何与碰撞 / 落脚面判断
│   │   ├── roomView.ts          # 房间几何可视化
│   │   ├── roomAlign.ts         # 内置房间与实时平面配准
│   │   ├── voice.ts             # Vosk WASM 离线语音与命令匹配
│   │   ├── audio.ts             # WebAudio 合成叫声 / 语音片段
│   │   ├── effects.ts           # 目标环、接触阴影、3D Toast 等
│   │   ├── props.ts             # 抹布、平台等道具
│   │   ├── duck.ts / duckView.ts # 状态类型与模型视图同步
│   │   └── types.ts
│   └── public/
│       ├── models/microduck/    # GLB、MJCF/STL、策略权重、情绪、房间、ASR 模型
│       ├── mujoco/mujoco.wasm   # MuJoCo WASM 运行时
│       └── monosklet/           # Vosklet WASM 语音运行时
├── .gitignore
└── README.md
```

## 实现说明

### 仿真与策略

- `web/public/models/microduck/mjcf/robot_groundcontact.xml` 是带地面接触的 Microduck MJCF 模型；MuJoCo WASM 以 5 ms 时间步长运行，每 20 ms（50 Hz）推进一次策略控制。
- 每个策略是一个 61 维观测输入的 MLP（`61 → 512 → 256 → 128 → 14`，ELU 激活），权重从开源的 Microduck ONNX 策略导出为 Float32 `.bin`，由 `policyNet.ts` 在浏览器里推理。
- 7 套动作：`velstand`（站立/行走）、`sitstand`（坐下/起立）、`roulade`（前滚翻）、`ground_pick`（低头叼取）、`polite_bow`（礼貌鞠躬）、`happy_hop`（开心跳）、`flamingo`（金鸡独立）。
- 行为层 `brain.ts` 负责把复杂任务（走向抹布、叼起、送回手边、被推倒后翻身、掉落判断）拆成短策略片段与闭环位置控制。

### 房间与碰撞

- 进入 MR 后读取 WebXR 平面并尝试与 `web/public/models/microduck/room/room.json` 配准；内置房间几何来自作者卧室的一次扫描，用于让床、桌子、箱体和墙面参与落脚与碰撞判断。
- 在别的房间使用时，可以直接替换 `room.json`（或只依赖实时平面检测）；不保证内置房间几何对其他房间开箱即用。

### 语音

- 语音模型为 `web/public/models/microduck/asr/cn-small.tar`（Vosk `vosk-model-small-cn-0.22`），由页面里的 Vosklet Worker 加载。
- 识别器使用闭集语法（「你好」「金鸡独立」「跳两下」「转两圈」「小鸭小鸭」等），并在匹配层做同音容错；未命中口令统一忽略，避免环境人声误触发。

## 策略与第三方资源

本仓库不训练新策略，以下资源来自开源社区，特此致谢：

| 资源 | 来源 | 说明 |
| --- | --- | --- |
| Microduck 机器人硬件与模型 | [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck) | 机器人结构与运行时参考 |
| Microduck RL 环境与 MJCF | [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) | Apache-2.0；3D 网格模型文件为 CC BY-NC-SA 4.0（Pollen Robotics） |
| PPO 策略权重 | [pollen-robotics/microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies) 及社区 ONNX 策略 | 见 `policies/manifest.json` 来源说明 |
| 情绪动作与叫声 | [pollen-robotics/microduck-emotions](https://github.com/pollen-robotics/microduck-emotions) | 情绪关键帧与官方叫声 |
| 离线语音 | [Vosk](https://alphacephei.com/vosk/) / [Monosklet](https://github.com/alphacephei/monosklet) | 中文小模型 + Vosklet WASM 运行时 |
| 物理引擎 | [MuJoCo](https://github.com/google-deepmind/mujoco) | `@mujoco/mujoco` WASM，Apache-2.0 |
| 渲染 | [three.js](https://threejs.org/) | MIT |

> 第三方模型/网格/策略受各自上游许可约束；其中 Microduck 3D 网格为 **CC BY-NC-SA 4.0（非商业）**，使用或二次分发前请阅读对应上游许可。

## 已知限制

- PICO 4 Ultra 实机 WebXR 手势与麦克风权限需要在头显内确认；不同系统版本的权限弹窗可能略有差异。
- 语音模型首次加载需要几秒并占用约 65 MB 缓存；仅支持中文口令表中的固定短语。
- 房间碰撞依赖扫描几何/实时平面质量；换房间后若未重新扫描或替换 `room.json`，家具边缘可能与画面不完全重合。
- 策略在浏览器内实时推理，低性能设备上帧率下降时物理仿真会自动限制补帧上限以避免雪崩。