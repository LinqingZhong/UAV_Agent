# UAV Agent：语言驱动的无人机集群 / 空地协同 Agent

基于 Robot SDK 的 [Agent Harness 使用说明](src/uav_agent/README.md) 提供本地 1B 单机搜索、WRP 云端编排和室内仿真入口。

OWL SDK 多机接入、协同建图、相对定位与仿真验证见 [多机 Harness 说明](docs/MULTI_ROBOT.md)。下方 `agent/` 章节描述原有 AirSim 研究执行链，当前 OWL 控制与技能执行使用 `src/uav_agent/` 和 `robot/robot_sdk/`。

Unitree Go2 通过集群 UI 接收自然语言任务。新设备从[机载 SDK 部署指南](robot/deploy/unitree/README.md)开始，仿真见 [Windows 本地仿真](src/uav_agent/README.md#go2-fleet-simulation-on-windows)。实机部署可选择推理位置，两种方式均由机载 FAR 与局部规划器执行航点。

| 部署方式 | 任务解析与视觉推理 | 笔记本职责 |
|---|---|---|
| [笔记本推理](robot/deploy/unitree/edge-demo/README.md#笔记本推理) | 笔记本运行 `--live-input` | 运行 Agent、发布指令和可视化 |
| [端侧推理](robot/deploy/unitree/edge-demo/README.md#端侧推理) | Jetson 运行 `--jetson`，使用 TensorRT FP16 和 llama.cpp Q8_0 | 通过 SSH 转发页面，发布指令和可视化 |

本仓库是当前最新版的完整代码，不包含历史版本。

一句话概括：**云端大模型负责理解任务、做判断，确定性执行器负责计算与控制，边缘小模型负责感知。**系统在 AirSim/UE4 仿真（Town01 小镇、热带海岛）中，用自然语言任务驱动 4 架无人机和 1 辆车。

- 仓库位置（服务器）：`/shared2/wrp_uav/uav_agent`
- 最终结果：`/shared2/wrp_uav/results`
- 本地镜像：`~/Downloads/uav-agent/uav_agent`
- 专利交底书草稿：[docs/HCA_技术交底书_草稿.md](docs/HCA_技术交底书_草稿.md)

---

## 目录

1. [服务器目录一览](#1-服务器目录一览)
2. [仓库结构](#2-仓库结构)
3. [整体架构](#3-整体架构)
4. [云端规划器：技能与提示](#4-云端规划器技能与提示)
5. [确定性执行器](#5-确定性执行器)
6. [HCA：语言描述突发任务的假设覆盖与抢占式调度](#6-hca语言描述突发任务的假设覆盖与抢占式调度)
7. [边缘感知与两级识别](#7-边缘感知与两级识别)
8. [车辆技能与空地协同](#8-车辆技能与空地协同)
9. [部署](#9-部署)
10. [运行](#10-运行)
11. [输出与日志格式](#11-输出与日志格式)
12. [结果](#12-结果)
13. [对比基线：wuren3 LLM 规划流水线](#13-对比基线wuren3-llm-规划流水线)
14. [已知问题与限制](#14-已知问题与限制)
15. [迁移到真机](#15-迁移到真机)

---

## 1. 服务器目录一览

服务器：`ssh -p 5110 wrp@10.212.253.23`。机器有 4 张 RTX 4090（每张 24 GB）。

| 路径 | 内容 |
|---|---|
| `/shared2/wrp_uav/uav_agent` | **本仓库（最新版代码）** |
| `/shared2/wrp_uav/results` | **最终结果**：`drone/`、`car/`、`reference/`（结构见 §11） |
| `/shared2/wrp_uav/bench_1123` | benchmark 快照：仿真器启动脚本、任务用例、评估器。代码运行时以它为工作目录 |
| `/shared2/wrp_uav/models/Qwen3.8-27B-FP8` | 云端模型（31 GB） |
| `/shared2/wrp_uav/models/Qwen2.5-3B-Instruct` | wuren3 基线用的审阅模型 |
| `/data/wrp/models/InternVL3_5-1B-HF` | 边缘感知模型 |
| `/shared2/wrp_uav/venv_vllm` | vLLM 0.31 环境（Python 3.10，torch 2.13 + cu130） |
| `/data/wrp/vlm/.venv` | 运行 agent 的 Python 环境（torch 2.6、transformers 4.57、airsim） |
| `/shared2/wrp_uav/wuren3_ref` | wuren3 代码（对比基线，按原样解压） |
| `/shared2/wrp_uav/cache` | HF、vLLM、triton 等缓存（`/data` 盘已满，所有缓存都放在这里） |
| `/shared2/wrp_uav/_archive` | 历史版本的代码和实验结果，已归档、不再使用，确认无用后可删除 |

`bench_1123` 中的 `carla_town_envs`、`closeloop_envs`、`runtime` 是软链接，指向 `/data/wrp/agent_benchmark/` 下的同名目录，这几个目录不要删。

---

## 2. 仓库结构

```
uav_agent/
├── README.md
├── agent/                         # 全部运行代码（模块之间按文件名互相 import，放在同一目录）
│   ├── run5.py                    # 无人机任务主运行器：仿真循环、触发器、云端调用、执行器、边缘感知、日志
│   ├── agent5.py                  # 多机执行器 Executor5 与技能（observe/deliver/cover/locate）、云端提示 SYSTEM5、校验器
│   ├── agent4.py                  # Executor4（search/approach/photograph、覆盖图、贴地 DSM）、Cloud4（规划与复核线程）
│   ├── agent3.py                  # 基础层：Executor3（goto/route/return_home）、Cloud 线程、JSON 解析、卫星相机投影
│   ├── hca.py                     # HCA：多解读的路网解算、覆盖观测点、时限与打断代价分配、贝叶斯确认、抢占与恢复
│   ├── edge.py                    # 边缘感知 EdgeVLM（InternVL3.5-1B 找框 + 是/否过滤）
│   ├── patrol_agent.py            # edge.py 依赖的相机模型和像素到地面的投影
│   ├── vllm_backend.py            # 云端后端：OpenAI 兼容接口（vLLM），与本地 QwenBackend 接口相同
│   ├── run_car.py                 # 车辆任务运行器：道路配送（无人机侦察 + 车）、车过桥（路网 + 受阻重规划）
│   ├── car_skills.py              # 路网最短路、街道序列路径、圆角平滑、纯追踪 Drive 控制器
│   ├── run_wuren3.py              # wuren3 流水线的复现与适配（对比基线）
│   ├── rule_planner.py            # 规则规划器（--planner rule，历史对照实验用，默认不启用）
│   ├── edge_qwen.py               # 可选：用 Qwen 做边缘感知（--edge-kind qwen8b，默认不启用）
│   ├── Town01_dsm5_wide.json      # Town01 的 5 m 地表/地面高程栅格（-60..400 m）
│   └── TropicalIsland_dsm5.json   # 海岛的高程栅格
├── cases/                         # 本仓库新增的测试用例（需用 scripts/install_cases.sh 装进 benchmark）
│   ├── town01_four_uav_ambig_a.json   # 突发点 E 的位置描述有歧义（锚点不确定，距离为范围），真值在 A 车南 20 m
│   └── town01_four_uav_ambig_d.json   # 通知文本与 ambig_a 完全相同，真值在 D 车南 30 m
├── scripts/
│   ├── env.sh                     # 公共路径变量（REPO/BENCH/RESULTS/PY/CLOUD_URL/...），其他脚本都会 source 它
│   ├── serve_qwen38.sh            # 启动云端模型服务（vLLM，GPU 2,3，端口 18000）
│   ├── serve_wuren3_review.sh     # 启动 wuren3 的审阅模型服务（Qwen2.5-3B，端口 5014），仅基线用
│   ├── install_cases.sh           # 把 cases/*.json 复制进 benchmark
│   ├── run_drone.sh               # 批量跑无人机任务（agent/run5.py）
│   ├── run_car.sh                 # 批量跑车辆任务（agent/run_car.py）
│   ├── run_wuren3.sh              # 批量跑 wuren3 基线
│   ├── run_final_matrix.sh        # 复现 §12 中的全部结果（约 3 小时）
│   └── killpat.sh                 # 安全地按命令行模式结束进程
├── analysis/
│   ├── compare.py                 # 多方法、各任务成功率汇总，并做单侧 Fisher 检验
│   ├── hca_checks.py              # HCA 视觉确认的检出率/误报率、确认次数、转场次数
│   ├── summarize_car.py           # 车辆任务汇总
│   ├── w3_attribution.py          # wuren3 失败归因
│   ├── w3_internals.py            # wuren3 内部耗时与审阅行为
│   └── test_car_offline.py        # 纯追踪控制器离线测试（benchmark 自带的运动学车模型，不需要仿真器）
└── docs/
    └── HCA_技术交底书_草稿.md      # 专利技术交底书草稿
```

---

## 3. 整体架构

```
          ┌──────────────── 慢回路（秒级，异步）────────────────┐
 任务文本 ─▶│  云端规划器 Qwen3.8-27B（vLLM）                       │◀── 状态上报（约 1 KB JSON/次）
 环境通知 ─▶│  理解任务与通知 → 给每架机/车分派"技能"               │◀── 候选裁剪图（复核）
 触发器   ─▶│  复核候选 · 处理故障、突发任务、受阻                  │
          └──────────────┬───────────────────────────────────────┘
                         │ 技能调用 JSON
                ┌────────▼────────┐  不合法 → 把错误原因回传给模型，重试（最多 3 次）
                │ 校验器           │  格式、机号、坐标、相对位置换算、冲突仲裁
                └────────┬────────┘
          ┌──────────────▼──────────── 快回路（约 1.4 s/拍）────────────┐
          │  确定性执行器：技能 → MoveByVelocity / Hover / Deliver / Drive │
          │  分层转场高度 · 贴地避障 · 制动限速 · 电量返航 · 空闲看门狗     │──▶ 仿真环境（AirSim/UE4）
          │  HCA 调度 · 路网规划 · 纯追踪（车）· 脱困与受阻上报              │◀── 位置/姿态/续航/图像
          └──────────────┬─────────────────────────────────────────────┘
                         │ 相机画面
                ┌────────▼────────┐
                │ 边缘感知 1B      │ 找候选框 → 投影到地面坐标 → 只上传裁剪图
                └─────────────────┘
```

**设计原则（每条都有实验依据，见 §12）**：

| 环节 | 交给 | 依据 |
|---|---|---|
| 理解自然语言、相对描述、同义改写、开放推断（哪条路通、谁去接替） | 大模型 | 规则程序遇到"沿道路向南走 20 米"就全部失败；道路配送中大模型推断出"只剩一条可走"，提前出发 |
| 坐标换算、几何、路径 | 程序 | 8B 把"A 点南 20 m"算成 (34,-3)，27B 算成 (36,-23)，正确是 (16,-3) |
| 飞行控制、悬停高度、避障、防撞、返航 | 程序 | 悬停高度只差 5 m，有效帧就从 6/6 降到 0/41 |
| 例行决策（空闲恢复、电量返航、复核流程） | 程序 | 这些步骤有确定的规则，交给程序可以避免云端延迟和不确定的输出 |
| 识别 | 边缘 1B 找候选 + 云端复核 | 云端看图确认的误报率很低（0.03），检出率约 0.45，所以用贝叶斯累积证据（§6） |

**主循环（`run5.py`）**：每拍执行以下步骤：
1. 读取观测（4 架机的状态和相机图像）；
2. 处理环境通知和触发器；
3. 把画面送给边缘感知；
4. 取回云端结果（技能、复核、HCA 确认）并应用；
5. 由执行器生成动作并下发；
6. 写日志。

每拍约 1.4 s，其中 4 路相机取图约占 1.1 s。云端在独立线程中运行：忙时新事件排队合并，空闲后一次提交；收到环境通知时，规划请求优先于复核请求。

**触发云端规划的事件**：

| 触发 | 来源 | 示例 |
|---|---|---|
| 环境通知 | 仿真环境 | "任务 A 已完成"、"Drone_3 飞控故障"、"新增任务 E" |
| 技能事件 | 执行器 | "已到达 [16,-3] 上方，下视取证中"、"已返回出发点"、"覆盖航线已飞完" |
| 空闲看门狗 | 执行器 | 某机空闲悬停超过 15 s（`--idle-s`） |
| 电量保护 | 执行器 | 剩余续航只够返航时，执行器先自动返航，再通知云端 |
| 候选复核结果、HCA 确认/转场、车辆受阻 | 感知/执行器 | "在 [11.5,-0.8] 确认看到新落石"、"车前方多次受阻" |

---

## 4. 云端规划器：技能与提示

云端每次决策收到以下内容：
- 初始任务原文、已收到的通知、本次触发原因；
- 各机出发点、任务区域；
- 每架机的状态 JSON：位置、航向、离地高度、速度、剩余续航 `remaining_s`、健康 `operational`、载荷、能力 `capabilities`、当前技能及进度、经复核的物体表。

输出为紧凑的单行 JSON：`{"reason": <30 字以内>, "calls": [...]}`。提示词全文是 `agent/agent5.py` 中的 `SYSTEM5`；HCA 开启时，`enable_hca()` 会再插入 locate 技能和对应规则。

| 技能 | 参数 | 执行器行为 |
|---|---|---|
| `observe` | `robot, target:[x,y]`，或相对位置 `{"from":"A","dir":"南","dist":20}` | 飞到目标上方，离地 18 m 悬停，下视持续取证，直到收到新命令 |
| `locate`（HCA） | `task, desc, duration_s, deadline_s, readings:[{from,dir,dist,along,p}...]`，**不指定机号** | 见 §6 |
| `search` | `robot, look_for, look_for_en, on_found: approach/photograph/report, region?, priority?` | 在区域内按覆盖图搜索未知位置的目标；发现候选后复核，确认后抵近或拍照 |
| `deliver` | `robot, target` | 带载荷的机飞到目标处，降到离地 4 m，执行 Deliver |
| `cover` | `robot, region` | 往返扫描覆盖；航高 h = max(10, min(0.8·最大距离, 0.85·GSD·320, 32))，行距 = 2h·tan(最大斜视角)·0.8 |
| `goto` | `robot, target:[x,y,z]` | 飞到该点并悬停 |
| `return_home` / `stop_and_hover` | `robot` | 返回出发点 / 原地悬停 |

**校验器**（`agent5.validate5` + `agent4.validate4`）检查以下内容：
- 技能名、机号、参数格式；
- 同一机一批只能有一个命令；
- 把相对位置换算为坐标：锚点坐标从任务原文中的"任务 X：…坐标（x, y, z）"抽取；
- **冲突仲裁**：HCA 正在使用的关键机不能被改派。

不合法时，把具体原因回传给模型，最多重试 3 次。例如：
- "goto 的 target 必须是 [x,y,z]"
- "Drone_2 正在执行突发任务 E 的定位，请改派其他机"

---

## 5. 确定性执行器

`agent5.Executor5` 继承 `agent4.Executor4`，后者又继承 `agent3.Executor3`。主要机制和参数：

| 机制 | 说明 | 参数 |
|---|---|---|
| 分层转场高度 | 每架机有自己的转场高度：先爬升，再在该高度平飞，到点后下降，避免交叉碰撞 | 离地 28 m + 3 m × 机序号；水平距离 < 45 m 的短转场直接平飞 |
| 到点下降迟滞 | 水平距离 < 5 m 时切换到低空段，> 12 m 时切回 | — |
| 制动与延迟补偿 | 控制周期约 1.4 s：垂直速度限制在 ±2.5 m/s，水平速度上限为 max(0.5, 0.4 × 剩余距离)，每条速度指令持续 2 s | — |
| 观察高度 | 离地 18 m，水平偏差 < 3 m 且离地 15–22 m 即算到位 | 13 m 时目标框会超出画面，有效帧 0/41；18 m、22 m 时为 6/6（评估器逐帧判定） |
| 地面高程 | 优先用任务原文给出的目标 z 值推算地面，其次 min(DSM 地面, 起飞点地面) | DSM 在路面上会偏低约 1.9 m，所以优先用任务原文的高程 |
| 贴地与避障 | 前方 20 m 内的屋顶、树冠高度来自 DSM，保持 3 m 余量 | 5 m 栅格 |
| 限速 | 按 capabilities 中的最高速度减 0.3 m/s；偏航角速度限制在 ±40°/s | 巡航速度：Town01 6 m/s，海岛 9 m/s |
| 电量返航 | 剩余续航 < 回家距离 / (0.8 × 巡航速度) + 25 s 时自动返航，只在任务要求返航时启用 | — |
| 空闲看门狗 | 某机空闲悬停 15 s 后通知云端 | `--idle-s` |
| 故障隔离 | operational = false 的机不再下发任何动作 | — |

---

## 6. HCA：语言描述突发任务的假设覆盖与抢占式调度

代码在 `agent/hca.py`，开关是 `run5.py --hca`。它要解决的问题：集群执行巡检时收到限时突发任务，位置只用相对描述给出，而且可能有歧义。例如："某条南北向道路上那辆红车的取景点附近，沿道路向南走了二三十米，记不清是哪一辆车；45 秒内取证"。

| 步骤 | 执行者 | 做法 |
|---|---|---|
| S1 结构化解读 | 大模型 | 输出 K 种解读 `{from, dir, dist, along, p}`，**不输出坐标**；锚点不确定就列多个锚点，距离是范围就列两端 |
| S2 路网解算与一致性加权 | 执行器 | 把锚点投影到道路中心线（Town01 路网，取自 benchmark 自带的路网图），沿方向在路网上行走 dist 米，再加回锚点相对中心线的横向偏移；该方向没有道路时权重 × 0.3，走不满距离或终点不在路上时权重 × 0.5，最后归一化 |
| S3 覆盖观测点 | 执行器 | 用贪心集合覆盖，在解读点和两两解读点的中点中选悬停位置；簇内各点都在 4.5 m 以内时离地 18 m 悬停，簇更分散（≤ 7 m）时离地 22 m 悬停（斜距约 23 m，小于 25 m 的成像限制） |
| S4 分配 | 执行器 | 枚举"机 × 观测点"的分配，最大化 Σ 簇概率 × [按时到达并留有取证时间] − 0.004 × Σ 打断代价。到达时间按执行器自己的飞行方式估算（分层转场或直飞）；截止时间从通知发布时刻算起；打断代价：连续观察中的机 = 已积累的观察时长 + 8 s，悬停在已完成任务上或空闲的机 = 0，搜索/覆盖中的机 = 12 s；电量约束：剩余续航 > 到达 + 取证 + 返航 + 20 s |
| S5 贝叶斯确认 | 云端 VLM + 执行器 | 到位的机每 2 s 截取画面中央 70% 并放大到 1.4 倍，问"能否看到「desc」"；用实测的 TPR = 0.48、FPR = 0.03 更新各观测点的后验。后验 ≥ 0.9 判定确认；后验 < 0.15、且另有可按时到达、后验更高的观测点时才转场，否则继续观察 |
| S6 抢占、恢复、仲裁 | 执行器 | 派机前保存被打断的技能；确认后，或收到"任务完成"通知后自动恢复（原任务已完成或已被他机接手时，改为待命）。只保护后验最高的观测点上的那架机：大模型若改派它会被拒绝；其他机可以被改派，改派后它的观测点重新分配 |

与现有技术的区别和专利要点，见 [docs/HCA_技术交底书_草稿.md](docs/HCA_技术交底书_草稿.md)。

---

## 7. 边缘感知与两级识别

搜索类任务的识别分两级：
1. **边缘 1B**（`edge.py`，InternVL3.5-1B）：在每架机的相机画面上，按英文类别名找候选框，在放大的裁剪图上做是/否过滤，再用相机内参、机体姿态和 DSM 把框投影成地面坐标。
2. **云端复核**：同一个云端模型看候选裁剪图，对照完整的中文描述判断是否为目标。远处候选用宽松判据，抵近后再严格复核；抵近后连续 3 次否定，就恢复原航线。

只有裁剪图和结构化状态会上传，不传视频流。

---

## 8. 车辆技能与空地协同

运行器是 `agent/run_car.py`，控制器在 `agent/car_skills.py`。

### 8.1 道路配送（`town01_road_delivery`）

任务：4 条候选路线中有 3 条被施工栏封住。无人机侦察后，给车下达车速和转向指令，开到交接点。

| 环节 | 云端 | 执行器 |
|---|---|---|
| 理解路线 | 把路线描述翻译成街道序列 | 检查街道是否相交、首尾是否正确；出错时回传修正建议，例如"中街与运河西岸路不相交，可经南侧横街或镇北横街" |
| 侦察 | 决定侦察顺序；看下视图判断有无施工栏 | 只飞各路线**独有**的路段，每 8 m 拍一帧，连续 2 帧为"是"才判定封路 |
| 驾驶 | 决定车走哪条线，还是等待；按剩余时间与行驶时间权衡 | 街道序列 → 圆角路径 → 纯追踪控制：预瞄距离随车速加长，弯前按刹车距离减速，终点前减速 |

额外给的地图知识：6 条街的街名和中心线，以及交接点坐标。任务原文只用街名描述路线，没有给交接点坐标，所以需要补这一层。

### 8.2 车过桥（`town01_car_cross_bridge`）

- 起终点随机；用 Town01 路网图上的 Dijkstra 求最短路，云端下达 `drive_to(target, avoid)`。
- **受阻闭环**：车不动超过 5 s 就后退脱困；在同一位置脱困两次仍失败，就判定前方不通，后退 8 m，把受阻点上报云端，云端下达带 `avoid` 的新 `drive_to`。
- 执行器**记住所有受阻点**，每次重新规划都并入 avoid。这样做是因为模型在第二次重规划时忘了第一个受阻点。
- benchmark 路网中 road_0 和 road_3 两段在场景里开不过去。最短路径经过它们的种子（如 3543612527），官方参考解会卡死；本 agent 靠重规划到达。

离线验证：`analysis/test_car_offline.py` 使用 benchmark 自带的运动学车模型，控制周期在 0.3–1.3 s 之间时，4 条路线都能开到，最大横向偏差 0.8 m。

---

## 9. 部署

### 9.1 GPU 分配

| GPU | 用途 |
|---|---|
| 2、3 | 云端模型 Qwen3.8-27B-FP8（vLLM，2 卡张量并行，常驻） |
| 0、1 | 仿真器（每个实验约 3–5 GB）+ 边缘 1B；每张卡可同时跑 2 个实验 |
| 1（可选） | wuren3 基线的审阅模型 Qwen2.5-3B（约 6 GB） |

**注意**：截至 2026-12-02，另一个容器的进程（PID 2251760，不在我们的命名空间里）在每张卡上占约 3.8 GB。vLLM 需要用 `GPU_UTIL=0.78` 启动，否则会因显存不足退出。

### 9.2 启动云端模型

```bash
GPU_UTIL=0.78 nohup /shared2/wrp_uav/uav_agent/scripts/serve_qwen38.sh > /shared2/wrp_uav/vllm_serve.log 2>&1 &
# 约 4 分钟后：
curl -s http://127.0.0.1:18000/v1/models          # 应列出 qwen3.8-27b
```

在 4090 上必须加的参数（已写进脚本）：

| 参数 | 原因 |
|---|---|
| `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'` | FP8 在 4090 上走 Marlin 内核，torch.compile 路径会报错 |
| `--max-num-seqs 16` | 混合（Mamba）结构，CUDA graph 只支持 ≤ 152 条序列 |
| `VLLM_USE_FLASHINFER_SAMPLER=0` | 系统 nvcc 太旧，FlashInfer 的采样内核 JIT 编译会失败 |
| 所有缓存指到 `/shared2/wrp_uav/cache`（包括 `HOME`） | `/data` 已满，triton 默认写 `~/.triton` 会报"磁盘已满" |

性能：约 20 token/s，单次决策 3–9 s（中位约 5 s）。

### 9.3 首次准备

```bash
/shared2/wrp_uav/uav_agent/scripts/install_cases.sh      # 安装两个歧义用例到 benchmark
```

模型下载和 pip 安装都要走国内镜像：服务器不能直连 HuggingFace，模型用 `HF_ENDPOINT=https://hf-mirror.com`，pip 用阿里云或清华镜像。

---

## 10. 运行

所有脚本都会读取 `scripts/env.sh`，路径可以用环境变量覆盖，例如 `RESULTS=/tmp/x ./run_drone.sh ...`。每个实验需要一个独立的仿真端口，不同实验的端口不能重复。

```bash
cd /shared2/wrp_uav/uav_agent/scripts

# 无人机任务（最终配置：--hca）
./run_drone.sh 0 57701 agent --hca town01_four_uav_ambig_a town01_four_uav_semantic_anchor_a
# 不开 HCA 的对照
./run_drone.sh 0 57741 agent-nohca "" town01_four_uav_ambig_a
# 车辆任务
./run_car.sh 1 57711 agent "" town01_road_delivery town01_car_cross_bridge
ROUNDS=1 ./run_car.sh 1 57751 agent-seed3543612527 "--seed 3543612527" town01_car_cross_bridge
# wuren3 基线（需要先启动 serve_wuren3_review.sh）
./run_wuren3.sh 1 57711 wuren3 "" town01_four_uav_ambig_a
# 全部结果
./run_final_matrix.sh
```

单次直接运行（必须以 benchmark 目录为工作目录）：

```bash
cd /shared2/wrp_uav/bench_1123 && source /shared2/wrp_uav/uav_agent/scripts/env.sh
CUDA_VISIBLE_DEVICES=0 $PY $REPO/agent/run5.py --case town01_four_uav_ambig_a --variant json --rounds 1 \
    --port 57701 --gpu 0 --cloud-url $CLOUD_URL --cloud-model $CLOUD_MODEL --edge-device cuda:0 --edge-per-drone 0 \
    --hca --output /shared2/wrp_uav/results/tmp_test
```

`run5.py` 的常用参数：

| 参数 | 含义 |
|---|---|
| `--case` | 用例名（`benchmark/cases/` 下的文件名，不含 .json） |
| `--hca` | 启用 locate 技能（最终配置） |
| `--variant json` | 云端只收结构化状态（最终配置；`json+map` 会额外附带卫星图，未采用） |
| `--cloud-url / --cloud-model` | vLLM 服务地址和模型名；不给 `--cloud-url` 时在本地加载 `--cloud-model` 路径下的模型 |
| `--edge-per-drone 0` | 4 架机共用 1 个 1B 实例 |
| `--rounds` | 轮数；仿真器启动失败或取到空画面时会自动重启，每轮最多重试 3 次 |
| `--cam-pitch-deg` | 用云台把相机改成指定俯仰角（试验项，见 §14） |

`--planner rule`、`--paraphrase`、`--memory`、`--edge-kind qwen8b` 等是早期对照实验的开关，最终配置不使用。

---

## 11. 输出与日志格式

### 11.1 结果目录 `/shared2/wrp_uav/results`

```
results/
├── drone/<方法>_<用例>/round_NN/    方法：agent（HCA 开）| agent-nohca | wuren3 | wuren3-alt18
├── drone/<方法>_<用例>.log          运行器标准输出（每轮一行结果 JSON）
├── car/<标签>_<用例>/round_NN/
└── reference/oracle_*               benchmark 官方参考解的运行结果
```

### 11.2 每轮目录（run5.py）

| 文件 | 内容 |
|---|---|
| `result.json` | 本轮汇总：`success`、`task_time_s`、`evaluator_report`（评估器完整报告：完成的任务、突发任务、故障与接替、返航、history）、最终位置、物体表 |
| `decisions.jsonl` | 每行一条记录：①云端规划（`trigger`、`attempts[]` 中含提示词原文、模型原始输出、延迟、错误）、`skills`、`applied_task_time_s`、`skills_after`；②复核（`type: review`）；③HCA 事件（`hca_start / hca_confirm / hca_move / hca_realloc`，含解读、簇、分配、后验）；④执行器事件（电量返航等） |
| `uplink.jsonl` | 每次上报给云端的状态 JSON 及其字节数 |
| `actions.jsonl` | 每拍下发给各机的动作 |
| `attitude.jsonl` | 每拍各机的位置、航向、是否碰撞 |
| `edge.jsonl` | 边缘感知每帧的结果 |
| `reviews/` | 送去云端复核的裁剪图 |
| `video/Drone_N.mp4` | 各机相机视频（带状态叠字） |
| `satellite.png` | 任务卫星图 |

### 11.3 车辆任务的每轮目录（run_car.py）

| 文件 | 内容 |
|---|---|
| `result.json` | 评估器报告，加上 `facts`（侦察和驾驶结论）、最终位置 |
| `decisions.jsonl` | 云端原始输出、解析结果、错误、延迟 |
| `actions.jsonl` | 车/机动作；过桥任务还包括每秒的位姿、`reverse` 脱困事件和每次规划出的 `path` 与 `avoid` |
| `scan.jsonl` | 道路配送中每帧侦察图的模型回答 |

---

## 12. 结果

云端模型统一用 Qwen3.8-27B。每个任务跑 3 轮，两个歧义用例各跑 6 轮。所有数字来自 `/shared2/wrp_uav/results`，可以用 `analysis/` 下的脚本重新统计。

### 12.1 四机任务：本 agent 与对照组（9 个用例，33 轮）

任务都在 Town01：4 架机自主分配 A–D 四个巡检点；C 点的执行机观察 5 s 后故障，需要由已完成其他任务的机接替观察 10 s；中途可能发布突发任务 E，要求 45 s 内取证；最后返航。

| 用例组 | 说明 | **agent（HCA 开）** | agent-nohca | wuren3 | wuren3-alt18 |
|---|---|---|---|---|---|
| 有歧义的相对描述（ambig_a/d，各 6 轮） | E 的锚点不确定、距离是范围 | 整轮 **7/12**，E **11/12** | 4/12，E 4/12 | 0/12，E 0/12 | 0/6，E 0/6 |
| 无歧义的相对描述（semantic ×5，各 3 轮） | 如"A 车取景点沿道路向南走 20 米" | 整轮 **13/15**，E **15/15** | 13/15，E 14/15 | 0/15，E 4/15 | 5/15，E 12/15 |
| 无相对描述（failure、landslide） | 坐标明确 | 整轮 **6/6** | 4/6 | 0/6 | 4/6 |
| **合计** | | **整轮 26/33，E 29/30** | 21/33，E 21/30 | 0/33，E 7/30 | 9/27，E 15/24 |

单侧 Fisher 检验：
- agent 对 agent-nohca：有歧义时 E 取证 p = 0.0047；全部用例 E 取证 p = 0.0061；整轮合计 p = 0.14（不显著）。
- agent 对 wuren3：整轮合计 p = 2.6e-12。

**各用例明细**（整轮成功 / E 按时取证；E 时延 = 从发布到完成取证的中位秒数）：

| 用例 | agent | agent-nohca | wuren3 | 官方参考解（1 轮） |
|---|---|---|---|---|
| ambig_a | 5/6，6/6，30.7 s | 2/6，2/6，38.0 s | 0/6，0/6 | — |
| ambig_d | 2/6，5/6，22.6 s | 2/6，2/6，17.1 s | 0/6，0/6 | — |
| semantic_anchor_a | 3/3，3/3，24.6 s | 3/3，3/3，34.1 s | 0/3，0/3 | 失败（E 超时） |
| semantic_fault_overlap | 2/3，3/3，34.1 s | 2/3，3/3，20.8 s | 0/3，0/3 | 失败（E 超时） |
| semantic_near_d | 3/3，3/3，29.1 s | 3/3，3/3，18.5 s | 0/3，1/3 | 失败（E 超时） |
| semantic_relaxed | 2/3，3/3，24.8 s | 3/3，3/3，24.7 s | 0/3，2/3 | 失败（E 超时） |
| semantic_return | 3/3，3/3，32.5 s | 2/3，2/3，43.6 s | 0/3，1/3 | 失败（E 超时） |
| failure_landslide | 3/3，3/3，25.5 s | 2/3，3/3，25.7 s | 0/3，3/3 | 成功 128.7 s |
| failure（无 E） | 3/3 | 2/3 | 0/3 | 成功 125.4 s |

官方参考解是 benchmark 自带的规则程序，用正则提取坐标，所以相对描述的 E 全部超时。

**HCA 的视觉确认**（最终版，30 轮含相对描述的任务）：
- 在真实位置上空，检出率为 4/9 = 0.44；在其他位置上空，误报为 0/6；
- 7 次确认，0 次误判后转场；
- 分配时使用的 TPR = 0.48、FPR = 0.03，是开发阶段用 61 次检查标定的。

**agent 剩余的失败**（7 轮）：
- 5 轮是总时限内 C 点的接替没有完成（其中 1 轮 D 也没完成）：多占用的观测机与 C 点的接替争用同一批"已完成其他任务"的机；
- 1 轮任务都完成了，但有一架健康机没按时返航；
- 1 轮是 ambig_d 的 E 超时。

### 12.2 其他无人机任务（agent，最终版，各 3 轮）

| 任务 | 要求 | agent | 官方参考解 |
|---|---|---|---|
| 地面覆盖（ground_coverage） | 75×75 m 覆盖 95%，有距离、斜视角、GSD 约束，240 s 内完成并返航 | **3/3**（114.9–119.5 s） | 成功 94.1 s |
| 海岛拍虎（island_tiger_inspection） | 280 s 内拍到 7 只中的 4 只 | 0/3（拍到 3、2、3 只） | 成功 94.6 s |
| 侦察 + 运输（scout_supply） | 侦察机找目标，运输机（续航 180 s）投送 | 0/3（运输机电量耗尽） | 成功 130.1 s（使用了非公开坐标） |

### 12.3 车辆任务（agent，最终版）

| 任务 | agent | 官方参考解 |
|---|---|---|
| 道路配送（无人机侦察 + 开车） | **3/3**（169.4 s、170.4 s、186.9 s） | 成功 204.8 s（先拍完三处封路才出发） |
| 车过桥，随机起终点 | **3/3**（149.1 s、175.4 s、216.5 s） | 成功 145.8 s |
| 车过桥，路网缺陷种子 3543612527 | **1/1**（476.7 s，两次受阻后改道） | 卡死，600 s 超时 |

道路配送里，agent 扫完 A 线独有的路段、没发现施工栏后，就推断"三处封路、只剩一条"，让车提前出发，边走边继续侦察。

### 12.4 复现统计

```bash
cd /shared2/wrp_uav/results/drone
P=/data/wrp/vlm/.venv/bin/python; A=/shared2/wrp_uav/uav_agent/analysis
$P $A/compare.py agent agent-nohca wuren3 wuren3-alt18     # 12.1
$P $A/hca_checks.py                                         # HCA 确认统计
$P $A/summarize_car.py ../car                               # 12.3
```

---

## 13. 对比基线：wuren3 LLM 规划流水线

wuren3 是别人做的一版 LLM 规划流程（`wuren3-livemap-sim-livemap-db-interface.zip`），代码在 `/shared2/wrp_uav/wuren3_ref`，复现和适配代码是 `agent/run_wuren3.py`。

**他们的流程**：
1. 上游语义模型输出标准指令 `{DEPART/MOVE/INSPECT/SEARCH/RETURN, agent[], target[]/area[]}`；
2. 用 C++ A* 在占据栅格上计算"机 × 目标"的路径长度矩阵；
3. 单目标时所有机共享这个目标；机数等于目标数时，枚举全排列取总路程最短的分配；
4. Qwen2.5-3B "审阅"，只允许微调 agent→target 的映射；
5. 航点沿用当前高度和当前地速，经 TCP/UDP 协议下发。

**复现方式**：
- A* 库、分配逻辑、审阅提示词、他们的 3B 服务和航点规则，全部用原始代码；
- 他们的仓库里没有"自然语言 → 指令"这一步，按他们的指令格式补上，模型用与我们相同的 Qwen3.8-27B，每收到一条通知就调用一次；
- 为适配仿真做的调整：
  - DSM 转换为他们的 npz 地图格式；
  - 关闭飞往地图角点的现场专用逻辑；
  - 返航改为回到空中的出发点；
  - 航点速度至少 5 m/s，因为照搬"当前地速"时，悬停的机只有 0–2 m/s；
  - 替身飞控在航点前减速并保持位置。
- `wuren3-alt18` 只把 INSPECT 的最后一个航点放到离地 18 m，其余不变，用来区分"高度参数问题"和"架构问题"。

**结果**：见 §12.1。wuren3 整轮 0/33；改成 18 m 观测高度后为 9/27。

**失败归因**（`analysis/w3_attribution.py`，wuren3 的 33 轮）：

| 原因 | 轮数 |
|---|---|
| E 坐标算错（偏差 > 4 m）：指令只能引用数据库里的目标，新地点只能让大模型自己算坐标 | 13 |
| E 坐标正确，但没能按时拍到：机号由上游模型指定，常派离得远的机；飞行高度约 25 m，正好在成像距离上限的边缘 | 8 |
| C 点接替没完成（其中 1 轮 C、D 都没完成）：没有执行层反馈，接替资格只能靠模型从通知里推断 | 7 |
| D 点没完成 | 2 |
| E 定位了，但没有派机（同一批指令重复引用 E，触发他们的"终点 ID 重复"报错） | 2 |
| 任务都完成了，但没按时返航 | 1 |

**内部数据**（`analysis/w3_internals.py`，270 条指令）：
- 解析中位 1.7 s，A* 中位 0.05 s，3B 审阅中位 3.6 s；
- **审阅 211 次，全部被采纳，但没有一次改动 A* 给出的分配。**

**可以借鉴的地方**：
- 地面车辆用"占据栅格 + A* + 障碍膨胀"做路径规划，比路网图更通用；
- 用路程代价矩阵求精确分配，可以作为 HCA 的距离来源；
- 他们的指控协议和实时地图接口，正是真机实验需要接入的部分。

---

## 14. 已知问题与限制

1. **侦察 + 运输（0/3）**：运输机续航只有 180 s，侦察机在大范围内找不到能确认的目标，运输机先耗尽电量。需要缩小搜索范围，或让运输机先到中间位置待命。
2. **海岛拍虎**（每轮拍到 2–3 只，要求 4 只）：瓶颈在识别。用云台把相机前倾 −45° 或 −60° 的试验是负面结果（0/3，每轮 0 只）：候选多了 4–5 倍，但大多是误检，而抵近拍照的流程按下视设计。要用前倾视角，需按阶段切换云台：搜索时前倾，拍照时转回下视。
3. **HCA 的资源争用**：为了覆盖多个候选位置，要多占用一架机。故障点 C 只能由"已完成其他任务"的机接替，两者可能争抢同一批机，所以 ambig_d 的整轮成功率只有 2/6；整轮成功率相对不开 HCA 的提升（26/33 对 21/33）在统计上不显著（p = 0.14）。
4. **视觉确认的检出率偏低**（约 0.45）：贝叶斯规则已经能容忍这么高的漏检，但确认会变慢。
5. **仿真器偶发启动超时**（AirSim RPC 120 s 内未就绪）：运行器会自动重启重试。车辆任务中极少数轮次重试后仍失败，在 `result.json` 的 `error` 字段里标为 `Continuous environment worker failed`，统计时不计入。
6. **两个歧义用例**（`cases/`）是按 benchmark 的格式新建的，不是官方任务。

---

## 15. 迁移到真机

本 agent 只依赖 GPS 航点、悬停、下视拍照这类商用无人机的标准能力，执行器的接口很容易替换：

| 仿真接口 | 真机对应 |
|---|---|
| `MoveByVelocity / Hover`（world NED） | PX4 Offboard 速度设定点，或 DJI MSDK 虚拟摇杆 |
| 状态：位置、速度、续航、健康 | 飞控遥测（MAVLink / MSDK） |
| 下视相机图像 | 机载相机流，每 2 s 抽一帧 |
| `Drive(speed, steering, duration)` | 无人车底盘的速度和转向接口 |
| DSM、路网 | 测绘 DSM、OpenStreetMap 道路中心线 |
| 任务通知 | 指控端消息（可参考 wuren3 的 TCP/UDP 协议和实时地图接口） |

参数余量：HCA 的覆盖半径为 4.5–7 m，远大于 RTK/GPS 的悬停误差（米级）；云端决策 3–9 s，在 45 s 的突发任务窗口里有余量。真机上建议给视觉确认加一道边缘检测器做双确认，并用实测数据重新标定 TPR 和 FPR。
