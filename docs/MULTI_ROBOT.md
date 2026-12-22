# 多机 Harness 与验证入口

本轮保留了单机 Agent、技能和 SDK 的调用链，将调度、共享坐标和设备生命周期放到上层。开发与验证期间没有连接、更新或操控真机。先前单机工作区的检查点是 `262c5e8`。

## 目录和职责

| 位置 | 职责 |
| --- | --- |
| `agent/` | 原有 AirSim 多机研究代码；不直接承担 OWL SDK 控制 |
| `src/uav_agent/instruction_agent.py`、`robot.py` | 单机指令执行、前沿选择、通道检查、返航与技能；多机继续复用 |
| `src/uav_agent/cloud.py` | 原有命名视点搜索协调器，兼容保留 |
| `src/uav_agent/cooperative.py` | 新的区域/技能调度器、版本校验、全员预检、故障联动与发现事件 |
| `src/uav_agent/fleet_worker.py` | 每机独立 Agent、记忆、地图和模型接口；SDK 控制权适配 |
| `src/uav_agent/fleet_frames.py` | 显式坐标配准、相对位姿、定位重置和时效检查 |
| `src/uav_agent/fleet_mapping.py` | 有配准来源的 `.uavmap` 合并，占据优先，保留未知区域 |
| `src/uav_agent/fleet_simulation.py` | 同一个物理房间内的多机仿真，包含运动线段的机间距离检查 |
| `src/uav_agent/fleet_run.py` | 分区 SDK 任务的配置检查、只读预检和显式执行入口 |
| `robot/robot_sdk/agent_console.py`、`agent_history.py` | 每设备并行任务、独立人工中止、控制权恢复和持久化会话 |
| `robot/robot_sdk/fleet.py`、`web/` | 原有广播控制，以及各机不同指令的批量下发和界面 |

```mermaid
flowchart TD
    User[任务与区域配置] --> S2[云端 27B / 确定性调度]
    Frames[共享坐标与定位上下文] --> S2
    S2 --> Validate[候选 ID / 版本 / 区域间距校验]
    Validate --> A[设备 A 的 InstructionAgent]
    Validate --> B[设备 B 的 InstructionAgent]
    A --> SA[设备 A SDK / 仿真端口]
    B --> SB[设备 B SDK / 仿真端口]
    A --> Reports[状态、覆盖结果和确认取证]
    B --> Reports
    Reports --> S2
```

云端调度器只从程序给出的候选技能 ID 中选择，不生成飞行坐标、覆盖结论或目标确认。回复必须包含当前 revision；设备 ID、候选 ID、定位上下文或版本不匹配时拒绝下发。云端超时不会产生新的飞行动作。原有 `CloudChat` 提供 OpenAI 兼容模型接口。

SDK 任务使用 OWLv2 检测目标，由云端 Qwen3.8-27B 复核候选裁图。`AssignedModel` 只接收已校验的结构化技能，单机模型仍负责观察与视点选择。模型权重可以共享，但 Agent 状态、任务取消、地图采集、历史目标和取证记录按设备隔离。

## 单机兼容和控制台多任务

原来的 `POST /api/action` 广播格式不变。新增 `commands` 列表可在一次请求内给每机不同的速度或航点：

```json
{
  "commands": [
    {"action": "jog", "ids": ["OWL-01"], "axes": [0.5, 0, 0, 0], "seq": 1001},
    {"action": "jog", "ids": ["OWL-02"], "axes": [-0.5, 0, 0, 0], "seq": 1001}
  ]
}
```

`axes` 沿用现有归一化机体系输入，顺序为前进、左移、上升、左转；SDK 速度租约为 0.6 秒，持续运动需要续发递增序号，停止用 `release` 或 `hover`。航点示例：

```json
{
  "commands": [
    {"action": "waypoint", "ids": ["OWL-01"], "offset": [0.3, 0, 0]},
    {"action": "waypoint", "ids": ["OWL-02"], "offset": [0, -0.2, 0]}
  ]
}
```

整个列表先做输入和设备状态检查，再并发下发。网络下发不是原子事务：某机断连时返回逐机结果，不自动重发已接受的位移动作。批量手动控制不提供机间轨迹避让。网页的“批量执行各机面板航点”使用各单机面板当前设置的位移。

Agent 页允许不同设备并行执行不同指令，也可以选择“全部关联设备（同指令）”。人工控制下拉框明确选择要中止或降落的任务设备。一台处于 `holding` 或 `unverified` 状态不会释放自己的控制权，也不会占住另一台的恢复线程。

批量会话接口是 `POST /api/agent/sessions/{session}/batch`：

```json
{
  "request_id": "0123456789abcdef0123456789abcdef",
  "instructions": {
    "OWL-01": "起飞到 0.75 米，悬停 3 秒，然后降落。",
    "OWL-02": "查看当前无人机状态"
  }
}
```

这是多条独立任务的提交接口，每机各自预检；并不自动给建图划区。协同任务使用下述调度入口，由调度器确保所有预检和控制权获取完成后才允许任一设备起飞。`GET /api/agent` 新增 `active_runs`，旧 `active` 字段仍保留。重启时恢复所有未释放设备，不只恢复一个任务。

## 共享定位的约定

每台机保留自己的局部定位。`map_pose: [x, y, z, yaw_deg]` 表示局部坐标到共享坐标的平移与绕竖轴旋转。定位上下文为 `[localization_session, odom_frame, odom_epoch]`。同名 `world` 不代表同一坐标系。

配准绑定上下文；重启或 epoch 改变后必须重新配准。时效使用本机接收时间，不比较两台机的系统时钟；重复时间戳不能给冻结位姿续期。启用导航高度基准时使用该基准的高度，不把 PX4 的原始高度偏差当成机间高度差。

- `GET /api/agent/frames`：查看协调层配准状态。没有可信变换时明确显示不可用。
- `POST /api/agent/frames/register`：空闲、落地锁桨后提交 `device`、`map_pose`、当前 `context` 和 `uncertainty_m`。
- `GET /api/agent/frames/relative?observer=OWL-01&target=OWL-02`：返回目标在观察机机体系中的相对位置、距离和配准误差上界。
- `FleetFrames.register_relative`：接入已标定传感器给出的米制相对位置和相对航向，校验两机上下文、观测同步性和误差后更新配准。

目前没有接入 UWB、视觉标记或跨机点云自动配准。由已标定坐标计算相对位置，不等于已实现无外参的互相定位。原有控制台可视化融合和保存地图重定位流程继续保留；协调层的临时注册接口不会悄悄修改 `fleet.json` 或旧融合地图。

矩形区域要求与任务轴对齐，允许 90 度整数倍旋转；拒绝把斜矩形扩大成包围盒。注册误差计入区域间距。地图合并只融合同一定位上下文的输入，并记录每机采集时的配准；障碍占据优先于空闲证据。不能整格对齐的旋转地图不传播空闲格，避免扩大已确认空闲范围。

## 无需无人机的完整仿真

```powershell
$env:PYTHONPATH = 'src;robot'
python -m uav_agent.fleet_simulation --scenario all
```

`mapping`、`search`、`all` 可分别验证建图、搜索会合、完整链路。这里是同一房间的两个独立局部坐标系，不是两间互不相关的房间。地图、事件数据库及 `fleet-result.json` 保存在输出目录。

程序先给两台机分配有间距的区域，各自运行现有 frontier `map_area`，保存、返航并降落，再合并 `.uavmap`。搜索发现事件必须来自本地确认取证；确认后取消同伴搜索并等待落地清理。会合候选点位于发现机观察位置附近，先检查可达性和间距，缺少候选时报告未分配，绝不把所有飞机送到同一个坐标。会合定位是观察位置，不冒充目标的精确三维位置。

占据和净空检查仍由单机技能执行；共享仿真额外检查每个运动线段与其他飞机的距离。区域间安全缓冲带没有自动飞遍，因此不会报告整个房间覆盖完成；每机保留自己的 `frontiers_exhausted` / `frontiers_blocked` 和剩余未知格结果。

连接已有云端服务时，先保持 SSH 隧道：

```powershell
ssh -N -o ExitOnForwardFailure=yes -p 5110 -L 127.0.0.1:18180:127.0.0.1:18000 wrp@10.212.253.23
python -m uav_agent.fleet_simulation --scenario all --cloud-url http://127.0.0.1:18180/v1
```

同时使用本地 1B：

```powershell
& C:/Users/colab999/anaconda3/envs/uav_agent/python.exe -m uav_agent.fleet_simulation --scenario all --cloud-url http://127.0.0.1:18180/v1 --edge-model D:/models/InternVL3_5-1B-HF
```

云端服务通过 `/v1/models` 确认为 `qwen3.8-27b`。没有修改服务器文件或重启模型服务，凭据不进入代码或配置。

## 分区真机接口与次日验证顺序

`examples/fleet_cooperative.json` 复用两个现有设备档案。示例坐标只是说明区域结构，两个 `map_pose` 和定位上下文故意留空，必须按实测场地填写。无需设备的配置检查：

```powershell
python -m uav_agent.fleet_run --config examples/fleet_cooperative.json --validate-config
```

现场启动后依次进行：

1. 单机状态/起落回归，再验证两机各自的急停、降落和网络隔离。
2. 保持两机有间距，验证同/不同速度短脉冲、同/不同短航点。观察每台设备结果和控制权冲突提示。
3. 实测共享坐标和场地范围，调用 `--snapshot` 读取当前定位上下文，填写配置；通过相对位姿检查平移、方向和高度。
4. 不加 `--execute` 运行 `fleet_run`，检查两机预检、区域归属、硬轨迹边界与电量。这个默认入口不会获取飞行控制权或发送运动。
5. 先小区域分区建图，再使用 `phase: "search"` 和明确目标验证协同搜索；只有显式加 `--execute` 才执行。

分区真机适配要求 EGO、SDK `trajectory_bounds_api` 和 `operator_api`。先完成所有预检，再获取所有设备控制权；失败会释放已取得的控制权。飞行过程监测定位和距离，任一工作线程失败会停止同伴任务并执行各自清理。每机 `ownership.json` 记录控制权 ID，异常退出后可沿用原有 CLI `--recover-ownership` 恢复该设备。

**跨区会合、自由编队和多机无边界探索仍只在仿真开放。** 真机适配明确拒绝 `navigate` 会合任务；静态区域隔离不能替代 SDK 的动态机间轨迹避让。此次也没有真机验收。只运行一台飞机时可以验证接口、坐标失效和单机执行链，不能据此宣布双机防碰撞已经通过。

## 本轮验证结果

- Harness 全套 144 项通过；SDK 全套 148 项完成，其中 1 项跳过。新增协调测试另行复验 17 项通过，集群 SDK 回归 33 项通过。
- 网页 Node 测试 10 项通过，包含“只阻塞忙碌设备”和“降落按钮发给所选任务”的检查；Ruff 和 `git diff --check` 通过。
- 真实云端 `qwen3.8-27b` 与两份本地 `InternVL3_5-1B-HF` 完成三阶段共享房间仿真。该轮合并地图有 3,326 个点、1,945 个空闲格；仿真记录的最小机间距离约 1.53 米，最终两机均落地。
- 取证文件位于 `outputs/fleet-simulation/20261210-033844-f585d563/`。这是仿真结果，覆盖范围和识别画面仍受仿真场景限制。
- 目标确认时，同伴取消搜索后会优先就地降落；下一阶段的“返回起点”指该阶段实际起飞位置，不会把取消前的落点误称为最初起点。
