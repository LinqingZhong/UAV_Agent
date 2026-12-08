# UAV Agent 项目交接

梳理日期 2026-12-07。依据当时的本地 `main` 工作树，基线提交为 `dc7a9ac`（`Support target approach missions and configurable takeoff clearance`）。其中包含与基线不同的未提交代码，接手时先用 `git status --short --branch` 和 `git diff --stat` 刷新状态。

## 两条运行链路

| 任务 | 入口 | 主要依赖 |
| --- | --- | --- |
| 室内探索、自然语言单机任务、真机搜索与拍照 | `python -m uav_agent`，源码在 [`src/uav_agent/`](src/uav_agent/) | 本地 InternVL3.5-1B 解释任务、选视点和判断图像。真机通过 Robot SDK 执行，室内仿真提供同样的 `RobotPort` 接口。 |
| AirSim/UE4 集群与空地协同实验 | [`agent/run5.py`](agent/run5.py)（无人机）、[`agent/run_car.py`](agent/run_car.py)（车辆）、[`agent/run_wuren3.py`](agent/run_wuren3.py)（对照基线） | 外部 benchmark、AirSim/UE4、模型服务和实验环境。批跑脚本与路径变量在 [`scripts/`](scripts/) 和 [`scripts/env.sh`](scripts/env.sh)。 |

两条链路都让模型理解文字和图像，把坐标变换、候选生成和动作执行交给程序。它们各自维护执行器、模型封装和日志。根 [README](README.md) 的主体对应 AirSim 实验，里面的 `agent/edge.py` 与 Harness 的 `src/uav_agent/edge.py` 用途不同。`pyproject.toml` 打包 `src/uav_agent`，需要同时导入本地 Robot SDK 时，在 Windows 仓库根目录设置 `$env:PYTHONPATH = 'src;robot'`。

## Harness 如何跑完一条指令

1. [`cli.py`](src/uav_agent/cli.py) 读取 `mission`、`robots` 和 `edge` 配置，通过 `.mission` 模块校验。含 `mission.instruction` 时创建一个 `InstructionAgent`。含 `target` 和命名 `waypoints` 的搜索使用 `EdgeAgent`，可用 `--coordinated` 接入云端 `FleetCoordinator`。`run` 默认做预检，读取 SDK 状态和相机并输出解释后的步骤。`--execute` 启用动作。
2. [`models.py`](src/uav_agent/models.py) 的 `InternVL` 结合 [`instructions.py`](src/uav_agent/instructions.py) 中的子句解析和参数校验，把语言编译为 `Step`。步骤包括起降、相对移动和转向、等待、巡查、找物、拍照与返航。显式起飞高度优先于配置，实际动作仍受能力、任务边界、时间和电量约束。
3. [`instruction_agent.py`](src/uav_agent/instruction_agent.py) 按顺序运行步骤。探索时由 [`exploration.py`](src/uav_agent/exploration.py) 基于地图、已访问位置和朝向生成候选。`frontier` 模式用 [`frontier.py`](src/uav_agent/frontier.py) 优先考虑可观察空闲与未知交界的视点。模型从筛过的候选中选择，`RobotSkills` 根据当前位姿和地图检查该航点，再由 SDK 规划和执行。动作预算跨所有探索步骤共享。
4. 找物需要两张不同的当前帧确认。可选的 [`open_vocabulary.py`](src/uav_agent/open_vocabulary.py) 用 OWLv2 提议候选框，再由本地模型核验。拍照要用当前合格的图像，抵近可用视觉估距或时间配对的深度。必需的拍照或抵近失败时，后续任务步骤会跳过，清理仍可执行返航和降落。量程计算见 [`photo_range.py`](src/uav_agent/photo_range.py)。
5. [`mission.py`](src/uav_agent/mission.py) 的 `PlanInbox` 只接受递增的分配修订号，`--assignments` 可轮询本地分配文件。带命名视点的多机搜索由 [`cloud.py`](src/uav_agent/cloud.py) 异步协调，云端收紧凑报告并分配视点 ID，回复会按当前修订及进度校验。一机确认目标后，协调器取消其余搜索。
6. [`memory.py`](src/uav_agent/memory.py) 每次运行创建一个输出目录，默认在 `outputs/harness/` 下。`events.sqlite3` 记录计划修订、航点状态、观测和清理结果，语义线索按设备、里程计 epoch 和目标查询。`observations/` 存留证 JPEG，`photos/` 存任务照片。证据的 `observer_pose_m` 是拍摄时的机器人位置。

## Robot SDK 和集群控制台

- [`robot.py`](src/uav_agent/robot.py) 里的 `RobotSkills` 负责能力、定位、电量、地图、目标预检与到达状态。真机由 `SdkRobot` 包装 [`RobotClient`](robot/robot_sdk/client.py)，室内模拟由 `RoomRobot` 实现同一接口。任务坐标以实测起点和起始航向为参考，转换后再交给 SDK；观测相关航点还用采集时间和里程计 epoch 绑定当时的位姿。
- [`server.py`](robot/robot_sdk/server.py) 提供单机 HTTP 契约。`/state` 看遥测和 `navigation`，`/camera` 取观测，`/map3d` 取局部地图，`POST /goal` 下发异步航点，起降等动作走 `POST /command` 和 `/jobs/<id>`。OWL 默认部署 JSON 配置为 `native`，仓库内的真机 Harness 示例要求 `ego_planner`。三种后端由 [`OwlRobot`](robot/robot_sdk/owl/robot.py) 选择，分别对应 [`native.py`](robot/robot_sdk/owl/native.py)、[`ego.py`](robot/robot_sdk/owl/ego.py) 和 [`control.py`](robot/robot_sdk/owl/control.py)。EGO 后端负责避障航点和轨迹，PX4 负责飞行闭环。
- 本机的 [`fleet.py`](robot/robot_sdk/fleet.py) 服务 `multi.html` 和 `/api/fleet`、`/api/action`、`/api/maps`，按 [`robot/fleet.json`](robot/fleet.json) 管设备。OWL 通过绑定网卡的 SSH 隧道接入，其他设备可用兼容的 HTTP SDK。Harness 配置写明 `host` 时直连 SDK，省略时按设备 ID 查同一清单，也可以用 `--fleet-config` 指定清单。按清单接入 OWL 时，设备需要已连对应热点且已启动 SDK。
- 集群显示使用 [`mapping.py`](robot/robot_sdk/mapping.py) 融合各机局部占据图。要把多台设备放进同一坐标系，使用清单中的 `map_pose` 外参，并关注设备定位重置后的 epoch。自主探索直接看设备局部图。需要已观测空闲空间时请求 `/map3d?free=1`，[`map_feed.py`](robot/robot_sdk/owl/map_feed.py) 使用配准雷达扫描和里程计生成空闲体素。只有占据点的地图无法提供空闲走廊证据。航点直线预检和 EGO 实际轨迹是两项不同的检查，直线受阻时 EGO 仍可能规划出绕行路径。

## AirSim 实验主循环

`run5.py` 每轮读取状态、相机和环境通知。云端异步返回结构化技能调用，经校验后由 `Executor5 → Executor4 → Executor3` 处理技能、地形、覆盖和运动。`agent/edge.py` 的边缘模型找候选并提供裁剪图给云端复核。开启 `--hca` 后，[`agent/hca.py`](agent/hca.py) 针对位置描述有歧义的限时事件管理候选位置、取证覆盖、任务抢占与恢复。车队实验由 `run_car.py` 调用 [`car_skills.py`](agent/car_skills.py) 的路网与纯追踪控制。实验输入、对照和复现细节见根 [README](README.md)，按轮输出的 `result.json` 与 `decisions.jsonl`、`actions.jsonl` 等日志由 `analysis/` 下的脚本读取。benchmark、权重和历史实验结果依赖另行准备的环境。

## 接手时从哪里读起

| 要做的事 | 文件入口 |
| --- | --- |
| 改指令表达或任务配置 | [`instructions.py`](src/uav_agent/instructions.py)、[`models.py`](src/uav_agent/models.py)、[`mission.py`](src/uav_agent/mission.py)、[`test_instruction_harness.py`](tests/test_instruction_harness.py) |
| 查搜索、拍照或返航没有按预期执行 | 先看该次运行的 `events.sqlite3` 和原始图，再定位 [`instruction_agent.py`](src/uav_agent/instruction_agent.py)、[`exploration.py`](src/uav_agent/exploration.py)、[`robot.py`](src/uav_agent/robot.py)。室内 viewer 可导出 `waypoint_traces.json`。 |
| 查设备接入、Web 状态、SDK 启停或后端切换 | [`fleet.py`](robot/robot_sdk/fleet.py)、[`fleet_transport.py`](robot/robot_sdk/fleet_transport.py)、[`multi.js`](robot/robot_sdk/web/multi.js)、[`test_fleet.py`](robot/tests/test_fleet.py)、[`test_fleet_backend.py`](robot/tests/test_fleet_backend.py) |
| 查 EGO 到点、地图来源或定位重置 | [`owl/ego.py`](robot/robot_sdk/owl/ego.py)、[`owl/telemetry.py`](robot/robot_sdk/owl/telemetry.py)、[`owl/map_feed.py`](robot/robot_sdk/owl/map_feed.py)、[`test_ego.py`](robot/tests/test_ego.py)、[`test_mapping.py`](robot/tests/test_mapping.py) |

配置和运行细节分别见 [Harness README](src/uav_agent/README.md)、[Robot SDK README](robot/README.md) 和 [OWL 部署说明](robot/deploy/owl/README.md)。配置示例在 [`examples/`](examples/) 下，`harness_search.json` 是单机搜索，`harness_photo_mission.json` 是多目标摄影，工作树新增的 `harness_owl01.json` 对应另一台 OWL。模型路径、设备 ID 和部署状态根据实际环境确认。

## 本地复现与测试

从仓库根目录运行以下 PowerShell 命令。默认室内模拟用确定性的 `FixtureModel` 找蓝色水瓶。模型驱动的自然语言仿真需另传 `--edge-model` 和 `--instruction`。SDK 仿真假造 ROS 和无人机，集群 `--demo` 使用两个本机模拟设备。

```powershell
$env:PYTHONPATH = 'src;robot'
python -m uav_agent simulate
python -m unittest discover -s tests
python -m unittest discover -s robot/tests
node --test robot/tests/test_web_startup.cjs

# 按需在独立终端启动本地服务
python -m robot_sdk.sim.run_sim --port 8801 --token sim
python -m robot_sdk.fleet --demo --port 8771
```

## 交接快照

- 梳理前已有 13 个已跟踪文件修改、3 个未跟踪文件。改动集中在控制台后端切换及回读、机上 SDK 启停和任务期间的生命周期锁、Harness 复用设备清单、地图组件异常时保留设备发现与重连，以及对应示例与测试。后端切换有地面和锁桨检查、保存配置、运行中重启并校验及失败回退逻辑。相关细节以当前工作树为准。
- 本次默认室内仿真成功找到目标，结果为 `found`、`cleanup=grounded`，3 条航段完成，出现 1 次绕行，净空违规为 0。已确认 SQLite 包含 `target_found`、`mission_finished` 和 `sim_path`，并生成了观测 JPEG。集群 demo 的网页、设备清单与地图接口在本机响应正常，识别到 2 台模拟设备。
- Harness 测试通过 70 项，前端启动测试通过 5 项。Robot SDK 的 97 项测试中有 1 项失败，为 [`test_keyboard_up_and_down_and_yaw`](robot/tests/test_sdk.py) 的模拟键盘转向断言。全量运行测得偏航变化约 `-0.1775 rad`，阈值要求小于 `-0.2 rad`。单独重跑 3 次，1 次通过、2 次在同一断言失败。结果存在波动，具体原因尚未定位。
- 本次验证覆盖本机模拟和测试替身。实机飞行、远端 AirSim benchmark 与真实模型推理尚待在对应环境验证。
