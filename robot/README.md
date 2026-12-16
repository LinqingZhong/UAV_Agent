# robot/ — 机器人 SDK（基于厂商接口，部署在机器人上）

本目录支持猫头鹰 OWL mini3L 无人机和宇树 Unitree Go2 机器狗。每台设备运行自己的 SDK 网关，由工作站上的集群控制台连接。OWL 提供 `native`、`ego_planner` 和 `captain` 三种控制后端。Go2 通过机载 ROS 2 规划器执行平面航点，通过持有 Sport 租约的速度桥驱动底盘。

```
robot_sdk/
├── owl/            无人机：topics（厂商话题唯一事实源）/ telemetry / camera / control / robot
├── unitree/        Go2 机载包，包含网关、遥测、航点执行器和底盘速度桥
├── teleop.py       键盘控制：按键 → 漂移目标点 → goal；松键/断心跳即悬停
├── server.py       机上 HTTP 服务 + 网页控制台（GET /）
├── client.py       任意机器可用的 Python 客户端
├── fleet.py        工作站集群服务，连接设备并向网页提供状态与控制接口
├── web/multi.html  OWL 和 Go2 共用的集群控制台
├── web/teleop.html 网页：相机画面、状态/电量、键盘、航点、起飞/悬停/降落、俯视图
└── sim/            本机假无人机（fake_ros + fake_drone），无 ROS 也能跑全链路
deploy/owl/         robot.json、uav.sh（机上一键启停）、systemd service、机上/本机部署脚本、详细 README
deploy/unitree/      Go2 环境安装、远端部署脚本和用户级 systemd 服务
tests/              SDK 单元测试和集群控制台端到端测试
tests/unitree_tests/ Go2 机载 SDK 测试、工作站 Agent 仿真及离线回放
flight_tests/       真机测试脚本（机上 ~/uav_agent/tests/）：read_only_check.sh 只读检查、flight_test.sh 分步试飞
```

OWL 机上项目目录 `~/uav_agent/`：`sdk/` = 本目录整体，`tests/` = `flight_tests/`，`logs/` = 服务日志；以后要传的文件都放这里
（`bash deploy/owl/deploy.sh mty` 一键推送，无需手动 scp）。

本机体验（无需无人机）：

```powershell
cd D:\UAV_agent\robot
$env:PYTHONPATH='D:\UAV_agent\robot'
python -m robot_sdk.sim.run_sim --port 8801 --token sim
# 浏览器打开 http://127.0.0.1:8801/#token=sim
```

## OWL 航点规划后端

在单机 `deploy/owl/robot.json` 选择 `"backend": "ego_planner"` 来使用 EGO 航点规划；默认配置使用 `native`。`ego_planner` 订阅厂商的 `PolyTraj`、FAST-LIO 点云和心跳，复用 SDK 的 MAVROS 发布器。它需要独占 EGO 的目标入口和 MAVROS 的设定点输出，保留原厂 EGO、MAVROS 和 FAST-LIO。`ego.topics` 可覆盖 `goal`、`command`、`trajectory`、`heartbeat`、`cloud` 和 `occupancy`。键盘和 `/velocity` 沿用直接速度控制；避障规划覆盖航点模式。

EGO 航点执行每次发送设定点前都会检查未来 1.5 秒轨迹扫过的空间。障碍点来自最近 1 秒的世界坐标雷达点云和占据图。`ego.trajectory_clearance_m` 为水平半径，默认 0.40 米。`ego.trajectory_half_height_m` 为垂直半高，默认 0.22 米。原地转向额外留出 0.12 米水平余量；转向期间水平漂移超过 0.12 米或检测到净空不足时，航点执行会停止并保持当前位置。

[TJK 规划参数](deploy/owl/ego_planner_tjk.yaml) 可作为 EGO 节点的启动配置。在 `roslaunch` 的 EGO `<node>` 内，在原有设置后用 `<rosparam command="load" file="…/ego_planner_tjk.yaml"/>` 加载。EGO 初始化时读取这些 ROS 参数，配置在节点重启后生效。速度上限同时传给轨迹管理器和优化器。PX4 仍执行位置、速度和姿态闭环。

用 `POST /goal` 提交或替换航点。`frame: "world"` 使用绝对 XYZ；`observation_body` 使用观测时的机体相对 XYZ；`observation_world` 使用相对于观测位置的世界轴偏移。传给模型的观测需带上 `GET /state` 中 `state.odom_stamp_s` 和 `state.odom_epoch`。例如把模型的“在当时机头方向前方半米”发回 SDK：

```json
{
  "frame": "observation_body",
  "x": 0.5,
  "y": 0.0,
  "z": 0.0,
  "observation_stamp_s": 1796390952.239,
  "odom_epoch": 0
}
```

SDK 先用观测位姿恢复世界目标，再读取当前位姿计算剩余位移。示例里的时间戳和 epoch 换成同一帧的实际值。响应中的 `delta_from_current_world` 是接单时的实际剩余位移。`state.navigation` 显示执行状态，`state.planner` 显示点云和规划器心跳是否就绪。新轨迹通过衔接检查后，执行器按 ROS 时间切换；6 cm 的到达判定使用停稳后的实测位置。厂商 `PolyTraj` 没有任务 ID，换航点时还会重置 `traj_id`。SDK 用 ROS 开始时间排序，并结合终点和衔接检查过滤旧轨迹。

## Unitree Go2 机器狗

### 部署与连接

新设备使用 Ubuntu 20.04 和 ROS 2 Foxy。在工作站的 `robot/` 目录用 Bash 运行以下命令，将 `GO2_HOST` 换成机器狗的 SSH 主机名或 IP。

```bash
bash deploy/unitree/deploy.sh unitree@GO2_HOST --install
```

安装完成后，在 Go2 上启动规划器和网关即可预览。当需要实机运动时，再启动底盘桥。

```bash
systemctl --user start go2@planner go2@gateway
systemctl --user start go2@chassis
```

工作站将机载 `~/uav_agent/unitree.token` 复制到仓库根目录的 `.venv/unitree.token`，并通过 SSH 将本机 `127.0.0.1:8810` 转发到机载网关的同一地址。随后按下文启动集群控制台，在设备列表连接 `go2_01`。完整的转发命令、服务启停及多机配置见[部署指南](deploy/unitree/README.md)。已有厂家 ROS 环境和配套规划器的设备，也可以按[机载包说明](robot_sdk/unitree/README.md)单独部署 `unitree/`。

### 控制与监控

- **航点**　单机卡片的 X、Y 滑条设置相对位移，X 向前、Y 向左。每轴范围为 ±5 米，每格 0.25 米。检查路径时选择「规划预览」，需要行走时选择「实机行走」。实机提交前确认底盘就绪、Sport 租约已确认。卡片可查看任务编号、当前航点和最终回执，也可取消任务。Agent 使用 `robot_sdk.client.UnitreeClient.follow_waypoints`，Python 接口默认预览，显式传入 `execution="live"` 才会驱动底盘。
- **手动控制**　解锁控制并选择 Go2 键盘目标后，W/S 前进和后退，A/D 横移，Q/E 转向，空格停车。前进或斜前移动时，网关用有效前向读数减去 0.34 米估算机头净距，净距小于 0.20 米即触发停车。无有效读数时该规则不触发。触发后松键再按。航点由机载规划器避障。
- **监控**　实时视角显示前置相机画面，设备卡片显示电量、电压、姿态、运动故障码和机头净距。航点地图显示全局规划与局部路径，右侧三维融合图使用机载雷达点云。接入多台设备时，通过 `map_pose` 将各自的局部图对齐到同一坐标系。

机器狗关机时，可在工作站的 `robot/` 目录运行 `python -m unittest discover -s tests/unitree_tests` 验证本地适配。需要 Foxy 的两项集成测试使用模拟 Action 和 Sport 端点，运行方法见[部署指南的仿真验证章节](deploy/unitree/README.md#仿真验证)。

## 无人集群控制台

### 在 Windows 本机启动真机页面

```powershell
cd D:\UAV_agent\robot
python -m robot_sdk.fleet --config fleet.json --port 8770
```

保持 PowerShell 窗口运行，在本机浏览器打开 [无人集群控制台](http://127.0.0.1:8770/multi.html)。
后端在本机读取 `fleet.json`，通过 SSH 读取各台 OWL 自己的 SDK 凭据。Go2 使用上文配置的 SSH 转发和本机 token 文件。
从仓库根目录启动时，可以省略 `--config`。如果根目录没有单独的 `fleet.json`，`--config fleet.json` 也会使用仓库自带的 `robot/fleet.json`。指定其他清单时，相对路径以终端的当前目录为准。
服务在启动时加载设备清单和对应版本的网页。修改清单、更新代码或切换版本后，设备列表上方会提示重启。结束当次操作后，在原 PowerShell 窗口按 `Ctrl+C`，重新运行同一条命令并刷新原网页。网卡改名或更换后，重新连接设备即可刷新网卡选择。
每个端口只接受一个控制台进程。启动时如果提示端口已被占用，请结束占用该端口的旧控制台，再用原端口启动。Windows 上的占用检查、网页版本快照和建图接口兼容性由 [GitHub Actions 回归测试](../.github/workflows/fleet-console.yml) 检查。

OWL 设备卡片的「飞控后端」显示运行值和机上保存值，可选择 Native、EGO Planner 或 Captain。飞机落地锁桨、网页控制已锁定且任务结束后，点击「应用」。SDK 正在运行时会提示重启确认，SDK 已停止时保存至下次启动。Captain 使用厂商控制节点，可使用起降、悬停和航点，直接速度控件会禁用。未安装 EGO 后端的旧版 SDK 会在设备卡片显示版本提示。

1. 打开要测试的无人机。在 Windows 中用可用的无线网卡连接设备清单里对应的热点。多台设备同时接入时，每台使用一张网卡。
2. 在左侧选中目标设备，依次打开「连接」和「机上 SDK」。如果 SDK 已在运行，连接后该开关会自动显示为开启。画面和遥测上线后即可检查相机和地图。
3. 需要操控时打开「解锁控制」，使用该设备自己的面板。试飞前确认定位和电量正常，并确认遥控器可以接管。`OWL-02` 联调时保持旧的 `owl-edge-agent.service` 停止，避免两套服务同时发飞控指令。
4. 结束后确认飞机已落地锁桨，再依次关闭「解锁控制」「机上 SDK」「连接」。在本机 PowerShell 按 `Ctrl+C` 结束控制台。

也可以在本机 PowerShell 用同一套设备清单和 SSH 流程启停机上 SDK。

```powershell
cd D:\UAV_agent
$env:PYTHONPATH = 'src;robot'
python -m robot_sdk.fleet --start-sdk OWL-02 --require-backend ego_planner
python -m robot_sdk.fleet --probe OWL-02
python -m robot_sdk.fleet --stop-sdk OWL-02
```

机器 ID 和热点 SSID 来自 `fleet.json`。默认按 Windows 当前连接的热点选择网卡。用 `--config` 可指定另一份设备清单。启停命令只管理机上已部署的 SDK。启动时可要求特定后端，若当前配置或运行中的后端不匹配，命令会报错。OWL 在启停前都通过机上飞控确认已落地锁桨。

### Agent 真机会话页

先在已落地、锁桨的 OWL 上更新机上 SDK，保留这台设备的部署配置和凭据，并确认运行后端是 `ego_planner`。默认设备清单的 `agent_profiles` 已配置 OWL-01 和 OWL-02，路径相对清单文件。在自定义清单中为要启用 Agent 的设备填写该字段，也可以用 `--agent-profile` 覆盖清单中的档案。实际场地应与任务配置的飞行边界一致。

```powershell
$env:PYTHONPATH = 'src;robot'
$py = 'C:\Users\colab999\anaconda3\envs\uav_agent\python.exe'
& $py -m robot_sdk.fleet --port 8770
```

先在[集群控制台](http://127.0.0.1:8770/multi.html)连接设备并打开「机上 SDK」，再进入 [Agent](http://127.0.0.1:8770/agent.html)。新建会话时可以选多台设备，每条指令选择一台执行，不同设备可并行运行；也可选择“全部关联设备（同指令）”。这会各自运行独立任务，协同分区使用 [多机 Harness](../docs/MULTI_ROBOT.md)。人工控制下拉框选择要中止或降落的任务设备。首次可以输入「查看当前无人机状态」检查预检和调用链。「发送并执行」会在预检通过后自动调度指令中的飞行技能。

OWL-01 和 OWL-02 的默认 Agent 档案使用 `frontier` 选点，并将地图保存到项目的 `maps/survey/`。自主巡视建图时，在会话中选择执行设备并发送：

> 开始建图，然后巡视三个视点，然后保存地图为 corridor，最后返回起点并降落。

Agent 在巡视期间采集配准雷达扫描，达到指令指定的视点数后执行保存，再返航降落。任务记录会显示保存结果和文件路径。巡视需要实时占据图提供已观测空闲空间，预检会在起飞前检查。

要持续探索任务边界内的可达区域，可发送：

> 开始建图，然后持续探索当前区域，然后保存地图为 corridor，最后返回起点并降落。

「持续探索当前区域」需要档案设置飞行边界和 `frontier` 策略。此模式没有整次任务时限或视点和动作总数上限。航段、起降和 SDK 请求仍按各自的超时处理。任务记录显示当前巡视高度的剩余未知格；可达前沿耗尽时仍可能有未知区域。低电量或无安全路径时，Agent 优先返航降落，确认落地后保存已采集的地图并报告覆盖未完成。

如果任务因 `frontiers_blocked` 结束，在该条任务的「查看调用链」里展开「前沿航点筛选详情」。日志按任务坐标列出剩余前沿和最后一轮筛选的候选点，包含任务边界、航段净距、雷达空闲覆盖、前沿视线及此前失败等检查结果。

也可以用一条指令完成采集、探索、保存、返航和降落：

- 「全局建图，保存为 corridor」让无人机沿雷达确认的连通区域探索。打开的门满足通道安全检查时可以通过。
- 「在前方 4 米、后方 1 米、左侧 1.5 米、右侧 1.5 米范围建图，保存为 room」为本次任务指定水平范围，高度沿用档案。前后左右相对于起飞位置和初始机头朝向。
- 「建图，保存为 room」使用任务档案里的范围。

Agent 将这些指令编译为 `map_area`。结构化调用使用 `{"skill":"map_area","bounds":0,"map_name":"corridor"}` 选择全局模式。指定范围时，`bounds` 使用 `min_m` 和 `max_m`，各给出米制 `[x, y, z]`；只给 `[x, y]` 时继承档案的高度范围。省略 `bounds` 则要求档案已经设置边界。

指定范围同时约束 EGO 航点和航段。机上 SDK 会拒绝中途出框的绕障轨迹。更新机上 SDK 后可执行带边界的航行任务。

全局建图水平范围由雷达连通区域决定。机上 SDK 在执行前检查轨迹的完整高度范围，航段必须保持在设定建图航高上下 0.15 米以内。旧版机上 SDK 缺少该能力时，Agent 预检会提示升级。

启用 `flight_height_reference: "vision"` 时，边界和障碍检查把补偿后的 PX4 高度指令换算回雷达地图基准，再与实测位置、原始轨迹一起检查；原有补偿幅度和定位一致性限制仍然生效。当实测位置和原始轨迹均在边界内时，高度补偿指令限制在同一高度范围内，并回收饱和的积分补偿，避免起飞补偿带入首个航段后越界。实测位置或原始轨迹越界仍会记录实测高度、轨迹高度、补偿指令、换算后高度和边界值，并以 `trajectory_bounds_violation` 结束探索，转入返航降落及落地后存图。该控制故障不会因为地图更新而重新尝试航点。

全局高度带内的新候选轨迹还须在上下硬边界各留出 0.05 米跟踪余量，按多项式的精确极值校验。贴边候选会被拒收，已接受的轨迹仍受原有实时检查；不会把候选轨迹的高度裁平或扩大实际高度边界。若规划器始终无法提供满足余量的轨迹，仍会按既有规划/执行超时退出，不能因此宣称覆盖完成。

该技能确认没有安全的下一航点时，先存图再返航，有受阻前沿时会标为覆盖未完成。全局模式记录当前巡视高度的剩余前沿及其相邻未知格。低电量、定位异常或地图失效时优先返航降落，确认落地后保存现有采集数据。

OWL 全局建图返航时，先用实时雷达核对通往起飞点的直线通道。通道可用时按单段距离限制分段飞行，并在每段发出前复查。通道无法确认或途中失效时，沿已飞航迹回退。

新版 OWL EGO SDK 支持全局建图在飞行途中提前选择下一视点。实时雷达确认通道、机上确认轨迹接续安全后才切换。接续失败时继续当前航段。机上 `ego.transit_arrival_m` 和 `ego.transit_arrival_window_s` 可调整中间航点的完成半径和稳定窗口，默认分别为 0.12 米和 0.20 秒。任务档案的 `mission.exploration.continuous_transit` 可以覆盖建图的默认选择。普通精确航点的三维到位半径为 6 厘米。连续 0.5 秒内至少有 5 个不同时间戳的样本处于半径内，位置波动范围不超过 3 厘米，航向也要满足要求。判定通过后继续保持原目标。

已通过独立雷达测高校准的 OWL 可在机上 `deploy/owl/robot.json` 设置 `"flight_height_reference": "vision"`。起飞目标、超高保护、任务垂直边界和建图切片共同使用起飞前锁定的 FAST-LIO 高度。飞行中根据实际离地高度持续修正垂直偏差。一轮飞行内始终以起飞位置的地面为基准。省略该字段时沿用里程计高度。

雷达高度模式下，先用当前 PX4 与雷达的坐标差将地图高度转换为控制器高度，再在原有 ±0.18 米范围内补偿实际跟踪误差，避免坐标差耗尽控制补偿。起飞爬升参考值始终处于地图高度基准，快速上升时不增加正向误差补偿；接近悬停后的向上指令变化不超过 0.08 米/秒，并受起飞速度限制。实际高度超出目标 0.15 米仍触发降落。达到目标并稳定后才记录 PX4 与雷达的高度坐标偏置；导航检查该偏置相对起飞校准值的变化，保留原有 0.15 米变化限值。坐标转换不更新该校准值。未完成校准时沿用原有绝对差检查。返航路径、已验证通道、最低高度检查和航点距离统一使用雷达地图高度，避免把 PX4 坐标偏置加入返航目标。

SDK 日志的 `takeoff_height` 每 0.5 秒记录实测高度、目标高度、PX4 高度、实际控制指令、补偿量和最近上升进展。`no measured upward progress` 表示尚未进入目标高度允许区间，并且连续 10 秒没有新增至少 3 厘米的上升进展，并不表示起飞后完全没有离地。

机上配置 `"horizontal_velocity_compensation": true` 后，起飞、原地悬停和精确航点停稳阶段用 PX4 与 FAST-LIO 两路位移共同估计水平速度偏差。平移轨迹执行期间不加这项前馈。平移末端的补偿上限为 4 厘米/秒。保持起飞锚点时，两路位置持续同向偏移才允许逐级升至 6、8 厘米/秒。定位失效或坐标系变化时清零。降落切换期间保持有效的原目标和高度转换，退出 OFFBOARD 后停止补偿。

雷达高度模式下，位置控制优先在相同时间段比较 PX4 平均垂速与 FAST-LIO 高度变化率。时间窗口不完整时使用慢滤波。稳定悬停时，只有高度持续偏离目标且新补偿方向能抵消偏移，才加快滤波响应。补偿限制在 ±0.25 米/秒，变化率不超过 0.25 米/秒²，离地 0.1–0.3 米渐入。直接速度控制或数据失效时清零。`height_velocity` 日志记录原始速度、时间对齐状态、残差和实际前馈。该机制只修正控制指令，PX4 原始垂速保持不变。

同一模式下，注册扫描与自由空间射线的起点使用扫描时间匹配的 FAST-LIO 高度，保留原有水平位置和雷达安装偏移。没有同帧、同 epoch 且间隔不超过 0.12 秒的高度样本时，地图扫描返回 stale，不退回 PX4 高度。原始遥测和其他传感器的 observation_pose 不变。

EGO 重规划未通过连续性检查时，拒绝新轨迹并继续验证、执行已接受的轨迹；显式停止轨迹仍中止，旧轨迹到期且未达到目标仍按原超时失败。`handover_rejected` 记录被拒绝的轨迹编号与时间，不放宽连续性或通道阈值。

机上配置 `ego.global_height_difference_action` 默认是 `"abort"`，兼容旧配置。设为 `"record"` 后，仅全局建图使用的无水平边界航段不再因 PX4／FAST-LIO 高度差超限而中止；有矩形范围的局部建图、普通航点及起飞检查保持原行为。SDK 的 `navigation_height` 日志每 0.5 秒及超限状态变化时记录原始高度差、起飞校准偏置、相对偏差和处理策略；`state.navigation.height_difference` 同时提供最新值、是否超限和该航段最大绝对偏差。雷达高度失效、定位失效或切换、实际位置或轨迹越过高度边界、通道和电量检查仍然生效。此选项不修改飞控融合参数。

此配置还应让 EGO 的轨迹起点使用相同高度：在机上 `ego` 配置中设置 `"height_odometry_topic": "/robot_sdk/ego_height_odometry"`，并把 EGO 启动文件的 `odom_topic` 指向这个话题。SDK 保留 PX4 水平里程计，仅用新鲜 FAST-LIO 高度和垂直速度生成供规划器使用的里程计副本，不修改 MAVROS 原话题。没有订阅者或适配数据超过 0.25 秒未更新时，规划器预检与执行检查不通过。默认不启用该适配；切换必须在落地锁桨时进行，回退时同时恢复 SDK 配置和 EGO 的话题配置。

启用该基准后，会话中的相对移动使用当前 FAST-LIO 高度计算目标，原地转向保持已锁定的悬停高度。任务状态同时保留 PX4 原始 `position` 和 `height_reference`，用于核对融合高度偏差；相对升高量由同一参考点的起飞前后高度差计算。

原厂 OWL EGO 的手动航点存在 1 米的世界坐标高度下限。采用统一离地基准的设备可在厂商 `ego-planner2` 源码目录应用 [航点高度补丁](deploy/owl/ego_planner_goal_height.patch)，重新构建 `ego_planner_node`，并在该设备的启动文件中设置 `/ego_planner_node/fsm/respect_goal_height` 为 `true`。SDK 继续校验实际规划终点、最低飞行高度和轨迹净空。该参数默认关闭。

指定范围建图启用中途接续时，靠边的候选点会向任务边界内缩，给实际跟踪误差留出余量。机上仍按任务范围检查完整轨迹和实测位置。

「中止任务」结束当前动作和剩余技能，空中由飞控悬停；「平稳降落」结束任务并发起降落。实际落地锁桨后才释放设备。界面显示「状态未确认」时查看真机并用遥控器处置。会话和各次任务的 SQLite 事件、取证图保存在 `outputs/agent_console/`。

### 用模拟器检查页面

在 `robot` 目录的 PowerShell 窗口中运行以下命令，再打开 [模拟控制台](http://127.0.0.1:8771/multi.html)。

```powershell
python -m robot_sdk.fleet --demo --port 8771
```

### 设备清单

设备清单使用 [fleet.json](fleet.json)。`devices` 数组的每一项对应一台设备，`id` 在清单中唯一。
默认清单包含一台 Go2（`go2_01`）和两台 OWL。也可以用 `--config <文件>` 加载另一份清单。

- Go2 使用 `provider: "unitree"`。将 `robot_id` 设为对应机载配置中的标识，`sdk_port` 设为本机 SSH 转发端口，`token_file` 填相对于仓库根目录的凭据文件路径。每台 Go2 单独配置这三项。
- OWL 使用 `provider: "owl"`，配置自己的 `ssid` 和 SSH 目标 `host`。默认清单启用
  `auto_interface: true`。在 Windows 连接目标热点后，控制台和 CLI 会按当前 SSID
  查找对应的网卡，设备卡片在连接时显示该网卡名称。热点尚未连接时，提示先在
  Windows 连接。网卡不足时，列出可用数量和未分配的设备。同一热点出现在多张可选
  网卡上时，提示只保留其中一张。
- 自定义清单可继续用 `interface` 或 `interface_index` 显式绑定网卡。
  按名称绑定时，`profile` 缺省使用与 SSID 同名的 Windows 配置文件。
  `protected_interface_macs` 按永久 MAC 保留上网网卡，`protected_interfaces` 按名称保留。
  两台 OWL 可通过各自的网卡使用同一 IPv4 地址。SSH 按接口索引绑定，用
  `ssh_host_key` 匹配 `known_hosts` 中的已验证密钥，并核对机上 SSID。
- 其他机器人使用 `provider: "http"` 时，填写可达的 `host`、`sdk_port` 和本机环境变量名
  `token_env`。外部 SDK 启停由该机器人的管理程序负责。接入有专用启动方式的设备时，
  可在 `fleet_transport.py` 实现适配器并在 `fleet.py` 注册新的 provider。
- `map_pose` 可选，填 `[x, y, z, yaw_deg]` 将设备局部位姿变换到共享地图坐标。
  集群里没有显式配置任何 `map_pose` 时，第一台返回有效局部图的设备定义全局原点，其余设备的图等待标定。
  填写外参后，用同一参考坐标系描述各设备的原点和 yaw。定位重置后的新图先保留在该设备的局部图里，重新标定后再开始一次融合。

### 3D 占据融合

右栏上方显示全局占据体素和已对齐的在线设备位置，下方显示每台设备当前的局部占据图。拖动旋转，滚轮缩放，双击复位。本机控制台运行期间按设备时间顺序持续采样，即使网页未打开也会积累已经观测到的区域。`fleet.json` 可用 `"mapping": {"voxel_m": 0.15, "max_voxels": 180000, "max_view_voxels": 16000}` 调节全局分辨率、体素池容量和网页绘制预算。

OWL SDK 通过 `GET /map3d` 导出未膨胀的 EGO 局部占据图，设备配置的 `mapping.topic` 可改数据源。厂商的占据图消息没有有效源时间时，SDK 使用机上接收时刻。其他机器人在 `capabilities` 中声明 `map3d`，并通过同一接口提供 `format: "occupancy3d-v1"`、`frame_id`、`epoch`、`stamp_s`、`voxel_m` 和 `occupied`。`occupied` 是设备固定地图系下以米为单位的 XYZ 占据体素中心点，可附带同坐标系的 `position` 和弧度 `heading`。`epoch` 在局部地图坐标重置时更新。接口支持可选的 `free` 字段，用于清理同一设备先前的占据记录。OWL 的当前接口只提供已占据体素，局部滚动窗口里消失的体素会保留在全局图中。

Harness 可显式请求 `GET /map3d?free=1`。OWL 根据近期配准点云、同坐标系的里程计和雷达外参计算 `free`，每个点表示边长为 `free_voxel_m` 的空闲体素中心。`free_status` 为 `ready` 时，`free_stamp_s` 提供对应的点云时间。普通 `GET /map3d` 仍供集群建图使用。

### 保存地图、自动重定位与点选航点

保存的 `.uavmap` 也可供单机 Harness 的 `load_map`、`start_mapping`、`save_map` 技能复用。
搜索会利用地图的空间连通性为视点评分，实时 SDK 地图继续负责航点检查。
参见 [Harness 地图技能与只读定位检查](../src/uav_agent/README.md#single-robot-instruction)。

在运行集群控制台的 Windows 电脑上安装 Open3D。机上部署更新后的 SDK，扫描采集沿用 ROS 和 NumPy。以下命令在仓库根目录运行。

```powershell
python -m pip install ".[survey]"
$env:PYTHONPATH = 'src;robot'
python -m robot_sdk.fleet --config robot/fleet.json --port 8770
```

1. 在「保存地图与航点」里选择一台已联网、SDK 已启动的 OWL，点击「开始建图」。用现有网页键盘控制或实体遥控器飞行，覆盖预期定位区和航点高度附近的空间。点击「结束并保存」后，控制台将 `.uavmap` 写到项目的 `maps/survey/`，并在页面显示完整路径。留空「地图名称」会按电脑本地保存时间命名，例如 `20261208-113045.uavmap`。也可以填写自己的名称，遇到重名会自动加编号。「下载地图」可额外导出一份。定位纪元变化时会停止累积，此前采集的有效数据仍可保存。
2. 重新打开控制台或换一台电脑后，点击「导入地图」。所有已连接的 OWL 各自匹配新雷达扫描。匹配稳定后显示每台飞机在保存地图里的 XYZ 和航向。几何特征不足、重叠不足或存在多个近似解时，面板会继续等待有效扫描。
3. 选一台已定位的飞机，按原流程启用控制并起飞。地图航点要求使用 `ego_planner`，并确认飞行模式为 OFFBOARD。俯视图绿色区域表示该高度已观测到空闲体素，点击预览，核对地图坐标和高度，再点「确认发送航点」。默认高度取该机当前地图高度。控制台转换目标坐标，EGO 根据机上实时地图规划并避障。面板显示航点状态，可取消航点。遥控器接管退出 OFFBOARD 后，机上结束该航点。

保存地图使用首次建图的局部坐标系，其他飞机通过实时配准进入同一坐标系。地图导航限制在 EGO 可规划的范围，遇到规划失败可重新选点。保存图只接受本控制台生成的 `.uavmap`。

扫描接口是 `GET /survey/scan`，默认使用 `/ego_planner_node/grid_map/cloud`。可在机上配置 `mapping.survey_cloud_topic` 指定与 SDK 里程计同坐标系的配准点云话题。接口提供扫描时间、采集位姿、雷达原点和定位会话。带 `map_context` 的 `POST /goal` 必须使用本机世界坐标，SDK 会校验会话、坐标系和定位纪元。

`--demo` 可体验单机采集、文件下载和导入，以及两台模拟 OWL 的自动重定位。模拟设备使用基础飞控后端。地图航点执行可以通过假 ROS 的 EGO 测试验证，实际点云质量、重定位精度与避障需在实机环境验收。

以下为通用 `http` 设备示例。Unitree Go2 的配置可直接参考默认清单中的 `go2_01`。

```json
{
  "id": "DOG-01",
  "name": "机器狗",
  "kind": "dog",
  "provider": "http",
  "host": "192.168.10.42",
  "sdk_port": 8801,
  "token_env": "DOG_01_TOKEN",
  "capabilities": ["velocity", "waypoint", "camera", "track", "map"],
  "axes": ["x", "y", "yaw"]
}
```

兼容接口沿用单机 SDK 的 `GET /state`、`GET /camera?depth=0`、`GET /map3d`、
`POST /velocity`、`POST /goal/stop` 和 `POST /command`、`GET /jobs/<id>`。
地面设备的 `/state` 返回 `state.position`、`heading`、`localisation_ok`
和表示可移动的 `motion_ready`。速度接口须接受 `frame: "body"` 与
`timeout_s`，航点命令使用 `move_by`。声明 `map` 能力的设备通过 `GET /map`
提供 PNG 或 JPEG 建图图层。OWL 由适配器根据飞控状态判断可移动状态。

「解锁控制」授予页面发送运动指令的权限，飞机的飞控解锁由「起飞」操作执行。
群控发送到当前所有已解锁控制的设备。相对航点分别按每台设备自己的机体坐标计算。
群体起飞会检查目标飞机的在线、定位和地面状态，再把起飞请求发给整组目标。
群体降落面向当前在线且已解锁飞控的飞机，单机面板也可独立起飞或降落。
从键盘下拉框选定群体或设备后，W/S 前后、A/D 平移、Q/E 转向、R/F 升降，
空格停止移动。松开滚轮或键盘会发送停止指令，速度命令也带有机上超时。

机上启动 / 停止（SSH 进无人机后执行，免 sudo，不碰厂商栈）：

```bash
~/uav_agent/uav.sh start      # 起机上服务 + 网页（nohup，日志 ~/uav_agent/logs/server.log），就绪后打印控制台地址
~/uav_agent/uav.sh status     # 进程 + /health（模式 / 解锁 / 电量 / 定位）
~/uav_agent/uav.sh log -f     # 跟日志
~/uav_agent/uav.sh restart    # 改完代码 deploy.sh 推上去后重启
~/uav_agent/uav.sh stop
```

- 网页控制台地址就是 `start` / `url` 打印的那一行（token 在机上 `~/uav_agent/token`）。
- 前提：厂商栈（mavros / Captain / 云台 / 相机，`/opt/appNormalfs/sbin/visquad.sh`）已经在跑；没起时 `start` 15 s 内报 `service exited during startup` 并附日志尾部。
- 要开机自启再装 systemd（机上一次性 `sudo bash ~/uav_agent/sdk/deploy/owl/install_on_drone.sh`，之后 `systemctl start|stop uav_agent`）；和 `uav.sh` 二选一，别混用。
