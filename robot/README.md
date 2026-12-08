# robot/ — 机器人 SDK（基于厂商接口，部署在机器人上）

每种机器人一套 SDK，**每个机器人实例一个进程**；同款多台 = 同一程序多份配置。
第一套是猫头鹰 OWL mini3L 无人机，提供 `native`、`ego_planner` 和 `captain` 三种控制后端。

```
robot_sdk/
├── owl/            无人机：topics（厂商话题唯一事实源）/ telemetry / camera / control / robot
├── teleop.py       键盘控制：按键 → 漂移目标点 → goal；松键/断心跳即悬停
├── server.py       机上 HTTP 服务 + 网页控制台（GET /）
├── client.py       任意机器可用的 Python 客户端
├── web/teleop.html 网页：相机画面、状态/电量、键盘、航点、起飞/悬停/降落、俯视图
└── sim/            本机假无人机（fake_ros + fake_drone），无 ROS 也能跑全链路
deploy/owl/         robot.json、uav.sh（机上一键启停）、systemd service、机上/本机部署脚本、详细 README
tests/              58 个测试：单元 + 假无人机端到端
flight_tests/       真机测试脚本（机上 ~/uav_agent/tests/）：read_only_check.sh 只读检查、flight_test.sh 分步试飞
```

机上项目目录 `~/uav_agent/`：`sdk/` = 本目录整体，`tests/` = `flight_tests/`，`logs/` = 服务日志；以后要传的文件都放这里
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

SDK 先用观测位姿恢复世界目标，再读取当前位姿计算剩余位移。示例里的时间戳和 epoch 换成同一帧的实际值。响应中的 `delta_from_current_world` 是接单时的实际剩余位移。`state.navigation` 显示执行状态，`state.planner` 显示点云和规划器心跳是否就绪。新轨迹通过衔接检查后，执行器按 ROS 时间切换；3 cm 的到达判定使用停稳后的实测位置。厂商 `PolyTraj` 没有任务 ID，换航点时还会重置 `traj_id`。SDK 用 ROS 开始时间排序，并结合终点和衔接检查过滤旧轨迹。

## 无人集群控制台

### 在 Windows 本机启动真机页面

```powershell
cd D:\UAV_agent\robot
python -m robot_sdk.fleet --config fleet.json --port 8770
```

保持 PowerShell 窗口运行，在本机浏览器打开 [无人集群控制台](http://127.0.0.1:8770/multi.html)。
后端在本机读取 `fleet.json`，并通过 SSH 读取各台 OWL 自己的 SDK 凭据。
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

先在[集群控制台](http://127.0.0.1:8770/multi.html)连接设备并打开「机上 SDK」，再进入 [Agent](http://127.0.0.1:8770/agent.html)。新建会话时可以选多台设备，每条指令选择一台执行。首次可以输入「查看当前无人机状态」检查预检和调用链。「发送并执行」会在预检通过后自动调度指令中的飞行技能。

OWL-01 和 OWL-02 的默认 Agent 档案使用 `frontier` 选点，并将地图保存到项目的 `maps/survey/`。自主巡视建图时，在会话中选择执行设备并发送：

> 开始建图，然后巡视三个视点，然后保存地图为 corridor，最后返回起点并降落。

Agent 在巡视期间采集配准雷达扫描，达到指令指定的视点数后执行保存，再返航降落。任务记录会显示保存结果和文件路径。巡视需要实时占据图提供已观测空闲空间，预检会在起飞前检查。

「中止任务」结束当前动作和剩余技能，空中由飞控悬停；「平稳降落」结束任务并发起降落。实际落地锁桨后才释放设备。界面显示「状态未确认」时查看真机并用遥控器处置。会话和各次任务的 SQLite 事件、取证图保存在 `outputs/agent_console/`。

### 用模拟器检查页面

在 `robot` 目录的 PowerShell 窗口中运行以下命令，再打开 [模拟控制台](http://127.0.0.1:8771/multi.html)。

```powershell
python -m robot_sdk.fleet --demo --port 8771
```

### 设备清单

设备清单使用 [fleet.json](fleet.json)。`devices` 数组的每一项对应一台设备，`id` 在清单中唯一。
默认清单有两台 OWL。也可以用 `--config <文件>` 加载另一份清单。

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

例如在清单中添加一台使用兼容 HTTP SDK 的机器狗。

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
