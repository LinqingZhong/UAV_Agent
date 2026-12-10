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

SDK 先用观测位姿恢复世界目标，再读取当前位姿计算剩余位移。示例里的时间戳和 epoch 换成同一帧的实际值。响应中的 `delta_from_current_world` 是接单时的实际剩余位移。`state.navigation` 显示执行状态，`state.planner` 显示点云和规划器心跳是否就绪。新轨迹通过衔接检查后，执行器按 ROS 时间切换；3 cm 的到达判定使用停稳后的实测位置。厂商 `PolyTraj` 没有任务 ID，换航点时还会重置 `traj_id`。SDK 用 ROS 开始时间排序，并结合终点和衔接检查过滤旧轨迹。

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
cd robot  # 从仓库根目录进入
python -m robot_sdk.fleet --port 8770
```

保持 PowerShell 窗口运行，在本机浏览器打开 [无人集群控制台](http://127.0.0.1:8770/multi.html)。
后端在本机读取 `fleet.json`。Go2 使用上文配置的 SSH 转发和本机 token 文件。以下步骤适用于 OWL，后端通过 SSH 读取各台 OWL 的 SDK 凭据。

1. 打开要测试的无人机。单机联调时，只打开目标机，并使用下文清单中绑定的 Wi-Fi 网卡。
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

机器 ID 和绑定的网卡来自 `fleet.json`。用 `--config` 可指定另一份设备清单。启停命令只管理机上已部署的 SDK。启动时可要求特定后端，若当前配置或运行中的后端不匹配，命令会报错。OWL 在启停前都通过机上飞控确认已落地锁桨。

### 用模拟器检查页面

在 `robot` 目录的 PowerShell 窗口中运行以下命令，再打开 [模拟控制台](http://127.0.0.1:8771/multi.html)。

```powershell
python -m robot_sdk.fleet --demo --port 8771
```

### 设备清单

设备清单使用 [fleet.json](fleet.json)。`devices` 数组的每一项对应一台设备，`id` 在清单中唯一。
默认清单包含一台 Go2（`go2_01`）和两台 OWL。也可以用 `--config <文件>` 加载另一份清单。

- Go2 使用 `provider: "unitree"`。将 `robot_id` 设为对应机载配置中的标识，`sdk_port` 设为本机 SSH 转发端口，`token_file` 填相对于仓库根目录的凭据文件路径。每台 Go2 单独配置这三项。
- OWL 使用 `provider: "owl"`。配置该机自己的 `ssid`、Windows 网卡名称 `interface`
  和 SSH 目标 `host`。使用现有 Windows Wi-Fi 配置文件和已验证的 OpenSSH 密钥
  登录。`profile` 缺省时使用与 SSID 同名的配置文件。`ssh_host_key` 用于匹配
  `known_hosts` 中该设备的记录。两个独立网卡可以分别连接同一 IPv4 地址的 OWL，
  每条 SSH 通道按网卡绑定并核对机上 SSID。
- `protected_interfaces` 保留上网网卡。当前内置 `Wi-Fi` 连接 BHI-free，
  `OWL-01` 走 UGREEN 的 `Wi-Fi 4`（2.4 GHz），`OWL-02` 走 Realtek 的 `Wi-Fi 3`（5 GHz）。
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
