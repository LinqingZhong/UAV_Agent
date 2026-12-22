# WRP 室内搜索与仿真回归

## 从仓库根目录运行

`uav_agent.airsim_run` 有三种运行方式。请在报告中同时记录 `backend`、用例名和评分器。历史实验成绩见[阶段进展](阶段进展.md)。

| 选项 | 运行环境 | 评分依据 |
| --- | --- | --- |
| `--backend local` | CPU 合成房间，本地生成图像、深度和激光扫描 | 仓库自带的 `indoor-v1` 和导航到达检查 |
| `--backend airsim` | 已启动的本地 AirSim SimpleFlight 专用仿真场景 | 同一套仓库评分逻辑，运用仿真器提供的物体位置和碰撞信息 |
| `--backend wrp`（默认） | 原 WRP 工程、用例、启动器及其 AirSim 运行环境 | 原 WRP 评测器和导航到达检查 |

### CPU 本地回归

以下命令使用 PowerShell。安装 `simulation` 可运行全部内置用例。基础安装中的 NumPy 和 Pillow 已能运行搜索与导航。双机用例依赖 OpenCV 的 ArUco 模块。

```powershell
python -m pip install -e ".[simulation]"
$env:PYTHONPATH = 'src;robot'
python -m uav_agent.airsim_run mission --backend local --record --output outputs/search
python -m uav_agent.airsim_run mission --backend local --case indoor_toolbox_search_unlimited --no-overview --output outputs/no-overview
python -m uav_agent.airsim_run nav-test --backend local --obstacle --output outputs/nav
python -m uav_agent.airsim_run nav-test --backend local --ground 0.35 --obstacle --output outputs/ground
python -m uav_agent.airsim_run encircle --backend local --output outputs/team
```

每轮写入 `round_01.json` 等文件。指定 `--rounds N` 可连续运行多轮。重复使用同一个输出目录会覆盖同名报告。全部成功时返回 0，任一轮出错或未通过评分时返回 1，参数无效时返回 2。搜索报告的 `memory` 指向本轮目录，包含事件数据库、观测和已保存的照片。启用前置普查时还会生成 `overview.json`，启用 `--record` 时会记录供复盘使用的帧和地图。

- **搜索**默认时限 180 秒，`indoor_toolbox_search_unlimited` 为 900 秒。检查保存照片中的目标框、目标中心的投影、完整入画、2.5 米距离上限、返航误差、落地状态、时限与碰撞。内置识别器按相机图像中箱体和提手颜色判断，不能解释任意指令。自定义任务需要 `--edge-model`。在内置用例中覆盖指令不会改变评分目标。
- **导航**用实时扫描构建体素地图。加 `--obstacle` 后，评测要求障碍实际出现、到达目标且没有碰撞。用 `--legs` 可单独测短航段耗时。
- **双机**默认使用 `indoor_encirclement` 的结构化参数。评分器按两个仿真体到标记小车的间距、夹角和高度计算连续达标时间，任何一项中断都要重新计时。

本地场景使用简化运动学、平面激光射线和合成相机。内置搜索使用固定布局，重复运行适合检验代码回归。它无法复现原 WRP 的随机场景、真实模型延迟和 UE4 物理效果。不要把本地通过率计入原始基准。

### 直连已有的 AirSim 场景

请在当前 Python 环境准备与仿真器匹配的 `airsim` 客户端。此方式连接 `127.0.0.1`，**开始与结束时会重置该仿真实例**。请使用独占场景。

- AirSim 设置使用 `SimMode=Multirotor`，车辆类型为 `SimpleFlight`。单机用例需要一架，双机用例需要两架。位置以设置中的 X、Y、Z 为各机局部 NED 原点偏移，起点位于同一水平地面。
- 每架仿真机启用 `Lidar`，设置 `DataFrame=SensorLocalFrame`，雷达位于机身中心上方 0.12 米。配置 `FrontCamera`，场景图像和 `DepthPerspective` 使用相同的 16:9 分辨率、85° 水平视场角。
- 搜索场景需要黄壳黑柄工具箱，目标 Actor 原点设在箱体中心。双机场景需要带可见 ArUco 标记的小车。使用 `--target-actor` 传入真实场景对象名。导航临时障碍需要场景支持生成 `Cube`。

```powershell
python -m uav_agent.airsim_run nav-test --backend airsim --port 41451 --obstacle --output outputs/rpc-nav
python -m uav_agent.airsim_run mission --backend airsim --port 41451 --target-actor YellowToolbox --edge-model D:/models/InternVL3_5-1B-HF --output outputs/rpc-search
python -m uav_agent.airsim_run encircle --backend airsim --port 41451 --target-actor MarkedCart --output outputs/rpc-team
```

### 原 WRP 工程

可直接在工程根目录执行原命令，或从这里用 `--benchmark-root` 指定含 `benchmark/cases/` 的工程根目录。原工程须包含相应室内用例、支持激光雷达的启动器、资产、Python 依赖和评测器。缺失用例会明确报错，不会自动切换到合成场景。

```powershell
python -m uav_agent.airsim_run mission --backend wrp --benchmark-root D:/wrp/bench_1204 --port 59231 --edge-model D:/models/InternVL3_5-1B-HF --cloud-vision-url http://127.0.0.1:18000/v1 --output outputs/wrp
```

## Web 控制台与 CLI 的视觉配置

OWL-01 和 OWL-02 的 Web 和 SDK 命令行任务共用同一套模型配置。云端 Qwen3.8-27B 处理指令、选择候选视点、描述场景，并复核本机 OWLv2 检出的目标。集群控制台的设备卡片显示 Qwen 连接状态。单机和批量任务都沿用设备档案。

Web 任务在搜索、目标拍照及带搜索目标的区域建图期间，按设备在视频预览上叠加 OWLv2 检测框。黄框标出候选，绿框和 ✓ 表示云端复核通过。若任务指定了文字，同一框内的文字也须匹配。百分比始终为 OWLv2 的检测置信度。

预览使用当前画面做本地检测，复用任务已有的 Qwen 复核结果，不会额外上传图像。跨帧显示绿框要求框的位置和框内图像仍然相似，最多沿用复核结果 4 秒。目标离开画面或设备断开时清除检测框。框的颜色仅供观察，任务完成情况请查看 Agent 时间线。

使用 `start_console.cmd` 或 `python -m robot_sdk.fleet` 启动默认控制台时，会在后台建立 SSH 隧道，将本机回环端口 18180 转发至模型服务器的回环端口 18000。控制台定期读取 `/v1/models` 核对模型名称。连接检查不会上传图片或执行任务。远端模型服务仍需单独运行。

隧道设置位于 [robot/fleet.json](../robot/fleet.json) 的 `cloud_vision_tunnel`。SSH 使用本机密钥和已验证的主机密钥，关闭交互式密码提示。连接中断后，OpenSSH 通过保活检测失联，控制台在进程退出后按 1、2、4 秒递增重试，最长间隔 30 秒。已有可用隧道时直接复用，外部进程占用端口时等待，不会终止该进程。重连后不会重新提交失败的飞行任务。

设置 `enabled` 为 `false` 可关闭隧道管理。仅使用匹配本机端口的 Agent 档案时才启用。模拟模式、SDK 启停命令和单独运行的 CLI 不会拉起隧道。找物与目标拍照仍会在预检时检查模型连接。

自定义设备可参考 [OWL-01 档案](../examples/harness_owl01.json)，用 `--agent-profile` 指定档案。旧档案应将 `web_cloud_vision` 改为 `cloud_vision`，并用 `open_vocabulary` 替换 `edge`。安装项目的 `vision` 依赖，确认本机已有 OWLv2 权重。

```json
{
  "open_vocabulary": {
    "model_path": "D:/models/owlv2-base-patch16-ensemble",
    "device": "cuda:0",
    "threshold": 0.18
  },
  "cloud_vision": {
    "base_url": "http://127.0.0.1:18180/v1",
    "model": "qwen3.8-27b",
    "overview": {"share": 0.5, "object_pass": true}
  }
}
```

- Qwen 服务会收到任务文本和选点上下文。找物和目标拍照仅发送候选区域裁图，场景描述会发送相机画面。需要认证时，在 `cloud_vision` 中设置 `"token_env": "WRP_VISION_TOKEN"`，在进程环境中提供密钥。
- 视觉任务执行前，Qwen 提取英文类别和属性。OWLv2 同时使用类别、外观、局部遮挡及画面边缘描述，短复合名词还可用中心词检索。按目标设置的 `open_vocabulary.queries` 优先。实际提示词见 `mission_started.visual_queries`。不同任务隔离检测词、图像缓存和复核记录，同路径、同设备的权重共享。
- 任务取帧使用 `sync_pose=1`。更新机载 SDK 和本机控制台后，EGO 后端最多等待 220 毫秒，按图像时间戳插值里程计位姿。使用视觉高度时还需要有效的 FAST-LIO 高度样本。缺少配准数据的移动帧会被拒绝。预览取流不等待。可查看 `in_flight_vision_summary` 的 `distinct_frames`、`max_pose_wait_ms` 和 `rejection_reasons`，以及 `in_flight_candidates` 中的提示词、候选框与分数。
- 左右边缘被截断的目标可触发 `edge_recheck_requested`。移动中需要两个不同时间戳的连续检出，且方位一致。到达航点时，最近一帧须在 2.5 秒内，距离不超过 0.35 米。等待定点复核期间，若仍在到达位置附近，线索可保留到采集后 20 秒。每个目标最多尝试三次转向，成功转向后 0.5 米内不重复，转向失败不计为已观察。
- 开启 `exploration.occlusion_aware` 的实时前沿搜索会在普查和拍照阶段共享疑似目标。同一目标描述在不同帧出现、视线相符且关键特征或轮廓被遮挡时，记录 `occlusion_hint_repeated`。规划器从实时通道检查通过的相邻位置中选取侧向视点，朝向疑似目标并重新拍摄。每条重复线索最多尝试三次，每个目标描述累计最多六次。只有当前画面独立通过任务要求才可确认目标。
- 原地转向因净空不足被拒后，`turn_position_blocked` 记录所在网格，30 秒内跳过该位置的其他搜索转向。边缘复查遇阻时记录 `edge_recheck_deferred`，允许尝试一次替代视点，计入上述六次限额。`side_review_requested` 记录复查原因、相机时间戳和尝试次数。所有动作仍受实时避障、任务范围和返航余量约束。
- `overview` 默认开启，设为 `false` 只跳过前置普查。`share` 可设为 0.1 至 0.8。`object_pass` 控制家具补查。单独发出的命名建图任务仍按原流程保存地图。

## 环视后如何搜索

OWL 第一次搜索默认原地环视 8 个方向，OWLv2 检测每个方向的关键帧，Qwen 复核候选框。如果当前目标要求指定文字，读全并匹配物体属性后就结束环视或区域搜索，优先用新画面复核该目标。画面边缘的残缺文字只保留为线索，单次远景文字不匹配不会排除整片位置。拍照仍需通过当前画面的文字、构图和任务指定的距离检查。

有明确飞行边界且要求实测空闲通道时，EGO 返航先检查到起点的直线。净空不足或雷达无法确认整条通道时，控制台记录 `return_corridor_blocked`，优先接回已飞过的航点，必要时在当前观测到的空闲区内绕行。每次只选取不超过 `max_leg_m` 的一段，记录 `return_segment`。下发前重新检查实测位置、任务边界、电量、飞行模式、规划器和雷达通道。缺少可验证的航段时停止返航移动，沿用任务保护流程。

机载 SDK 明确报告 `mission_bounds_plan_rejected` 时，表示初始轨迹在执行前被拒。飞机停稳、失败目标一致且电量高于返航阈值时，控制台最多重试一次，记录 `return_bounds_replan`。短距离尝试中点，长距离按上述规则重新分段。实测越界、定位故障或仅有错误文字时均不触发重试。新版 SDK 的 `rejected_bounds` 给出首个越界轨迹段的任务坐标轴、上下限、极值、越界方向和超限米数，便于区分规划拒绝与实际飞行越界。

| 指令示例 | 环视后仍需搜索时的行为 |
| --- | --- |
| `加载地图 demo_01-2，然后寻找红色水瓶并拍照，最后返回起点并降落。` | 用当前雷达扫描确认旧图定位。在飞行边界内，按可达性、预计新增相机视野和路径长度选视点，每次只走一段，再用实测位置重新规划。 |
| `寻找红色水瓶并拍照，最后返回起点并降落。` | 未配置 `saved_maps.initial` 时，持续更新实时地图，探索已知空间与未知区域的交界。途中检查相机画面，必要时补查家具附近。 |

- 地图名称从 `saved_maps.directory` 读取。指定的地图缺失、定位失败或定位过期时会停止使用该路线，不会自动改成无图飞行。已有地图只提供几何信息。两种模式都保留任务边界、实时避障和单航段限制。
- 无图搜索时，若设备支持配准扫描且已配置地图目录，系统会同步采集。正常确认落地且数据足够时，自动保存 `search-YYYYMMDD-HHMMSS.uavmap`，重名会添加序号。它只覆盖搜索途经的区域。单独下达的建图和保存指令仍由指令本身管理。
- OWL-01 默认以起飞点和初始机头朝向为基准，搜索范围为前方 5 米、后方 2 米、左右各 5 米，任务时限为 10 分钟。
- 环视的拍摄和转向单独记为 `initial_scan_actions`，仍计入任务总时长和耗电。环视后的探索、观察和复核共用动作预算，OWL-01 为 200 次，OWL-02 为 24 次。无图前沿普查从环视结果返回或等待结束后计时，默认使用剩余可用时间的一半，最多 60 秒。两台 OWL 的搜索指令包含返航时，`overview.return_time_reserve_s` 预留 30 秒。
- OWL-01 的 `overview.scan_battery_estimate` 设为 0.16。起飞时电量高于返航阈值但余量不超过 16 个百分点，控制台会提示环视可能提前结束。该值仅用于提示。已达返航阈值时不启动搜索飞行，飞行中触及阈值则停止搜索并执行后续返航或降落。
- 在调用链中看 `search_mode_selected` 的 `saved_map` 或 `live_mapping`。`view_selected` 的 `saved_map_goal_m` 是地图规划的最终视点，`offset_m` 是本段航点。自动保存结果见 `search_map_saved` 或 `search_map_unavailable`。环视直接命中时可以没有搜索模式事件。

### 搜索航段暂时无法通过时

如果航点下发前雷达无法确认整条通道，系统保留这次探索动作，暂停选择该网格 3 秒。收到时间戳更新的实时扫描后，先重新规划其他可达视点。常规选点无结果时，再尝试更短的航段。使用已保存地图时，短航段也必须留在地图内的可通行区域。所有航段都要通过实时通道检查。

同一位置的恢复窗口为 9 秒，最多允许 5 次航段预检拒绝，普查与目标复核共用这个窗口。等待期间继续检查悬停状态、电量、任务时限和控制指令。调用链中的 `search_corridor_wait` 表示等待雷达更新，`search_corridor_replan` 表示已选出待验证的航段。若持续无法确认通道，任务以 `search_corridor_unconfirmed` 记录搜索未完成，并继续执行指令中的返航和降落。`reachable_views_exhausted` 表示当前可达视点已检查完毕。

## 从相机观测到 OWL 航点

查看 Agent 页「查看调用链」中的 `waypoint_submitted`。同一条记录里的 `mission_goal` 是计划航点，`sdk_goal` 是发给 `POST /goal` 的绝对位置和航向。两者由同一个 `goal_id` 关联到 `waypoint_arrived` 或 `view_pose_ready`。复盘时同时查看 `turn_only`、`arrival_mode`、`odom_frame`、`odom_epoch` 和 `height_source`。原有 `position`、`yaw` 字段仍表示世界坐标米和弧度。

| 数据 | 坐标与单位 |
| --- | --- |
| 指令 `move` | `frame=body`，以当前机头为前方。位移 `offset_m` 按前、左、上排列，`yaw_deg` 是相对转角 |
| 任务航点 `mission_goal` | `frame=mission`，原点固定在任务起点，轴向由初始航向确定。位置 `offset_m` 用米，`yaw_deg` 相对初始航向，左转为正 |
| SDK 航点 `sdk_goal` | `frame=world`，`x,y,z` 为设备本地世界系绝对位置，单位为米。`yaw` 为绝对航向弧度，归一到 [−π, π]，从上方看逆时针为正。原地转向时 SDK 保持位置 |
| 观测和语义记忆 | `observer_pose_m` 和 `heading_rad` 在世界系下。`target_recalled.bearing_deg` 是世界系方位角，`photo_approach_candidate.bearing_deg` 是任务系方位角，事件的 `frame` 标明区别 |
| 相机与深度 | `box_1000` 为左上角起算的 [左、上、右、下]，横纵各归一化到 0–1000。`aligned_depth_mm` 是毫米网格，0 表示无效。`subject_depth_m` 为米，缺测时为 `null` |
| 时间 | `stamp_s` 与 `odom_stamp_s` 是传感器和里程计的源时间，单位为秒。`t` 为设备接收时间，不能用来匹配定位样本或改点 |

任务横向位移先按起点航向旋转，再加起点世界坐标。任务高度加起飞地面高程得到世界系 Z。航向由起点弧度加任务相对转角换算而来。发送到 OWL 前无需再做 NED 或 MAVROS 变换。AirSim 的 NED 轴向及偏航速率转换只在仿真适配器内执行。

启用 `flight_height_reference=vision` 时，原始 `state.position` 和 `capture_pose.position` 仍保留 PX4 读数。导航使用 `height_reference.ground_z_m + height_reference.height_m`。新机上 SDK 在有同一时刻、同一定位系的雷达高度时，额外返回 `capture_pose.navigation_z_m`。观测事件以 `vision_capture` 标识该数据。旧 SDK 或缺少插值时，静止观测通过稳定性检查后可使用 `vision_settled`。移动中缺少匹配高度的图像不能触发途中改点。未启用视觉测高时使用 `odometry`。
