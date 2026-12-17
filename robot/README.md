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

Demo 可设置 `ego.turn_settle_action` 为 `"warn"`，默认值为 `"abort"`。控制台停稳精度检查超时后，如果飞控和视觉定位在最近 0.5 秒内的位置变化均不超过 6 厘米，允许记录告警后继续转向。机上也会用独立位置记录复核超出精度阈值的速度读数，水平和垂直速度均须在 0.30 米/秒以内。定位过期、冻结或跳变、活动平移轨迹、避障、低电量、高度和 12 厘米漂移保护继续生效。`GET /state` 返回 `turn_settle_action`，控制台事件 `turn_settle_warning` 保存放行依据。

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

### 同时录制第一视角和屏幕

在 Windows 本机连接无人机并启动「机上 SDK」，看到实时画面后，打开任一页面顶部的「录制第一视角与屏幕」。两个页面共用一次录制，切换页面或刷新不会中断。录制用到 Pillow 和 OpenCV，若缺少依赖，在仓库根目录用启动控制台的 Python 运行 `python -m pip install ".[recording]"`。

- Agent 会话页录制当前查看的相机。集群页有多架无人机在线时，在开关旁选择一架。开始后设备固定，切换预览不会改变录制对象。
- 录屏包含开始时控制台所在显示器的完整画面，包括其他窗口和通知。两路视频均不含音频。顶部红色开关显示正在录制的设备和时长。
- 在任一页面关闭开关，等待保存提示。每次录制都会在仓库根目录的 `recordings/<时间戳>_<设备编号>/` 下生成 `fpv.mp4` 和 `screen.mp4`。整个目录已被 Git 忽略，视频只保存在本机。

结束时请先关闭录制开关。连续 5 秒收不到相机画面或本机服务正常退出时，控制台会停止并保存已有画面。收到最后一个控制页的关闭通知后，服务会预留 4 秒供刷新或跳转。如果浏览器异常退出，没有发出关闭通知，服务会在最后一次收到页面心跳 75 秒后停止录制。

### Agent 真机会话页

Agent 任务坐标、SDK 世界坐标、航向和高度字段的对应关系见[从相机观测到 OWL 航点](../docs/WRP_INDOOR.md#从相机观测到-owl-航点)。

在[集群控制台](http://127.0.0.1:8770/multi.html)的设备卡片上切换「本地视觉」和「云端视觉」。Agent 页会自动同步，各台设备可以使用不同的模式。默认 OWL 档案使用本地视觉。选择云端视觉后，找物和目标拍照的预检及执行会上传相机图像。

使用默认清单启动控制台时，两台 OWL 共用一条自动连接的 SSH 隧道。选择「云端视觉」后，设备卡片会显示连接状态。SSH 断开后控制台自动重试，本地视觉仍可用。关闭控制台只会停止它自己启动的隧道。详细配置见[视觉配置](../docs/WRP_INDOOR.md#web-控制台与-cli-的视觉配置)。

#### OWL-01 的双目测距

[OWL-01 档案](../examples/harness_owl01.json)将 `mission.photo_range_source` 设为 `auto`。本地和云端识别共用这个设置。机上 `sdk/deploy/owl/robot.json` 使用 `camera: gimbal`、`aligned_range: true`，将 [OWL-01 投影参数](deploy/owl/stereo_projection_owl01.json) 的 JSON 对象放进 `stereo_projection` 字段。保留原有设备专属配置。

`fixed_mount: true` 对应 OWL-01 用胶带固定的相机。SDK 禁用云台电机指令，使用两台相机之间的固定外参，机身俯仰不改变这组外参。2026-12-17 用地面画面的 12 个对应点修正了旋转，沿用之前拟合的相机中心位置。只适用于当前安装，尚未独立验证测距精度。胶带松动、重贴或更换设备后需重新核对外参。恢复可动云台需要对应的零位标定和 `max_abs_pitch_deg`，不能直接沿用固定外参。

SDK 在 64×36 网格内统计有效点中位数。时间差超过 55 ms、缺少深度内参或目标框内没有一致的深度时，自动模式可改用多帧视觉估距。若有明确距离要求且不允许回退，使用 `aligned_depth`。仅使用图像和位姿时选 `visual_estimate`。

在 `auto` 模式下，若双目深度不足且已安装 OpenCV（可用项目的 `recording` 依赖组安装），Agent 会在已确认的目标框内跟踪特征点，结合实际位移估距。缺少可靠特征时保留检测框估距。控制台显示测距来源、估计值和区间。整个区间都必须满足拍摄距离要求。估计值合格但区间跨越界限时，先在原位补测一次。视觉估距区间包含算法预留的误差，实际精度仍需用已知距离标定。

带指定文字的整牌拍摄会保留上下画面检查构图。文字首次核对失败时，模型会重读同一帧中更紧的裁剪区域，仍需读出指定文字。靠近后若目标未确认，先保持朝向再取一帧。再次失败且朝向误差大于 5° 时才尝试转向。转向和移动仍需通过原有的避障检查。

固定相机拍摄要求完整入画的目标时，若顶部或底部被截断，Agent 会在有雷达自由空间证据的路径中选择小幅升降、后退或两者结合，单次调高或调低最多 0.22 米。随后重新拍摄和验收。查看“固定相机调整构图”事件了解计划的动作，实际到达位置以航点记录为准。

Agent 调用链的“拍照距离核验”和“目标距离核验”显示测距来源和结果。展开相机观测可查看 `depth_status`、`depth_skew_ms`、`depth_valid_cells` 和 `subject_depth_m`。状态 `insufficient_target_support` 表示目标框内有效点太少或深度分散。测距用于目标观察和拍照验收，航段净空检查继续使用原有雷达地图。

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

OWL 全局建图在连续航行模式下，如果停稳后三次新扫描都找不到下一航点，仍有前沿，且通往上一视点的航段缺少雷达空闲观测，可尝试原路退一段再扫描。仅允许反向通过最近 12 秒内已验证并飞过的最后一段，要求两端匹配、累计航高切片覆盖中心和两侧、实时占据图净距足够、定位与规划器正常，电量高于返航阈值。回退后暂时避开原受阻点，直到访问新视点前不再回退探索。记录见 `survey_retreat_completed` 和 `survey_retreat_unavailable`。

OWL 全局建图返航时，先用实时雷达核对通往起飞点的直线通道。通道可用时按单段距离限制分段飞行，并在每段发出前复查。通道无法确认或途中失效时，沿已飞航迹回退。接近起点至两倍单段距离以内时，会重新检查直返通道。

机上日志 `survey_height_rejected` 记录被拒曲线首个不合格分段的高度极值和规划上下限，均相对任务原点。机上 SDK 确认初次规划因高度限制超时、尚未执行、规划器正常且实测位置仍在边界内时，报告 `survey_height_plan_rejected`。全局返航允许一次 `return_height_replan`，停稳并检查电量和通道后将至少 0.5 米的航段分为两段，每段独立预检和规划。旧版 SDK 只返回错误文字时不会触发分段重试。实测或控制越界仍按原流程处理。

新版 OWL EGO SDK 支持全局建图在飞行途中提前选择下一视点。实时雷达确认通道、机上确认轨迹接续安全后才切换。接续失败时继续当前航段。机上 `ego.transit_arrival_m` 和 `ego.transit_arrival_window_s` 可调整中间航点的完成半径和稳定窗口，默认分别为 0.12 米和 0.20 秒。任务档案的 `mission.exploration.continuous_transit` 可以覆盖建图的默认选择。普通精确航点的三维到位半径为 6 厘米。连续 0.5 秒内至少有 5 个不同时间戳的样本处于半径内，位置波动范围不超过 3 厘米，航向也要满足要求。判定通过后继续保持原目标。

已通过独立雷达测高校准的 OWL 可在机上 `deploy/owl/robot.json` 设置 `"flight_height_reference": "vision"`。起飞目标、超高保护、任务垂直边界和建图切片共同使用起飞前锁定的 FAST-LIO 高度。飞行中根据实际离地高度持续修正垂直偏差。一轮飞行内始终以起飞位置的地面为基准。省略该字段时沿用里程计高度。

雷达高度模式下，先用当前 PX4 与雷达的坐标差将地图高度转换为控制器高度，再在原有 ±0.18 米范围内补偿实际跟踪误差，避免坐标差耗尽控制补偿。起飞爬升参考值始终处于地图高度基准，快速上升时不增加正向误差补偿；接近悬停后的向上指令变化不超过 0.08 米/秒，并受起飞速度限制。实际高度超出目标 0.15 米仍触发降落。达到目标并稳定后才记录 PX4 与雷达的高度坐标偏置；导航检查该偏置相对起飞校准值的变化，保留原有 0.15 米变化限值。坐标转换不更新该校准值。未完成校准时沿用原有绝对差检查。返航路径、已验证通道、最低高度检查和航点距离统一使用雷达地图高度，避免把 PX4 坐标偏置加入返航目标。

SDK 日志的 `takeoff_height` 每 0.5 秒记录实测高度、目标高度、PX4 高度、实际控制指令、补偿量和最近上升进展。`no measured upward progress` 表示尚未进入目标高度允许区间，并且连续 10 秒没有新增至少 3 厘米的上升进展，并不表示起飞后完全没有离地。

机上配置 `"horizontal_velocity_compensation": true` 后，起飞、原地悬停和精确航点停稳阶段用 PX4 与 FAST-LIO 两路位移共同估计水平速度偏差。SDK 对齐两路时间戳，在 1.2 秒窗口内比较 PX4 速度积分与两路实测位移，取同向残差中较小的分量。`state.horizontal_compensation` 中的 `window_bias_xy_mps` 和 `window_velocity_xy_mps` 分别是限幅前的偏差估计和修正后的窗口平均速度。原始遥测、PX4 EKF 配置和运动轨迹保持不变。平移轨迹执行期间不加这项前馈，平移末端的补偿上限为 4 厘米/秒。

OWL-01 连续保持起飞位置时，速度偏差补偿与位置回正分别计算，原地转向沿用原锚点和滤波状态。

- 速度补偿只依据时间对齐后的速度残差。两路位移推算的平均速度均不超过 5 厘米/秒、相差不超过 3 厘米/秒，且扣除死区后的同向偏差持续超过 4 厘米/秒时，限额在 0.4 秒后升至 6 厘米/秒，0.9 秒后升至 8 厘米/秒。更大偏差可按扣除死区后的实测值补偿，最高 12 厘米/秒。回到原点或回正量减小不会触发降档。
- 位置回正要求两路相对各自起飞点的位移方向一致，取平均位移并保留 2 厘米死区。任一路接近原点或已在回正时减小该分量，最大 4 厘米/秒。
- 合成时保留速度补偿，按剩余限额缩放回正量，合成输出变化率仍限制为 4 厘米/秒²。`takeoff_xy` 日志分别记录速度补偿 `bias_mps`、回正请求 `return_mps`、分配后的回正量 `return_allocated_mps` 和最终输出 `output_mps`。

起飞时任一路水平偏移达到 12 厘米，立即请求 AUTO.LAND，跳过稳定等待和告警放行。越界后停止学习新补偿。只有定位连续有效且原补偿方向仍指向两路锚点时，才在 OFFBOARD 内短暂保留该输出。如果 0.25 秒后还未切换，则按原变化率衰减。退出 OFFBOARD、定位失效或坐标系变化时立即清零。触发距离见 `drift_trip_m`。进入 AUTO.LAND 后由飞控负责下降和着陆。

起飞水平稳定性通过机上配置 `takeoff_horizontal_stability_action` 控制，默认 `"abort"`。OWL-01 暂时设为 `"warn"`，高度稳定后即完成起飞。水平偏移或波动未达稳定判据时仅记录 WARNING，并在结果中返回 `xy_warning`、`xy_stability_action`、`xy_stability_ready` 和实测距离，不再因此等待或中止。该设置保留两路原始锚点、速度补偿及遥测有效性检查。任一路偏移达到 12 厘米的起飞降落保护继续生效，原地转向仍在 8 厘米暂停、5 厘米恢复，并保留 12 厘米中止阈值。

恢复 `"abort"` 后，两路水平偏移都需在 6 厘米内且连续 1 秒波动不超过 3 厘米。5 秒内未稳定则请求自动降落。临时开关 `TAKEOFF_XY_WARN_RECOVERED` 允许在较严格的近期恢复条件满足时仅警告放行。

雷达高度模式下，位置控制优先在相同时间段比较 PX4 平均垂速与 FAST-LIO 高度变化率。时间窗口不完整时使用慢滤波。稳定悬停时，只有高度持续偏离目标且新补偿方向能抵消偏移，才加快滤波响应。补偿限制在 ±0.25 米/秒，变化率不超过 0.25 米/秒²，离地 0.1–0.3 米渐入。直接速度控制或数据失效时清零。`height_velocity` 日志记录原始速度、时间对齐状态、残差和实际前馈。该机制只修正控制指令，PX4 原始垂速保持不变。

同一模式下，注册扫描与自由空间射线的起点使用扫描时间匹配的 FAST-LIO 高度，保留原有水平位置和雷达安装偏移。没有同帧、同 epoch 且间隔不超过 0.12 秒的高度样本时，地图扫描返回 stale，不退回 PX4 高度。原始遥测和其他传感器的 observation_pose 不变。

EGO 重规划未通过连续性检查时，拒绝新轨迹并继续验证、执行已接受的轨迹；显式停止轨迹仍中止，旧轨迹到期且未达到目标仍按原超时失败。`handover_rejected` 记录被拒绝的轨迹编号与时间，不放宽连续性或通道阈值。

机上配置 `ego.global_height_difference_action` 默认是 `"abort"`。设为 `"record"` 后，仅全局建图使用的无水平边界航段允许在高度源分歧时继续。PX4 与 FAST-LIO 高度差相对起飞校准值的偏离超过 15 厘米时，SDK 暂停附加高度修正，冻结积分并清空垂速偏置。该状态延续到航段间悬停，偏离回到 10 厘米以内才恢复。坐标基准转换、最低高度、航高越界、定位失效与避障检查仍然生效。可查看 `navigation_height` 日志和 `state.navigation.height_difference.correction_suspended`。

全局建图的垂速补偿只使用位置指令和规划垂速留下的航高余量，按 OWL-01 的 `MPC_Z_P=1.0` 计算，偏置再大也不能扩大范围。该限制仅作用于附加补偿，不保证实际飞行高度。SDK 不写飞控参数。下视测距融合的变更与回退见 [OWL-01 高度融合](deploy/owl/README.md#owl-01-室内高度融合px4-1153待地面验证)。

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
