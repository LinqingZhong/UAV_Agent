# OWL mini3L 无人机 SDK — 部署与接口说明

SDK 跑在**机上**（`visbot@192.168.2.20`），把无人机包成三样东西：Python 门面 `OwlRobot`、HTTP 服务、网页控制台。
两种控制接口都提供：**waypoint（位置）控制** `goto / move_by / set_goal`，和**速度控制** `set_velocity / stop_velocity`。

## 1. 控制链（默认 `backend="native"`，参考 TJK-UAV owl_ego）


```

```
                 ┌─ 20 Hz setpoint 流 ─────────────────────────────┐
                 │ /mavros/setpoint_raw/local (PositionTarget, map) │
OwlRobot ──► NativeControl ──► /mavros/set_mode(OFFBOARD) ──► PX4 ──► 电机
                 └─ /mavros/cmd/arming ────────────────────────────┘
```

起飞序列（TJK `software_takeoff.py` 的顺序）：setpoint 流持续 ≥1.2 s → `set_mode(OFFBOARD)` → `arm` → 参考高度以 0.3 m/s 爬升、
领先测量高度 ≤0.2 m → 到达。10 s 内测量 z 没涨 3 cm → 悬停并报错。降落一律 `set_mode(AUTO.LAND)`，飞控自己负责接地。
所有运动只是移动**参考点**（限速滑向目标），PX4 位置环负责实际飞行；参考点始终 = 无人机"应该在哪"，所以任何中断后它就悬停在那。

`native` 和 `ego_planner` 可在 `robot.json` 中设置 `takeoff_speed_mps`（默认 `0.3`）和
`takeoff_lead_m`（默认 `0.2`）。参数只允许有限正数且不超过默认值，用于减缓起飞参考的推进；
例如 `0.15` 和 `0.08`。它们约束的是参考轨迹，不保证实际机体速度；原有进度检查、定位检查、
稳定确认、单次起飞超时和超高自动降落保护均保留。`captain` 不支持自定义这两个参数。

**为什么不用 Captain 的 cmd id**（2026-12-03 真机排查）：机上 `libcaptain_plugin.so` 注册的是内建 `TakeOffTask`（cmd 20），
而源码树/文档是 Ext 版（cmd 132）；Captain 切 OFFBOARD 后 10 ms 就 arm，没有自己的 setpoint 流；mavros_controller 只在 POSCTL 才发流。
这些都不是接口契约，是构建/配置的偶然，所以 SDK 不再依赖。`backend="captain"` 仍可用（走 `/control` + `/move_base_simple/goal`，
起飞前自动切 POSCTL），给需要 ego-planner 避障的场景。

**与厂商节点的冲突**：Captain 和 mavros_controller 也会发 `/mavros/setpoint_raw/local`。native 后端启动时扫描发布者，
发现冲突则**拒绝起飞**（`/health` 里 `conflicts` 可见）。要彻底接管，`robot.json` 里 `"stop_vendors": true`：SDK 在**地面、未解锁**时
停掉 `/captain` 和 `/mavros_controller`（TJK `prepare.py` 的做法），MAVROS / 定位 / 相机不动。

| 我们发的 | 类型 | 说明 |
|---|---|---|
| `/mavros/setpoint_raw/local` | `mavros_msgs/PositionTarget` | 20 Hz。位置模式：`type_mask=IGNORE_YAW_RATE`；速度模式：忽略 P + 加速度，带 `velocity` |
| `/mavros/set_mode` | `mavros_msgs/SetMode` | 起飞 `OFFBOARD`、降落 `AUTO.LAND`、拒绝后回 `POSCTL` |
| `/mavros/cmd/arming` | `mavros_msgs/CommandBool` | 起飞解锁 |
| `/gimbal_controller/control` | `gimbal_controller/angle` | Native / EGO 在支持绝对控制的机型上发送目标俯仰角（度） |
| `/gimbal_controller/imu` | `sensor_msgs/Imu` | OWL 只发布绕 Y 轴的旋转。使用完整转角，能区分 68° 与 112° |
| `/captain/delta_pitch` | `std_msgs/Float32` | Captain 或仅支持增量的旧机型使用开环弧度增量（初始 20°，范围 [-20°, 90°]） |

坐标系：odom 在厂商 **world** 系，PX4 要 mavros **map** 系 = world 绕 z 转 +90°（`(x,y,z)→(-y,x,z)`，yaw `+3π/2`），与 mavros_controller 的 `world2Map` 一致。

| 我们订阅的 | 类型 | 用途 |
|---|---|---|
| `/mavros/local_position/odom` | `nav_msgs/Odometry` | 位置/速度/yaw，厂商 **world** 坐标系，z 向上，原点=VIO 初始化点=起飞点 |
| `/mavros/state` | `mavros_msgs/State` | mode / armed |
| `/mavros/extended_state` | `mavros_msgs/ExtendedState` | PX4 land detector：`landed_state` 1 地面 / 2 空中，是否在空中以此为准 |
| `/mavros/battery` | `sensor_msgs/BatteryState` | 电量百分比、电压 |
| `/mavros/rc/in` | `mavros_msgs/RCIn` | 遥控器在线 |
| `/visbot_media_g/gimbal_camera/image_raw` | `sensor_msgs/Image` | 云台相机（1080p） |
| `/stereo_cam/left/image_raw`, `/stereo_cam/depth` | `sensor_msgs/Image` | 双目 + 深度（`camera='stereo'` 时） |

单位：米、弧度。偏航右手系（z 向上），正 = 逆时针（左转）。

### OWL-01 室内高度融合（PX4 1.15.3，待地面验证）

第 613 架次使用下视测距作高度基准并持续融合测距。针对平整室内场地和持续有效的 FAST-LIO 高度输入，
[高度参数文件](owl01-vision-height.params) 将 `EKF2_HGT_REF` 从 2 切至 3，将 `EKF2_RNG_CTRL` 从 2 切至 0。
这样下视测距不再参与 EKF 高度融合。保留气压辅助、地形估计配置和外部位置输入，不开启外部速度融合。
这是整架飞机的参数，影响起飞、悬停和自动降落。SDK 部署和启动均不会自动导入。

1. 先排除撞击损伤。拆桨、地面锁桨、停止任务后备份本机完整参数。核对机型和固件，确认系统 ID 和组件 ID 均为 1，
   且 `EKF2_EV_CTRL=11`、`EKF2_BARO_CTRL=1`、`MPC_Z_P=1.0`。确认外部高度有连续时间戳、
   方向和尺度正确，且估计器实际在融合外部高度。任一项不符时不套用本文件。
2. 在地面站检查仅有上述两个参数发生变化，维护状态下导入并重启飞控。重新读取参数，确认
   `estimator_status_flags` 中 `cs_ev_hgt=1`、`cs_rng_hgt=0`、`cs_baro_hgt=1`，本地高度有效。
   机身固定时改变下视测距目标，核对测距读数变化而融合高度无同步跳变。拆桨抬升时核对两路高度增量与方向。
   地面验证不能替代闭环飞行验收。若验证失败，停止使用并恢复本机备份，重启复核。
3. [第 613 架次回退文件](owl01-height-flight613.params) 仅在备份中两项均为 2 时适用。回退会重新启用测距融合。

参数含义见 [PX4 1.15 参数表](https://docs.px4.io/v1.15/en/advanced_config/parameter_reference#EKF2_HGT_REF)
和 [EKF 测距融合说明](https://docs.px4.io/v1.15/en/advanced_config/tuning_the_ecl_ekf#range-height-fusion)。

### 可选的 FAST-LIO 外部速度输入

**试验补丁，尚未通过实机悬停稳定性验收。** 2026-12-10 的锁桨抬升验证了垂直速度方向和幅度，
但后续悬停出现横向晃动，机上已回退该试验。`EKF2_EV_CTRL` 的速度开关同时作用于三个方向，
不能用单轴抬升结果代替横向速度、时延、协方差和姿态稳定性验收。以下是试验接入方法，不是默认部署方案。

`fast_lio_external_odometry.patch` 和 `fast_lio_external_odometry.hpp` 补齐厂商 FAST-LIO 的
`nav_msgs/Odometry` 输出；`mavros_external_odometry.patch` 为 MAVROS 增加对应启动参数。
两边的 `external_odometry` 默认均为 `false`，保留旧的位姿输入。仅在地面、锁桨、SDK 任务停止时切换。

启用时将头文件复制到 FAST-LIO 的 `include/`，分别在 FAST-LIO 和 MAVROS 包目录应用补丁并重新编译
FAST-LIO。先只启动 `mapping_mid360.launch external_odometry:=true`，验证 `/fast_lio/odometry` 的
速度、时间戳和协方差，再启动 `px4_visquad.launch external_odometry:=true`。后者将外部里程计接入
MAVROS 的 `odometry/out` 订阅，同时将其旧位姿订阅移到未使用的话题，避免向 PX4 重复输入同一份位置。
`/mavros/vision_pose/pose` 仍供 SDK 和其他原有消费者读取。

位置采用 FAST-LIO 的 IMU 状态位置，已经包含现有雷达—IMU 外参处理；不要再叠加雷达安装高度。
速度采用滤波器状态中的速度并旋转到 `base_link`，时间戳沿用雷达帧结束时间；位置、姿态和速度协方差
随坐标一起转换，并在发布前填入消息。使用本机 MAVROS 的静态 TF 保留厂商 `world → map → map_ned`
及 `base_link → base_link_frd` 转换。补丁不新增动态 TF 发布者。

地面验收需确认速度方向与位姿变化一致、静止时速度接近零、数据持续更新，并确认飞控实际收到有效速度。
`EKF2_EV_CTRL=11` 是水平位置、高度和航向融合，**不含速度**；`15` 才增加速度融合。
只有输入链路通过验收后才单独测试这一参数，不能用参数开关代替缺失的速度数据。
保留每台设备原参数、源码、二进制和启动文件备份；回退时恢复原参数并让两边启动参数同时回到 `false`。

转换数学测试可在有 Eigen 的 Linux 环境运行：

```bash
g++ -std=c++14 -O1 -I/usr/include/eigen3 tools/test_external_odometry.cpp -o /tmp/test_external_odometry
/tmp/test_external_odometry

## 2. 本机体验（无无人机）

```powershell
cd D:\UAV_agent\robot
$env:PYTHONPATH='D:\UAV_agent\robot'
$env:PYTHONIOENCODING='utf-8'
conda activate uav_agent
python -m robot_sdk.sim.run_sim --port 8801 --token sim      # 假无人机 + 真 server
# 浏览器打开 http://127.0.0.1:8801/#token=sim
python -m unittest tests.test_sdk                              # 25 个测试
```

假无人机（`robot_sdk/sim/fake_drone.py`）是运动学替身：对 132/135/100/21 的反应与 Captain 一致，
以 1 m/s 飞向最新 goal，发合成相机画面。它验证的是 SDK/HTTP/网页这条链，**不是**飞行动力学。

## 3. 真机部署

机上 ROS 环境：`/opt/ros/noetic`，`~/ros_ws -> /opt/appNormalfs/ros_ws`（`controller_msgs` 在 devel 里）。
厂商栈由 `/opt/appNormalfs/sbin/visquad.sh` 拉起（进程属主 root、不在 PATH；Captain、mavros_controller、gimbal、相机、VIO）。

```powershell
# 本机（需连无人机 AP；AP 无外网，切过去会断网约 10 s）。~/.ssh/config 里别名 mty = visbot@192.168.2.20
cd D:\UAV_agent\robot
bash deploy/owl/deploy.sh mty                # 拷贝到 ~/uav_agent/{sdk,tests}，并装 ~/uav_agent/uav.sh（免 sudo 启停）
bash deploy/owl/deploy.sh mty --install      # 拷贝 + 机上 sudo 安装 systemd 服务（开机自启，可选）
```

机上目录：`~/uav_agent/` 是这个机器人的项目目录，`sdk/` = 本仓库 `robot/` 整体，`tests/` = `robot/flight_tests/`（真机测试脚本），`logs/` = 服务日志；以后要传的文件都放这里。

开机自启（可选）：`install_on_drone.sh`（机上 `sudo bash ~/uav_agent/sdk/deploy/owl/install_on_drone.sh`）会：
检查 python3 依赖 → 安装 `/etc/systemd/system/uav_agent.service` → 首次生成 `/etc/uav_agent.env`
（`OWL_TOKEN=...`，≥16 字符）→ `systemctl enable --now uav_agent`。
Captain 晚于服务启动也没关系：`/control` 没订阅者时服务退出，systemd 每 5 s 重启直到 Captain 在线。

```bash
# 机上查看
systemctl status uav_agent
journalctl -u uav_agent -f
rostopic echo /control -n 1        # 核对 cmd 值（见 §8）
```

**默认方式：机上免 sudo 一键启停 `~/uav_agent/uav.sh`**（`deploy.sh` 会装到 `~/uav_agent/`；不碰厂商栈）：

```bash
~/uav_agent/uav.sh start      # nohup 跑 deploy/owl/run_service.sh（与 systemd 同一套环境），token 读 ~/uav_agent/token，日志 ~/uav_agent/logs/server.log；就绪后打印控制台地址
~/uav_agent/uav.sh status     # 进程 + /health
~/uav_agent/uav.sh log -f
~/uav_agent/uav.sh stop       # SIGTERM，5 s 不退再 SIGKILL
```

厂商栈（mavros / Captain）没起时 `start` 会在 15 s 内报 `service exited during startup` 并附日志尾部——先起 `/opt/appNormalfs/sbin/visquad.sh`。
systemd 与 `uav.sh` 二选一，别同时用（systemd 会把被 `uav.sh stop` 结束的进程 5 s 内拉起来）。

配置 `deploy/owl/robot.json`：`drone_id`、`camera`、`hover_height_m`、电量门槛、`server{host,port,token}`、
`teleop{rate_hz,speed_mps,yaw_rate_dps,max_lead_m,max_height_m,min_height_m,max_radius_m,deadman_s}`。
`token` 写 `"env:OWL_TOKEN"` 从环境变量读。**没 token 时服务拒绝启动**（飞行控制走 HTTP），台架调试可加 `--insecure`。

同一款多台：每台一份目录 + 自己的 `robot.json`（不同 `drone_id`、端口、token），各跑一个进程。

## 4. 网页控制台 `GET /`

`http://192.168.2.20:8801/#token=<OWL_TOKEN>`（token 存浏览器 localStorage，也可右上角输入）。

| 按键 | 动作（机体坐标） |
|---|---|
| W / S | 前进 / 后退 |
| A / D | 左平移 / 右平移 |
| Q / E | 左转 / 右转（45°/s） |
| R / F | 上升 / 下降 |
| 方向键 | 等同 W A S D |
| 空格 | 悬停：停止一切运动（STOP_TASK） |

**按住 = 持续运动，松开 = 立即悬停。** 页面按住期间以 10 Hz 发按键心跳；机上 0.5 s 收不到心跳（页面关了、
Wi-Fi 断了、切后台）自动悬停。目标点始终限制在飞机前方 0.5 m 内、高度 [0.3, 3.0] m、离原点 10 m 内。
按钮：起飞 1.0 m、悬停/停止、**平稳降落**、直接降落、返回原点、云台 ±10°。

## 5. HTTP API

| 方法 路径 | 说明 |
|---|---|
| `GET /health` | ok, kind, captain, mode, armed, airborne, landed_state, localisation_ok, position_ok, jump_recent, battery_* |
| `GET /state` | 完整遥测 + goal + gimbal + teleop 状态 |
| `GET /camera?depth=0\|1` | image/jpeg；元数据在 `X-Image-Meta` 头（深度图 base64 .npy） |
| `POST /teleop {"keys":["w","d"]}` | 键盘控制心跳；`[]` = 悬停。≥5 Hz |
| `POST /command {"op","params","wait"}` | `wait=false` 返回 job(202)；`wait=true` 阻塞到完成（出错 409，超时仍运行 408） |
| `GET /jobs/<id>?wait=s` | job 状态/结果 |
| `POST /goal {x,y,z,yaw}` | 一次性 goal，非阻塞 |
| `POST /goal/stop` | 悬停（= STOP_TASK） |
| `POST /velocity {vx,vy,vz,yaw_rate,frame,timeout_s}` | **速度控制**，非阻塞：以该速度持续飞直到 `/goal/stop` 或 `timeout_s`（deadman）；`frame` = `body`（vx 前 / vy 左）或 `world` |
| `GET /velocity` | 速度模式状态 `{active, v, yaw_rate, timeout_left_s}` |

`op`：`takeoff{height_m}` · `hover` · `land` · **`land_smooth{descend_to_m=0.4}`**（位置控制匀速降到 0.4 m 再 AUTO.LAND，低电量/定位丢失时直接 AUTO.LAND）·
`goto{x,y,z,yaw}` · `rotate{dyaw}` · `set_yaw{yaw}` · `move_by{dx,dy,dz,frame}` · **`velocity{vx,vy,vz,yaw_rate,frame,timeout_s}`** · `set_gimbal{pitch}` · `return_home`。
同一时间只允许一个阻塞运动；`hover`/`land` 永远允许并会先停掉键盘控制。
鉴权：`Authorization: Bearer <token>`（`GET /` 除外）。

## 6. Python 用法

机上直接 import（绕过 HTTP）：

```python
from robot_sdk.owl import OwlRobot
robot = OwlRobot(drone_id=0, camera='gimbal').start()      # rospy 只在 start() 里 import
print(robot.state())                                       # position / yaw / battery / mode / armed ...
rgb, depth, meta = robot.camera()                          # uint8 RGB (H,W,3)
robot.takeoff(1.2); robot.goto(3.0, 2.0); robot.set_gimbal(0.5)
robot.land_smooth()                                        # 平稳降落

# waypoint 控制
robot.goto(3.0, 2.0, 1.5, yaw=math.pi/2)                  # 阻塞到到达（0.3 m / 5°）
robot.move_by(1.0, 0.0)                                   # 机体坐标：前进 1 m
robot.set_goal(4.0, 0.0, 1.0, yaw=0.0)                    # 非阻塞，参考点限速滑过去（reactive 循环用）

# 速度控制
robot.set_velocity(0.8, 0.0, 0.0, timeout_s=2.0)          # 机体坐标：以 0.8 m/s 前飞 2 s，然后自动悬停
robot.set_velocity(0.0, 0.5, yaw_rate=math.radians(30))   # 世界坐标：向 +y 0.5 m/s，同时左转 30°/s
robot.velocity_status(); robot.stop_velocity()            # {active, v, ...}; 停 = 悬停
```

任意机器（无人机 Wi-Fi 内）用客户端：

```python
from robot_sdk.client import RobotClient
owl = RobotClient('192.168.2.20', 8801, token=os.environ['OWL_TOKEN'])
owl.health(); owl.state()
owl.takeoff(1.0); owl.goto(3, 2); owl.teleop(['w']); owl.teleop([]); owl.land_smooth()
owl.velocity(0.8, 0, 0, timeout_s=2); owl.velocity_status(); owl.stop_goal()   # 速度控制
```

## 7. SDK 里的安全约束

- **起飞**：setpoint 流 ≥1.2 s 后才请求 OFFBOARD；arm 被拒 → 回 POSCTL 并报错；10 s 内测量高度没涨 3 cm → 悬停报错。有其他 setpoint 发布者 → 拒绝起飞。
- **速度控制**：|v| 夹到 `max_vel_mps`；参考点实时跟随测量位置，所以停止/超时/丢定位都是在**当前实际位置**悬停；低于 `ground_z + 0.3 m` 不再下行，到 0.25 m 自动退出速度模式。
- **降落永远不被拒绝**：定位发散、低电量、速度模式中，`land*()` 都直接 AUTO.LAND。
- 起飞电量 ≥ 30%，飞行 ≥ 20%（可配）；**定位可用**（`localisation_ok`）才允许运动，它 = odom 新鲜（< 0.5 s）**且**位置在 ±30 m 世界范围内（`max_position_m`，可配）**且**最近 2 s 没有跳变；`goto` 必须已解锁且在 OFFBOARD/POSCTL。
- 为什么不只看新鲜度：台架上飞机没动，odom z 50 分钟漂了 1.7 m；后来估计值直接跑到 -1e6 的饱和值，**仍然以全速率发布**。所以按 TJK-UAV `owl_nav_v22` 的规则：相邻两帧位置跳 > 0.5 m + 2 m/s·dt 或偏航跳 > 45° → 记一次跳变，2 s 内定位不可用；|pos| > 30 m → 视为发散。
- 运动中丢定位（跳变/发散）→ 立刻 `STOP_TASK` 悬停并报 `SafetyError`，**降落除外**：`land_smooth` 遇到定位问题直接 AUTO.LAND，起飞后发生过跳变也一样（地面参考已不可信，飞控自己降）。
- 起飞看门狗：10 s 内测量 z 没涨 3 cm → `STOP_TASK` 并报错（估计看不到上升的起飞不能继续）。
- 是否在空中以 PX4 land detector（`/mavros/extended_state` `landed_state`）为准，不看 z；消息 2 s 没来才退回 z/解锁判断。
- goal 坐标超过世界范围直接拒绝，不发。
- `goto` 超时自动 STOP_TASK 悬停再报错；`land` 超时仍解锁 → 报错而不是静默。
- goal 不带 yaw 时保持当前朝向（厂商任务会飞 goal 的朝向，单位四元数会把机头转到 0°）。
- 云台目标范围为 −20° 到 90°。Native / EGO 使用绝对控制时，`set_gimbal` 传入弧度，2 秒内最多发送 3 次，要求命令后的新鲜反馈与目标相差不超过 2°。SDK 尚未发过绝对指令时 `commanded_pitch` 为空。
- 用 `/state` 中的 `gimbal.measured_pitch`（弧度）查看最后实测角，并同时检查 `feedback_fresh` 和 `fault`。反馈失效、超过指令范围及到位容差、指令超时未到位时，`gimbal_pitch` 为空。故障时带 `X-Agent-Run` 的云台取图会报错，普通预览保留原图。相机元数据中的云台状态在读取画面时采样。
- 地面锁桨时若云台上电即垂下，先保存本次启动日志和原图。回零无响应时停止重复动作，记录厂商日志首个俯仰角、机身姿态及串口收发计数。参见 [OWL-01 云台排查记录](../../../docs/OWL01_GIMBAL_20261215.md)。

## 8. 明天真机联调清单（今天只做了本机测试）

1. **只读**：`deploy.sh` 推上去后先跑 `bash ~/uav_agent/tests/read_only_check.sh`（等价于 `cd ~/uav_agent/sdk && python3 -c "from robot_sdk.owl import OwlRobot; r=OwlRobot().start(); print(r.health()); print(r.state()); print(r.camera()[0].shape)"`）—— 看电量/odom/遥控器/Captain 在线/取图，不起飞。
2. **核对 cmd 值**：机上跑厂商 `~/ros_ws/src/captain/cmd/cmd.sh ext_takeoff` 时另开终端 `rostopic echo /control -n 1`，确认是 132；再确认 `stoptask`=100、`landing`=21 与机上版本一致。
3. **核对悬停高度**：Captain 参数 `hoverHeight_` 是否 1.0 m，不对就改 `robot.json`。
4. **起飞 + 悬停**：网页"起飞 1.0 m"→ 看是否 OFFBOARD/解锁/升到 1 m 并稳住 → 空格悬停。
5. **键盘**：按住 W 1 s 看是否前进约 1 m、松开即停；A/D、R/F、Q/E 各试一次。
6. **平稳降落**：观察先匀速降再 AUTO.LAND，着地后 disarm、回 POSCTL。
7. 遥控器全程在手，随时可切 POSCTL 接管；分步脚本 `ssh -t … 'bash ~/uav_agent/tests/flight_test.sh <step>'`
   （遥控器在线直接飞；没开遥控器则在终端按 Enter 确认后才飞，`FLIGHT_CONFIRM=YES` 是它的非交互等价物）；
   服务日志 `journalctl -u uav_agent -f`（或 `~/uav_agent/logs/server.log`）。
- **z 会漂**：台架上飞机没动，odom z 50 分钟从 -0.08 漂到 +1.68 m（`loc_ok` 只看消息新鲜度，看不出来）。
  SDK 里所有"离地高度"都相对**起飞时的地面参考**（`Control.ground_z`）：`land_smooth` 降到地面 + 0.4 m 再 AUTO.LAND，
  键盘 R/F 的上下限是地面 + [0.3, 3.0] m；`/state` 里有 `ground_z`，遥测行里的 `agl` 是离地高度。
