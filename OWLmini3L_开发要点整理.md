# OWLmini3L（猫头鹰）无人机开发平台 — 开发要点整理

> 来源：《AI视觉无人机蜂群开发平台用户手册 v1.1》（北京威斯博 & 中航恒拓，2025-02-20，共 56 页）
> 整理日期：2026-12-02
> 适用对象：需要在 OWLmini3L 上做二次开发（定位/避障/集群/视觉）的开发者

---

## 0. 平台一句话概览

| 项 | 内容 |
|---|---|
| 机型 | OWLmini3L，200 mm 轴距，起飞重量约 866 g，悬停续航 21 min，抗风 4 级 |
| 机载电脑 | Khadas Edge2（8 核 CPU + 6 TOPS NPU），Ubuntu 20.04 + ROS Noetic |
| 飞控 | EnzoPro 第四代，PX4 1.14 定制版（关闭 GPS/罗盘，EKF 融合 Vision） |
| 定位 | LIO（FAST_LIO2 + Livox MID360）/ VIO（VINS-Fusion + 双目 OV7251）/ 动捕（VRPN） |
| 避障规划 | EGO-Planner（ZJU-FAST-Lab 开源版适配） |
| 任务调度 | Captain（自研，Mission/Task/Trajectory 架构） |
| 遥控器 | 富斯 i6X，8 通道 |

---

## 1. 连接无人机

### 1.1 Wi-Fi（机载 AP）

| 项 | 值 |
|---|---|
| SSID | `owl3_ap-[uuid]` |
| 密码 | `12345678` |
| 频段 | 5 GHz（PC 网卡必须支持 5G） |
| 就绪时间 | 机载电脑启动后约 30 s |
| AP 配置文件 | `/config/etc/wifi_cfg.sh`（可改 AP 的 IP、密码） |
| 自启动服务 | `Wifiap`（systemd） |

### 1.2 SSH 登录机载电脑

```bash
ssh visbot@192.168.2.20
# 密码：visbot
```

| 项 | 值 |
|---|---|
| 用户名 | `visbot` |
| 密码 | `visbot` |
| IP | `192.168.2.20`（AP 网段固定） |
| 端口 | 22（默认，手册未特别指定） |
| 家目录 | `/home/visbot` |
| 关机 | `sudo shutdown -h 0`（长按电源键亦可，机载电脑收到命令自动关机） |

### 1.3 scp 文件传输

```bash
# PC 文件 → 机载电脑 /home/visbot
scp file visbot@192.168.2.20:~/

# PC 目录 → 机载电脑 /home/visbot
scp -r dir visbot@192.168.2.20:~/

# 机载电脑文件 → PC 当前目录
scp visbot@192.168.2.20:~/file .
```

> 手册 4.1.2 第二条命令排版有误（与第一条相同），上面已按语义改写。

### 1.4 远程 ROS 调试（PC 作为 ROS 从机）

机载电脑上的 ROS 是 MASTER，PC 端设置后即可远程调 topic：

```bash
export ROS_IP=192.168.2.xx                       # PC 在 owl3_ap 网络里的地址
export ROS_MASTER_URI=http://192.168.2.20:11311

rosnode list                                    # 测试连接
rosrun rviz rviz                                # 图形化查看
rostopic echo /mavros/vision_pose/pose          # 监听定位输出
```

### 1.5 其他连接方式

| 用途 | 方式 | 地址/配置 |
|---|---|---|
| QGroundControl 地面站 | UDP 无线连接 | QGC → Application Settings → 添加 UDP 连接 |
| 云台相机图传 | RTSP | `rtsp://192.168.2.20:8554//live/0`（1080P30，H265，4 Mbps） |
| 飞控调参 | Micro-USB 直连飞控 | **机载电脑与飞控通信时 USB 无法连地面站**，需断电状态下接 |

---

## 2. 机载电脑：账户与自启动

| 项 | 值 |
|---|---|
| 登录 | `visbot` / `visbot` |
| 自启动机制 | systemd service（按 Ubuntu systemd 管理方法添加） |
| 已有服务 `Wifiap` | 启动无线 AP；配置 `/config/etc/wifi_cfg.sh` |
| 已有服务 `Visquad` | 启动定位/避障算法栈；脚本 `/home/visbot/bin/visquad.sh` |

### 2.1 定位模式切换（visquad.sh 软链接）

`~/bin/visquad.sh` 是一个软链接，指向哪个脚本就用哪种定位模式：

| 脚本 | 定位 | 避障 | 备注 |
|---|---|---|---|
| `visquad.sh.lidar` | LiDAR（FAST_LIO2） | LiDAR 点云 | **出厂缺省** |
| `visquad.sh.itof` | 双目（VINS-Fusion） | ITOF 深度 | |
| `visquad.sh.stereo` | 双目（VINS-Fusion） | 双目深度 | |
| `visquad.sh.mcapture` | 动捕（VRPN） | ITOF 深度 | |

---

## 3. 无人机内代码位置

### 3.1 ROS 工作空间总览

```
/home/visbot/ros_ws/
├── src/              # 开源部分：代码 + 配置都在这里
└── install/share/    # 闭源部分：只提供配置
```

手册 6.1 原话：大部分模块开源，代码和配置在 `src` 子目录；另一部分闭源，配置在 `install/share` 子目录。

### 3.2 各模块路径表

| 模块 | 类型 | 启动文件（launch） | 配置文件 | 主要作用 |
|---|---|---|---|---|
| `visbot_itof` | 闭源 | `ros_ws/install/share/visbot_itof/launch/visbot_itof.launch` | `ros_ws/install/share/visbot_itof/config/config_fiel.yaml` | MIPI ITOF 深度传感器驱动 |
| `stereo_cam` | 闭源 | `launch/stereo_cam.launch` | `config/stereo_param.yaml` | USB3.0 双目驱动，输出图像/视差/深度/点云 |
| `livox_lidar` | 开源（livox_ros_driver2） | `ros_ws/src/livox_ros_driver2/launch_ROS1/rviz_MID360.launch` | `ros_ws/src/livox_ros_driver2/config/MID360_config.json` | MID360 激光雷达驱动 |
| `mavros` | 开源改（基于 1.5.0） | — | — | PX4 ↔ ROS 桥，改了坐标系与静态 TF |
| VINS-Fusion（VIO） | 开源改 | — | `config/stereo/*.yaml` | 双目 + IMU 视觉惯性定位 |
| FAST_LIO2（LIO） | 开源改 | — | `config/mid360/*.yaml` | LiDAR + IMU 激光惯性定位 |
| `vrpn_client_ros`（动捕） | 开源改 | — | — | VRPN 协议 → ROS |
| `Gimbal_controller` | 闭源 | — | — | 云台 Pitch 控制 |
| `Visbot_Media` | 闭源 | `visbot_media/launch/visbot_media_g_4k.launch` | 同 launch 内 | 云台相机编码、RTSP 推流 |
| `ros_tracker` | 闭源 | — | — | 视觉跟踪（yolov8 示例在 `~/edge2-npu/`） |
| `ego-planner` | 开源改 | — | — | 避障路径规划（ZJU-FAST-Lab 适配） |
| `mavros_controller` | OWL 改写 | — | — | 把规划轨迹转成 setpoint 喂给 PX4 |
| `Captain` | 自研 | captain 启动文件 | 启动文件内（goal_dist、waypoint_num） | 任务调度与飞行管理 |
| `captain-plugin` | 插件示例 | `src/captain-plugin` | — | 外部插件示例程序 |

> 标定工具：LiDAR-IMU 外参标定在 `~/lidar_cali/`（含 `readme.txt`）。
> `mavros_controller` 位于 `ros_ws/src/` 下的 ego-planner 相关包内，手册未给精确路径，登录后 `find ~/ros_ws/src -name mavros_controller` 可定位。

---

## 4. 飞控（PX4）配置

### 4.1 硬件与固件

| 项 | 值 |
|---|---|
| 飞控 | EnzoPro 第四代，支持 PX4 全部功能 |
| 固件 | PX4 1.14 + OWL 定制修改 |
| 刷固件 | 通过 QGroundControl 直接下载/更新 |
| 对外接口 | SBUS（遥控器接收机）、UART（MAVLink ↔ 机载电脑） |

### 4.2 关键参数（EKF 融合 Vision）

| 参数 | 值 | 说明 |
|---|---|---|
| GPS | disable | QGC 里关闭 |
| Compass | disable | QGC 里关闭 |
| `EKF2_EV_CTRL` | `11` | 融合外部视觉 |
| `EKF2_HGT_REF` | `vision` | 高度基准用视觉 |
| `EKF2_EV_DELAY` | `0` ms | 视觉数据延迟 |

其他如最大速度等参数可在 QGC 里查看 PX4 参数。

### 4.3 遥控器通道分配（富斯 i6X）

| 开关/通道 | 作用 |
|---|---|
| 左摇杆 | 油门（ALTCTL/POSCTL 下：低于 50% 下降、等于 50% 定高、高于 50% 上升） |
| `SWA` | **急停上锁**（拨动即停桨） |
| `SWB`（CH7） | OFFBOARD 模式下触发 EGO-Planner demo（`mavros_controller` 检测） |
| `SWC`（三段） | 飞行模式切换（见下表） |
| CH5 | Captain 用：飞控状态控制（GUIDED / POS_HOLD） |
| CH6 | Captain 用：触发 demo 开始 |

**SWC 模式切换表：**

| SWC 位置 | 模式 |
|---|---|
| 低位（上） | 自稳 STABILIZE |
| 中位（中） | 位置控制 POSCTL（有定位）/ 定高 ALTCTL（无定位） |
| 高位（下） | 外部控制 OFFBOARD（**此模式下拨 SWB 会触发自动避障飞行，谨慎**） |

### 4.4 飞控状态指示

**三色 LED：**

| 灯态 | 含义 |
|---|---|
| 青色闪 | 飞控初始化 |
| 蓝色闪/常亮 | STABILIZE 自稳 |
| 绿色闪/常亮 | POSCTL 位置模式 |
| 红色慢闪/常亮 | OFFBOARD |
| 红色快闪 | 位置漂移报警 |

**蜂鸣器：**

| 声音 | 含义 |
|---|---|
| 上电音乐 | 初始化 |
| 嘀嘀嘀急促 | POSCTL 下定位丢失 |
| 解锁时叮咚叮咚叮咚三声 | 解锁异常（查电压、加速度计校准） |

**开机就绪判据：** 上电后静置约 30 s，飞控发出"滴-滴-滴"连续三声且 LED 蓝色双闪 = 定位正常，允许飞行。

---

## 5. 飞行控制链路（代码层面）

### 5.1 数据流

```
传感器层     双目 OV7251 ─┐  ITOF ─┐  Livox MID360 ─┐  IMU 200Hz ─┘
                        │        │              │
定位层       VINS-Fusion(VIO) ──┴── FAST_LIO2(LIO) ──┴── vrpn(动捕)
                        │              │                 │
                        └──────────────┴─────────────────┘
                                       ↓  /mavros/vision_pose/pose（20 Hz，world 系）
                                   mavros ──→ PX4 EKF2（vision 融合）
                                       ↓
                                   /mavros/local_position/odom（飞控融合位姿）
                                       ↓
规划层                          EGO-Planner
             输入：odom + 深度图/点云（/visbot_itof/depth 或 /stereo_cam/depth 或 /cloud_registered）
             输出：/reference/flatsetpoint（实时避障后的轨迹）
                                       ↓
控制层                   mavros_controller（OWL 改写）
             订阅 /reference/flatsetpoint → 发布 /mavros/setpoint_raw/local（或 setpoint_position/local）
                                       ↓
                                   PX4（OFFBOARD）→ 电机
```

**Captain 协调层**横跨规划与控制之间：

- 架构：Mission / Task / Trajectory 对象，可扩展插件
- 内置任务：`TakeoffTask`、`LandingTask`、`SetpointTask`（避障飞到指定点）、`TrackingTask`（定点跟踪）
- 输入：`/control`（起飞/降落/开始 demo/结束 demo/解锁/上锁/切定位/切避障）、`/captain/cmd`、`/captain/goal`
- 输出：监听 `/reference/flatsetpoint` → 转成 `setpoint_local` 发给 mavros
- 遥控器触发：CH5 控制飞控状态，CH6 触发 demo；收到开始信号后按配置发 goal
  - `goal_dist`：以当前朝向前进 goal_dist 米
  - `waypoint_num`：为 0 走上一种；否则按预设 waypoint 数组依次飞
- 插件与 SDK：`src/captain-plugin`，参考《captain_introduction》《captain_api》
- 安全设计：**mavros_controller 独立给 PX4 喂轨迹数据**，Captain 挂了也不影响飞控持续收到 setpoint

### 5.2 关键 ROS Topic 速查

| 模块 | 方向 | Topic | 说明 |
|---|---|---|---|
| mavros | 输出 | `/mavros/imu/data_raw` | 原始 IMU |
| mavros | 输出 | `/mavros/local_position/odom` | 飞控融合后位姿（坐标系已改为 `world`） |
| mavros | 输出 | `/mavros/state` | PX4 状态 |
| mavros | 输入 | `/mavros/vision_pose/pose` | VIO/LIO 定位送入飞控 |
| mavros | 输入 | `/mavros/setpoint_raw/local` | 目标点（含加速度/速度/yaw） |
| mavros | 输入 | `/mavros/setpoint_position/local` | 目标点（位置） |
| mavros | 输入 | `/mavros/set_mode` | 切换 PX4 模式 |
| stereo_cam | 输出 | `/stereo_cam/left/image_raw`、`/right/image_raw` | 双目原图 640×480 |
| stereo_cam | 输出 | `/stereo_cam/depth`、`/cloud_point` | 深度图、点云 |
| visbot_itof | 输出 | `/visbot_itof/depth`、`/depth_info`、`/extrinsic` | ITOF 深度与外参 |
| livox | 输出 | `/livox/imu`、`/livox/lidar` | 雷达原始数据 |
| VIO | 输出 | `/mavros/vision_pose/pose`、`/vins_estimator/camera_pose` | 20 Hz |
| LIO | 输出 | `/cloud_registered`、`/mavros/vision_pose/pose` | 配准点云 |
| 动捕 | 输出 | `/mavros/vision_pose/pose_cov` | 带协方差 |
| Gimbal | 输入 | `/gimbal_controller/control`（pitch）、`/delta_angle` | 云台角度 |
| Gimbal | 输出 | `/gimbal_controller/imu` | 云台姿态（仅 pitch 有效） |
| Media | 输出 | `/visbot_media_g/gimbal_camera/image_raw` | 720P RGB24 10 fps 无压缩 |
| Tracker | 输入 | `/visbot_media_g/gimbal_camera/image_raw` | |
| Tracker | 输出 | `/target_pose` | 跟踪目标 |
| EGO-Planner | 输入 | `/captain/goal`、`/captain/cmd` | 触发与控制 |
| EGO-Planner | 输出 | `/reference/flatsetpoint` | 规划轨迹 |
| Captain | 输入 | `/control`、`/captain/cmd`、`/captain/goal` | 任务控制 |

---

## 6. 自己写控制程序：三条路径

### 路径 A：改 `mavros_controller`（最直接）

手册 4.2.2 原话："用户可以参见 mavros_controller 的程序来编写自己需要的控制程序。"
它当前的逻辑：检测遥控器 CH7（SWB）→ 触发预设目标（上电时机头方向前进 5 m，可配置）→ EGO-Planner 避障飞过去。
适合：想复用 EGO-Planner 避障，只改"什么时候飞、飞去哪"。

### 路径 B：写 Captain 插件（官方推荐架构）

基于 CaptainSDK 和预定义 API 写插件，放到 `src/captain-plugin`，无缝接入任务管理。
内置任务已覆盖起飞、降落、按轨迹飞、避障飞、跟踪；业务逻辑用插件扩展。
适合：多任务编排、状态机复杂的场景。

### 路径 C：直接发 ROS Topic（最快验证）

```bash
# 1) 用 Captain 内置任务
rostopic pub /control <msg> ...                # 起飞 / 降落 / 解锁 等
rostopic pub /captain/goal <msg> ...           # 避障飞到目标点

# 2) 绕过 Captain，直接给 PX4 发 setpoint（OFFBOARD 模式）
rosservice call /mavros/set_mode "OFFBOARD"    # 或 /mavros/set_mode topic
rostopic pub -r 20 /mavros/setpoint_position/local geometry_msgs/PoseStamped "..."
```

> 注意：PX4 OFFBOARD 要求进入前已有 ≥2 Hz 的 setpoint 流，否则会拒绝切入。

---

## 7. 传感器与硬件规格

| 项 | 规格 |
|---|---|
| 双目 | OV7251，基线 7 cm，640×480，10–60 fps |
| ITOF 深度 | 640×480，10–20 fps |
| 双目匹配深度 | 640×480，10–15 fps（室外强光推荐用这个） |
| LiDAR | Livox MID360，20 万点/s，10 fps |
| IMU | 飞控板载，200 Hz 6 轴 |
| 云台 | 双轴增稳，Pitch 可控 |
| 机载电脑 | Khadas Edge2，8 核 CPU，6 TOPS NPU |
| 电池 | 3850 mAh / 4S / 45C，满电 18.0 V，**最低不得低于 14.0 V** |
| 桨 | 5130，2 正 2 反 |
| 最大速度 | 水平 15 m/s，上升 5 m/s，下降 4 m/s |

---

## 8. 飞行操作要点与安全

| 项 | 要点 |
|---|---|
| 开机顺序 | 先遥控器（油门最低、SWC 在自稳）→ 再长按无人机电源 |
| 关机顺序 | 先无人机 → 再遥控器 |
| 起飞前 | 静置约 30 s，听到三声"滴"、LED 蓝色双闪 |
| 解锁 | 悬停模式下轻推摇杆确认方向趋势，再起飞 |
| 降落 | 缓慢降油门，不要直接拉到底；触地后左摇杆推左下角保持 3 s 上锁 |
| 急停 | 拨 SWA 立即停桨上锁 |
| 切回自稳 | 油门不能过高（会猛升）也不能过低（会猛降） |
| 视觉定位环境 | 避开白墙、玻璃、单色地面、反光地面，否则定位漂移 |
| 调参/校准 | **不装桨** |
| 首次飞行 | 用自稳模式，不离地过高，操作幅度小 |

---

## 9. 校准流程

| 校准项 | 工具 | 步骤位置 |
|---|---|---|
| 加速度计六面 | QGroundControl | Vehicle Setup → Sensors → Accelerometer，按 6 个图标放置 |
| 水平校准 | QGroundControl | Vehicle Setup → Sensors → Level Horizon |
| 双目 + IMU | kalibr | 录 `/stereo_cam/left/image_raw`、`/right/image_raw`、`/mavros/imu/data_raw`，结果写入 `config/stereo/*.yaml` |
| LiDAR + IMU | LiDAR_IMU_Init | 工具在 `~/lidar_cali/`，按 `readme.txt`，结果写入 `config/mid360/*.yaml` |

触发条件：长距离运输、坠落、结构变动、飞控/雷达位置变化、持续单向漂移、重刷固件后。

---

## 10. 常见故障速查

| 现象 | 排查 |
|---|---|
| 无法解锁 | 遥控器是否开、接收机灯/对频/信号线；QGC 提示（常见是未做加速度六面校准） |
| 起飞前严重偏 | 电机转向、桨安装方向 |
| 起飞后严重偏 | 姿态是否水平、遥控器微调是否中位 |
| 电机异响卡顿 | 电机内异物（磁铁吸金属屑）、长螺丝顶坏线圈 |
| 定高保持差 | 桨缺口、减震球坏、震动大 |
| 部分电机不转 | 电调信号线、电调校准 |
| 飞行抖动 | PID 过大 |

---

## 11. 参考链接

- ROS Noetic 安装：http://wiki.ros.org/ROS/Installation
- PX4 文档：https://docs.px4.io/
- VINS-Fusion：https://github.com/HKUST-Aerial-Robotics/VINS-Fusion
- FAST_LIO：https://github.com/hku-mars/FAST_LIO
- LiDAR_IMU_Init：https://github.com/hku-mars/LiDAR_IMU_Init
- EGO-Planner：https://github.com/ZJU-FAST-Lab/ego-planner
- kalibr：https://github.com/ethz-asl/kalibr
- Khadas Edge2：https://docs.khadas.com/products/sbc/edge2/start
- mavros（1.5.0 基线）：https://github.com/mavlink/mavros.git
