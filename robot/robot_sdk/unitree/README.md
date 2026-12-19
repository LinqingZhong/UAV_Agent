# Go2 机载运行包

本目录包含 HTTP 网关、雷达和相机遥测、手动控制、航点任务及 ROS 2 执行器源码。完整的设备环境安装方式见仓库的 `robot/deploy/unitree/README.md`。上位机使用集群页面 `multi.html`。

## 精确航点

Go2 独立构建的 FAR 取消了近邻导航节点吸附，保留障碍物检查和自由空间重投影。安装脚本通过 `GO2_FAR_SOURCE` 指定 FAR 源码包目录，默认从上游工作区的 `src/route_planner/far_planner` 读取。独立构建目录不修改上游源码。仅 planner 加载 `GO2_FAR_SETUP`。

执行器检查本段新发布的全局路径末端。中间点允许 30 cm 偏差，终点允许 12 cm。超出时立即停车，1.5 秒内收到两帧恢复正常的全局路径和后续新航点后可继续，超时则中止。连续 6 秒位置变化不超过 3 cm 且航向变化不超过 5°，未进入终点停稳阶段时也会终止。检查 ROS 日志中的 `FAR endpoint differs` 或 `No waypoint motion` 可区分原因。

默认进入终点 15 cm 后开始停车，超过 16 cm 才重新跟踪。若在 15～20 cm 内持续 2 秒无进展且已收到本段航点，执行器可主动向 FAR 重提一次原目标。停车后越界或主动重提时，前 1.25 秒优先在 13.5 cm 内停车，随后恢复 15 cm 门限。重提不重置 6 秒无进展保护，不直接发送移动速度。停车时仍要求里程计连续 1 秒位移不超过 2 cm、航向变化不超过 2°。上层以 Action 成功回执为准。

静态目标的最后一段接近带有 `approach_target`，网关优先使用同一执行器上的 `follow_static_approach`。仅限单个 map 航点和默认终点半径。已经在 15～16 cm 内连续稳定至少 0.5 秒（至少 6 个里程计时间戳，间隔不超过 250 ms，位移不超过 5 mm，航向变化不超过 1°）时，可以进入上述 1 秒停车检查。越界仍重新跟踪。

通过地面支撑和净空检查的返航中间点可以使用 `follow_return_via`。普通航点和最终返航点使用原 Action。旧执行器缺少对应 Action 时自动使用原规则。渐进朝向控制需要单独构建路径跟踪器，详见[搜索、接近与返航配置](../../../docs/go2-smooth-approach.md)。

原地观察转向在初始误差不超过 5° 时直接停稳。已经开始纠偏时以 3.5° 为内部目标，进入 5° 后越过目标则立即制动。接近目标时若低速停滞，沿用 0.24 rad/s 的补偿转速，单次持续最多 0.35 秒，每个控制周期仍检查停车条件。12° 内连续 3 秒未改善至少 0.5° 时，在 5° 内停车等待验收，超出则报错。成功仍要求连续 0.35 秒满足停车条件。

## 仅复制此目录启动

在已安装 Go2 厂家 ROS 2 Foxy 消息和配套 FAR/local_planner 的设备上，保留目录名 `unitree`，复制到任意可写位置。local_planner 需要接受 `stopDisThre` 与 `slowDwnDisThre`，对应上游版本及补丁在部署说明和本包的 `go2_waypoint_executor/patches/` 中。以下示例假定复制到了 `~/unitree`。

```bash
source ~/unitree_ros2/setup.sh
source ~/autonomy_stack_go2/install/setup.bash
bash ~/unitree/go2_waypoint_executor/patches/build_precise_far.sh \
  "$HOME/autonomy_stack_go2/src/route_planner/far_planner" "$HOME/unitree/far_ws"
mkdir -p ~/unitree/go2_ws
cd ~/unitree/go2_ws
colcon build --base-paths ../go2_waypoint_executor --packages-select go2_waypoint_executor
```

编辑 `robot.json` 设置设备 ID 和话题。网关读取环境变量 `UNITREE_SDK_TOKEN` 或 `~/uav_agent/unitree.token`。给新设备生成独立 token 时使用 `umask 077`，文件内容应与操作端配置匹配。在独立终端分别启动：

```bash
GO2_FAR_SETUP="$HOME/unitree/far_ws/install/local_setup.bash" bash ~/unitree/run.sh planner
bash ~/unitree/run.sh gateway
# 需要实机底盘时
bash ~/unitree/run.sh chassis
```

`run.sh` 会加载 ROS 环境和设备配置。通过 `UNITREE_ROS_SETUP`、`AUTONOMY_SETUP`、`GO2_EXECUTOR_SETUP`、`GO2_ROBOT_CONFIG` 和 `GO2_TOKEN_FILE` 可指定其他路径。已有完整部署的设备还会读取 `~/uav_agent/go2.env`。环境已加载时，在本目录的父目录运行 `python3 -m unitree --help` 可查看独立 Python 入口。

`waypoint_trace.py` 是可选的只读任务记录工具。`chassis.py` 在手动前进时检查前向距离，航点跟随使用机载规划器。两种输入共享执行端的 Sport 租约。

## 实机融合接口

### 适用范围

仅用于静止物体的接近。现有 VideoHub JPEG 和多帧占据图继续提供监控。融合额外需要带采集时间的前视图像、相同光学坐标系下的 CameraInfo、base_link 到相机光学系的外参，以及以 odom 表达的单帧去畸变点云。默认配置关闭融合。不得使用仿真的 CAL、HTTP 到达时间或未确认的外参作为实机数据。

### 机载只读核验

加载 Unitree ROS 2 环境，在独立 unitree 目录的父目录执行 `python3 -m unitree.fusion_probe`。旧 SDK 布局则在 sdk 下运行 `python3 -m robot_sdk.unitree.fusion_probe`。该程序只创建订阅，不创建运动客户端。未填话题时仅列出相关发布端。

在 robot.json 的 fusion 中填写实际的 image_topic（sensor_msgs/Image，rgb8 或 bgr8）、info_topic（sensor_msgs/CameraInfo）、optical_frame 和 rectified。原始图填 false，已经用同一 CameraInfo 校正的图填 true。只有 CompressedImage 时先通过相机驱动或 image_transport 提供保留原始采集戳的 Image。如果只有 VideoHub JPEG，则需厂家提供可靠的采集时间或相应的 ROS 图像源。

优先读取实际采集时刻的 TF，查找目标为 optical_frame，源为 base_link。CameraInfo 使用 K、D、R、P，按 P 对应的校正图投影。若设备只提供经核对的标定文件，在 fusion.extrinsics_file 指向一个 JSON，包含 parent（相机光学系）、child（base_link）、units（m）、matrix（3×4 刚体矩阵，按行，映射 base_link 点到未校正的光学坐标）。只有雷达到相机的外参时需先结合雷达到机身的已知变换，不能把它直接当成机身到相机的变换。

保持 enabled=false 再次运行探针，按需通过 --config 指向设备实际配置。探针尝试采集 10 个不同曝光时刻的样本。检查 TF 方向、图像分辨率、话题帧名、时钟域和实际投影。时间差上限 65 ms，传感器新鲜度上限 150 ms，里程计插值跨度上限 100 ms。探针通过仅说明数据可配对，尚需对照静止目标的实测距离和投影位置。

### 网关输出

核验通过后再启用 fusion.enabled 并重启网关。通过已有 Bearer 鉴权读取 GET /fusion，响应包含 rectified JPEG、base_link 下的 float32 小端 XYZ、归一化投影参数、位姿、时间戳和 epoch。图像和点云以 Base64 编码。云从 odom 经曝光时刻的完整位姿逆变换到 base_link，已经去除机身运动，不能再次套用雷达安装变换。接口只提供数据，不启动动作。

工作站的融合与抵近策略见[上层 Agent 说明](../../../src/uav_agent/README.md#go2-approach-and-fusion)。
