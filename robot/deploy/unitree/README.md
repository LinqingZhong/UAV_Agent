# Go2 安装与接入

本页介绍两种推理方式共用的机载 SDK。自然语言任务服务的启动命令和依赖见[笔记本推理与端侧推理](edge-demo/README.md)。Jetson 模式只需向笔记本转发页面端口 8785，SDK 令牌保留在机器狗上。

## 新设备

适用于 Ubuntu 20.04、ROS 2 Foxy、带前置相机和雷达的 Go2。设备需要厂家 DDS 数据源、已配置的 Foxy apt 软件源和机器狗用户的 sudo 权限。全新构建需要访问 apt 和 GitHub。工作站通过 SSH 连接机器狗。在仓库的 `robot/` 下运行：

```bash
bash deploy/unitree/deploy.sh SSH目标 --install
```

`deploy.sh` 将机载目录及安装脚本传入新的 release；省略 `--install` 时只传文件。安装器优先复用设备上现有的 `~/unitree_ros2/setup.sh` 和 `~/autonomy_stack_go2/install/setup.bash`，也可通过 `UNITREE_ROS_SETUP`、`AUTONOMY_SETUP` 指定已有环境。若缺失则在 `~/uav_agent/go2-deps/` 按脚本中的提交号构建依赖。自行提供的 local_planner 需要支持 `stopDisThre` 和 `slowDwnDisThre` 两个参数。所需补丁随执行器源码交付。新建厂家环境默认使用 `eth0`，可在狗上运行安装器前设置 `GO2_DDS_INTERFACE`。

安装器从 `robot_sdk/unitree/go2_waypoint_executor` 构建执行器，创建或沿用 `~/uav_agent/unitree.token`、`~/uav_agent/go2.json`，并登记用户级 systemd 模板。为每台新狗设置独立的 `robot_id`，对应修改工作站 `fleet.json` 的设备 ID、转发端口和 token 文件路径。更新时沿用设备配置与 token。安装完成后服务由操作者显式启动。

## 启动、状态与停止

```bash
systemctl --user start go2@planner go2@gateway
systemctl --user status go2@planner go2@gateway
# 实机输出需要启动独立底盘桥
systemctl --user start go2@chassis
journalctl --user -u go2@chassis -n 30
systemctl --user stop go2@chassis go2@gateway go2@planner
```

未使用用户级 systemd 的设备可在独立终端中运行 `bash ~/uav_agent/go2-current/robot_sdk/unitree/run.sh planner`、`gateway` 和 `chassis`（分别替换最后一个参数）。迁移现有设备时先结束当前任务，退出旧网关、规划器和速度桥，再使用新入口。

## 工作站与集群 UI

在工作站仓库根目录执行以下 PowerShell 命令。示例使用 `fleet.json` 中第一台 Go2 的默认端口和 token 文件。后续机器狗应使用自己的配置。

```powershell
$target = Read-Host '机器狗 SSH 目标，例如 unitree@主机名'
scp "${target}:uav_agent/unitree.token" .venv/unitree.token
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8810:127.0.0.1:8810 $target
```

另开一个终端，进入 `robot`，运行 `..\.venv\Scripts\python.exe -m robot_sdk.fleet`，打开 http://127.0.0.1:8770/multi.html 。在设备列表连接并查看 Go2，控制解锁后可提交任务。Python 客户端入口为 `from robot_sdk.client import UnitreeClient`。

Go2 单机卡片默认用 X、Y 滑条设置平地相对航点，范围各为 ±5 米，每格 0.25 米，整米位置带刻度。解锁后点击提交执行。选择「多航点 / 地图坐标」可按行输入原有路线。打开面板时默认选中「实机行走」。实机提交需要底盘就绪和有效 Sport 租约。卡片显示机载任务编号、当前点、取消状态和终点回执。群体航点使用平面相对位移，Go2 有独立的预览／实机选择。群体停止会取消 Go2 的活动航点。解锁设备控制后，点单机卡片的「启用单机键盘」，或在「键盘」下拉框选择 go2_01。W/S 前后、A/D 左右、Q/E 转向，方向键也可前后左右移动。松开最后一个运动键、按空格、切换目标或窗口失焦会停车。键盘速度由机载网关写入已有的专用速度桥，前后最高 0.30 m/s，横移最高 0.30 m/s，转向最高 30°/s。网关超过 0.4 秒未收到速度心跳会结束该次按键。键盘和实机航点共用机载速度桥。仅手动速度控制由机载 Robot SDK 网关检查前向距离；航点沿用机载规划器的避障。手动前进或斜前移动时，仅当最近 0.30 秒内收到的有效读数对应的机头净距小于 0.20 米才触发雷达停车。无回波、没有读数或读数过期时可以继续手动前进。键盘停车后，松开运动键再重新选择方向。单独后退、横移或转向时需自行观察对应方向。机头净距从 base_link 前向读数减去 0.34 米估算。该偏移取自 Go2 原厂头部碰撞模型，实际停稳位置还受测距离散误差和制动距离影响。关闭单机键盘后可再次提交航点。

## 航点与底盘

网页和 Agent 共用 `follow_waypoints`。SDK 将任务提交给机载 ROS 2 Action 并返回任务编号、反馈和结果。规划器与速度桥均在 Go2 上运行。实机任务的速度取自 `/go2_nav_preview/cmd_vel`，经过 SDK 适配后发往专用的 `/go2_sdk_drive/manual_cmd_vel`，由已安装的 `velocity_bridge` 写入 Unitree Sport。

页面选择「实机行走」并点击「提交实机航点」才会让该任务驱动底盘。Python 客户端使用 `follow_waypoints(..., execution="live")`。省略 execution 时默认为 preview。实机平移上限为 0.50 m/s，侧移上限为 0.20 m/s。规划器在转弯和近点时可以下发更低速度。拨动遥控摇杆或按键会取消当前实机任务，回中后需要重新提交。浏览器或 SSH 断线时已接收的航点仍由机载执行，现场可用遥控器接管。

### Sport 租约

SDK 启动的速度桥使用 `require_sport_lease:=true`。它向机载 Sport 租约服务申请专属租约，首次续租确认后才开放实机速度转发。后续续租失败、租约过期或状态心跳中断时，网关禁止提交新的实机任务并中止正在执行的实机任务。页面分别显示租约就绪和里程计确认的运动。

如果其他执行端（例如 `go2-edge-agent.service`）已持有 Sport 租约，先安排它退出，再核对新速度桥的续租回执。如需恢复 DogClaw，先取消活动实机任务并停止独立速度桥，待其租约到期后再启动旧服务。

## 相机与状态

前置相机通过 VideoHub 的 GetImageSample 获取 JPEG，页面可见时每 500 毫秒尝试刷新一次。电池和母线电压来自 `/lf/lowstate`，姿态、速度、机身高度、模式、步态和故障码来自 `/lf/sportmodestate`。状态样本超过 2 秒显示为过期。相机取帧失败时清除画面并自动重试。

SDK 可通过 `dog.camera()` 读取 RGB 图像，通过 `dog.state()["monitor"]` 获取电池和运动状态。设备话题和 VideoHub 服务名可在 `robot.json` 的 `monitor` 项下配置。

集群台每秒读取 Go2 网关的 `/map3d`。机载节点从 `/utlidar/cloud_deskewed` 获取已配准的雷达回波，与 `/utlidar/robot_odom` 核对坐标系和传感器时间。全局图以 Go2 的 `odom` 为基准，按 0.15 米体素累积观测到的表面。其他设备需要配置实测的 `map_pose` 才能叠加到同一坐标系。

## 提交路线

1. 选坐标系，按到访顺序填写航点，点击「提交路线」。`base_link` 中 x 向前、y 向左，整组点共用任务开始时的机身原点与朝向，平地 z 填 0。`map` 是本机地图，z 填目标处机身高度。
2. 查看当前航点和任务状态。「终点已到达并停稳」来自 ROS Action 的成功回执。取消后可以看到未完成的航点。页面序号从 1 开始，SDK 返回的索引从 0 开始。
3. SSH 断线后，恢复转发并保留原标签页即可继续查询。提交回执丢失时，「重试同一任务」复用原任务编号。机载网关在当前进程内保留任务记录，重启网关会清空记录。

## 仿真验证

在 `robot/` 运行 `python -m unittest discover -s tests/unitree_tests`。普通环境覆盖模拟网关、点云和独立包导入。两个 ROS 集成用例使用回环 DDS 域、模拟 Action 和模拟 Sport 服务；在已加载 Foxy 和新执行器环境的测试机上，分别执行 `python3 tests/unitree_tests/test_foxy_contract.py` 和 `python3 tests/unitree_tests/test_chassis_contract.py`。实机网关、规划器和底盘服务不需要为测试启动。

同一目录下的 `*_test.py` 是工作站 Agent 测试。运行环境和仿真命令见[上层 Agent 说明](../../../src/uav_agent/README.md#unitree-go2-waypoints)。
