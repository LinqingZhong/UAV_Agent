# Go2 机载运行包

本目录包含 HTTP 网关、雷达和相机遥测、手动控制、航点任务及 ROS 2 执行器源码。完整的设备环境安装方式见仓库的 `robot/deploy/unitree/README.md`。上位机使用集群页面 `multi.html`。

## 仅复制此目录启动

在已安装 Go2 厂家 ROS 2 Foxy 消息和配套 FAR/local_planner 的设备上，保留目录名 `unitree`，复制到任意可写位置。local_planner 需要接受 `stopDisThre` 与 `slowDwnDisThre`，对应上游版本及补丁在部署说明和本包的 `go2_waypoint_executor/patches/` 中。以下示例假定复制到了 `~/unitree`。

```bash
source ~/unitree_ros2/setup.sh
source ~/autonomy_stack_go2/install/setup.bash
mkdir -p ~/unitree/go2_ws
cd ~/unitree/go2_ws
colcon build --base-paths ../go2_waypoint_executor --packages-select go2_waypoint_executor
```

编辑 `robot.json` 设置设备 ID 和话题。网关读取环境变量 `UNITREE_SDK_TOKEN` 或 `~/uav_agent/unitree.token`。给新设备生成独立 token 时使用 `umask 077`，文件内容应与操作端配置匹配。在独立终端分别启动：

```bash
bash ~/unitree/run.sh planner
bash ~/unitree/run.sh gateway
# 需要实机底盘时
bash ~/unitree/run.sh chassis
```

`run.sh` 会加载 ROS 环境和设备配置。通过 `UNITREE_ROS_SETUP`、`AUTONOMY_SETUP`、`GO2_EXECUTOR_SETUP`、`GO2_ROBOT_CONFIG` 和 `GO2_TOKEN_FILE` 可指定其他路径。已有完整部署的设备还会读取 `~/uav_agent/go2.env`。环境已加载时，在本目录的父目录运行 `python3 -m unitree --help` 可查看独立 Python 入口。

`waypoint_trace.py` 是可选的只读任务记录工具。`chassis.py` 在手动前进时检查前向距离，航点跟随使用机载规划器。两种输入共享执行端的 Sport 租约。
