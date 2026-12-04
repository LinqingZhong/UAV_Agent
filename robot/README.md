# robot/ — 机器人 SDK（基于厂商接口，部署在机器人上）

每种机器人一套 SDK，**每个机器人实例一个进程**；同款多台 = 同一程序多份配置。
第一套：猫头鹰 OWL mini3L 无人机，全部通过厂商 Captain ROS 接口，不碰 mavros setpoint。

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
