# OWL mini3L 真机调试记录（踩坑笔记）

> 更新：2026-12-03 21:05。本文件只记**真机上验证过的事实**和结论，避免下次重复踩坑。
> 接口/部署见 `README.md`；本文件是"为什么飞不起来 / 怎么取证 / 下一步"。

## 0. 一句话现状（2026-12-03 21:05）

- **真机能飞了**：起飞 → 悬停 → 前/后/左/右 → yaw± → 升/降 → 降落整套机动 20:36/20:43 两次跑通、无中止；**waypoint**（`goto` 前方 1 m → 回原点）20:54/20:58 两次跑通，稳定后误差 0.05～0.06 m；起飞高度修正后停在 0.97 m（目标 1.0）。航向全程稳定（19:07 那次 7 圈打转的根因已修，§9.1）。
- **网页控制台已部署到机上**（§9.6）：相机画面、状态/电量/离地高度、起飞（高度可调）、键盘（teleop / 速度两种模式）、航点（相对/绝对）、降落，外加俯视小地图。
- 还剩一个飞控侧"特性"：水平运动之后 EKF 的垂速估计带 **−0.10～−0.16 m/s 偏置**（悬停时它以为自己在下降），PX4 速度环往上顶 → 保持段比参考高 ~0.12 m、速度腿每腿爬 3～7 cm。SDK 用"平飞腿高度锁 + 慢速高度配平"抵消（§9.5）；想根治可试 `EKF2_EV_CTRL` 11→15（增加外部速度融合；必须先接入有效速度，不能只改参数），未试。
- §4 的"拒绝解锁"是 EKF 长时间运行后的**状态**问题（磁创新比 >0.5）：整机断电重启后，默认 `COM_ARM_EKF_YAW=0.5` 就能解锁，不是阈值问题。
- 硬件：激光雷达过热停摆（今天 3 次，开机 15～60 min 不等），只能断电重启（§9.7）；SDK 服务重启后不自启，`maneuver_check.sh` 会拉起。
## 1. 连接与操作速查

| 项 | 值 |
|---|---|
| 无人机 AP | `owl3_ap-2fb24e5695e37dc9`（`netsh wlan show networks` **扫不到**，但 `netsh wlan connect name=...` 直接连得上，别被扫描结果误导） |
| 机上账户 | `visbot@192.168.2.20`，已装 SSH key，`BatchMode=yes` 可直接连 |
| 切网 | **双网卡**：内置 `Wi-Fi`→BHI-free（联网），`Wi-Fi 3`→无人机 AP（metric 120：`Set-NetIPInterface -InterfaceAlias 'Wi-Fi 3' -AddressFamily IPv4 -InterfaceMetric 120`，管理员、持久）。`owl.ps1 -Mode dual` 全程不碰 Wi-Fi，session 不断。单网卡才用默认 `auto`（ping 不通 → 切 AP → 跑完切回）。`-Script` 必须绝对路径。无人机重启后 `Wi-Fi 3` 常常不自动回 AP：`netsh wlan connect name=owl3_ap-2fb24e5695e37dc9 interface="Wi-Fi 3"` |
| 服务 token | 机上 `~/uav_agent/token`（600），`flight_test.sh` 自动读；服务用 `OWL_TOKEN` 环境变量（`robot.json` 里是 `env:OWL_TOKEN`） |
| 本机 conda | `C:\Users\colab999\anaconda3\envs\uav_agent\python.exe` |
| 单测 | `cd D:\UAV_agent\robot; $env:PYTHONPATH='D:\UAV_agent\robot'; $env:PYTHONIOENCODING='utf-8'; <py> -m unittest tests.test_sdk`（58 个，~185 s；`-k 名字片段` 可筛选） |
| sim 飞行 | `<py> flight_tests\flight_test.py --sim all` |
| 部署 | `powershell -File D:\uav_runs\owl_fetch\deploy_native.ps1`（scp 三件套 + 展平 + 服务按需重启；日志 `deploy_flat.txt`）；整目录推送 `bash deploy/owl/deploy.sh mty`（会装 `~/uav_agent/uav.sh`） |
| 服务启停 | 机上 `~/uav_agent/uav.sh start / stop / restart / status / log -f / url`（免 sudo；nohup 跑 `deploy/owl/run_service.sh`，token 读 `~/uav_agent/token`，日志 `logs/server.log`，上一份 `server.prev.log`；厂商栈没起时 `start` 15 s 内报 `service exited during startup` 并附日志尾）。**别在远程一行命令里 `pkill -f robot_sdk.server`**——它连自己所在的 shell 一起杀（命令行含同样字符串，表现为 ssh 无输出、exit 1）；用 `uav.sh stop` 或 `pkill -f 'robot_sdk[.]server'` |
| 真机飞行步骤 | `maneuver_check.ps1`（部署 + 杀厂商流 + 重启服务 + 记录 + 整套机动）；`waypoint_check.ps1`（起飞 → 前方 1 m → 回 → 降）；`hover_check.ps1`（起飞→3 s 悬停→降）；`vhold_diag.ps1`（固定参考悬停诊断）。都在 `D:\uav_runs\owl_fetch\`，各配同名 `.sh`，日志同名 `.txt` |
| 网页控制台 | 真机 `http://192.168.2.20:8801/#token=<机上 ~/uav_agent/token>`；本机仿真 `python -m robot_sdk.sim.run_sim --port 8802 --token sim` → `http://127.0.0.1:8802/#token=sim`。页面文件 `robot_sdk/web/teleop.html`，服务每次请求读文件，改完只需 scp 不用重启 |
| 只读体检 | 机上 `bash ~/uav_agent/tests/read_only_check.sh` / `flight_test.sh check` |
| 雷达是否活着 | `owl.ps1 -Script D:\uav_runs\owl_fetch\lidar_now.sh -Mode dual`：`/livox/lidar` hz 与 `eth0 rx`；停摆时 hz 空、rx 0 |
| 读飞控参数 | `owl.ps1 -Script D:\uav_runs\owl_fetch\param_now.sh`（`/mavros/param/get`：INT `.integer`、FLOAT `.real`） |
| 厂商栈重启 | 机上 `~/uav_runs/owl_fetch/restart_stack.sh`（整栈重启；FAST-LIO 约 4 min 后定位才恢复） |

PowerShell 坑：`owl.ps1` 带多个数组参数必须写 wrapper `.ps1`（直接 `-File` 传 `-CopyDir a,b` 会绑定错）；PS 5.1 里 `echo;` 会报 Write-Output 错误。ssh 远程命令里的内层双引号会被 PowerShell 吃掉（`\"` 转义也不可靠，表现为 bash `unexpected EOF`）：稍复杂的远程命令一律写成 `.sh` 经 `owl.ps1 -Mode dual -Script <绝对路径>` 跑。**远程脚本禁止无界 `find`/`grep -r`**，必须 `timeout N` + `-maxdepth`，否则 session 永远卡在无网 AP 上。

## 2. 机上软件布局（实测）

```
~/uav_agent/
├── sdk/robot_sdk/            # SDK（ OwlRobot / owl/native.py / server.py / client.py / web/teleop.html ）
├── sdk/deploy/owl/robot.json # backend=native, stop_vendors=false, max_vel_mps=1.0, yaw_rate_dps=45, server.token=env:OWL_TOKEN
├── tests/                    # flight_test.py/.sh, read_only_check.sh, README.md
├── uav.sh                   # 一键启停 start/stop/restart/status/log/url
├── logs/server.log           # 服务日志（uav.sh start 重定向；上一份 server.prev.log）
└── token                     # 600，HTTP token
```

- 服务：`~/uav_agent/uav.sh start`（内部 `cd ~/uav_agent/sdk && python3 -m robot_sdk.server --config deploy/owl/robot.json`），监听 `0.0.0.0:8801`。
- 厂商栈由 `/opt/appNormalfs/sbin/visquad.sh` 整栈拉起（root 运行、不在 PATH；同目录还有 `.lidar/.itof/.stereo/.mcapture` 变体）（mavros、captain、mavros_controller、gimbal_controller、stereo_cam、laserMapping/FAST-LIO、sys_monitor…）。
- mavros：`roslaunch mavros px4_visquad.launch`，`fcu_url=/dev/ttyS7:230400`，`gcs_url=udp://:14550@`，`fcu_protocol=v2.0`。**captain / captain-plugin / mavros_controller 源码不在 `~/ros_ws/src`**（闭源二进制），那里只有 mavros 和 sys-monitor。
- FAST-LIO 开机自启并建图，初始化约 4 min。EKF 饱和的表现是 `/mavros/local_position` 卡死在一个巨大值（曾见 `(-275799, -97332, -1000000)` 20 s 不动）→ 只能重启厂商栈或整机断电，之后用 `read_only_check.sh` 看位置回到原点附近再飞。
- ROS master 里堆着大量陈旧注册（`/robot_sdk_owl_0_*`、`/arm_probe_tjk`），`rosnode cleanup` **没有 `-y`**。陈旧注册不发消息（实测 0 msg/s），无害，不用清。
- 电量下降约 0.1 %/min（15:25 49% → 16:33 40%）。`min_takeoff_battery=0.3` 门禁会拦，上机前先看 `/health`。

## 3. PX4 / mavros 关键事实（2026-12-03 嗅探取证）

1. **PX4 在这条链路上只发 MAVLink `EVENT`(410) 事件协议，从不发 `STATUSTEXT`(253)。** 因此 `/mavros/statustext/recv` 永远空，ROS 里看不到任何 "Arming denied: …"——连 `ARM_DISARM param1=2` 这种 PX4 必定记录的 "Unsupported ARM_DISARM param" 都没有。mavros ROS1 不解析 EVENT，所以**不要再用 statustext 找原因**。
2. 飞控信息：HEARTBEAT `autopilot=12(PX4) type=2(quadrotor)`，`system_status=0`（异常，正常为 3/4），`mavlink_version=3`（异常）；`AUTOPILOT_VERSION.flight_version=0x33373739`（非标准编码，厂商魔改；手册称 PX4 1.14 + OWL 定制）。
3. 事件 id = `FNV-1a32(name) & 0xFFFFFF | (1<<24)`（PX4 `events::ID`），用源码里 `events::ID("xxx")` 的名字就能反查。已生成映射表：`D:\uav_runs\owl_fetch\event_ids.json`（由 `%TEMP%\mk_ids.py` 从 PX4 源码抽取名字算出；新名字可照此扩展）。
4. `EVENT` payload 布局（实测，MAVLink2 帧头 10 字节，payload 从第 10 字节起）：
   `[0:4] id | [4:8] time_boot_ms | [8:10] seq | [10] dest_sys | [11] dest_comp | [12] log_levels(原始值，语义未完全解) | [13:] args`。
   args 前缀是 `[uint32 required_modes 位掩码][uint8 health_component]`，之后才是消息参数（例如 yaw 检查的两个 float = ratio、limit）。
5. **嗅探方法**（不用改厂商栈）：在机上起一个 UDP socket（如 `127.0.0.1:14557`），向 mavros 的 GCS 端口 `127.0.0.1:14550` 发一个 MAVLink v1 HEARTBEAT（type=GCS），mavros 就把飞控全部 MAVLink 转发过来。现成脚本：`probe39.sh`（被动嗅探）、`probe41.sh`（切 OFFBOARD + 解锁瞬间抓事件）、`probe43.sh`（请求 AUTOPILOT_VERSION）。每个脚本配一个同名 `.ps1` wrapper 调 `owl.ps1`。
6. `/mavros/cmd/command` 的 `ARM_DISARM param1=2` 返回 `result=4`（FAILED）；真正的解锁被拒返回 `result=1`（= PX4 `arm()` 返回 `TRANSITION_DENIED` → `TEMPORARILY_REJECTED`）。
7. 读 PX4 参数要按类型取值：INT32 用 `ParamGet.value.integer`，**FLOAT 用 `.real`**。早期 probe 用 `.integer` 读 `COM_ARM_EKF_*` 全显示 0，是错的（真实值见 §5）。

## 4. 解锁被拒：完整链路与根因

### 4.1 现象

native 起飞路径：setpoint 流 warm ≥1.2 s → 实测外来流 = 0（服务是唯一流）→ `set_mode(OFFBOARD)` 成功 → `/mavros/cmd/arming` → `success=False result=1`，无任何文本。服务随即切回 POSCTL，飞机始终在地面上未解锁。

厂商自己的路径（Captain cmd 20 → TAKEOFF_TASK）在 `captain.log` 里同样表现为 "start TAKEOFF_TASK → 10 s 后 stop task"，同样没起飞。**所以不是我们 SDK 的问题，是飞控不让解锁。**

### 4.2 证据（probe41，2026-12-03 16:25）

解锁瞬间**唯一新增**事件：`0x0102089D commander_arm_denied_resolve_failures` = PX4 "Arming denied: Resolve system health failures first"，即 `HealthAndArmingChecks.canArm(OFFBOARD)` 为假。同一时刻 PX4 每 ~2 s 重发一次的健康报告里，失败项如下：

| 事件 id | 名字 | 触发条件（PX4 1.14 `HealthAndArmingChecks/checks/`） | 实测 | 是否阻断解锁 |
|---|---|---|---|---|
| `0x019231E9` | `check_estimator_yaw_est_err` | `estimator_status.mag_test_ratio > COM_ARM_EKF_YAW`，`Log::Error`，required = `mode_req_attitude`（全部模式，掩码 `0x007ed07e`） | ratio **0.86 / 1.29 / 1.38**，limit **0.5** → 持续失败 | **是，对所有模式，与遥控器无关 ← 根因** |
| `0x01D31BB9` | `check_modes_local_pos` | `local_position_invalid && mode_req_local_position != 0`，`Log::Error`，掩码 `0x007e007c`（POSCTL/AUTO_*/bit14） | 每次报告都在 | 待确认：若飞控枚举 OFFBOARD=bit14 则阻断 OFFBOARD；但飞机能稳定停在 POSCTL，怀疑标志只在报告瞬间为真 |
| `0x01C1A1EC` | `check_modes_local_alt` | `local_altitude_invalid`，Critical，掩码 `0x007e107e` | 每次报告都在 | 待确认（同上） |
| `0x0106ED29` | `check_modes_manual_control` | `manual_control_signal_lost && mode_req_manual_control != 0`；PX4 除发事件外还 `clearArmingBits(mode_req_manual_control)`，掩码 `0xffffffff` | 无遥控器 → 一直在 | 待确认：`COM_RC_IN_MODE=3` 时代码里事件级别是 Warning，但 `clearArmingBits` 无条件执行 |
| `0x0167C97B` | `check_rc_dl_no_dllink` | `gcs_connection_lost`，只有 `NAV_DLL_ACT > 0` 才算 Error | `NAV_DLL_ACT = 0` | **否**（仅 Info） |
| `0x012F1DC7` | `check_modes_offboard_signal` | `offboard_control_signal_lost`，掩码 `0x4000` | POSCTL 下报属正常；进 OFFBOARD 后服务 20 Hz 喂数 | 否 |
| `0x0198C273` `0x0105C2D9` `0x01013630` | `check_modes_global_pos` / `mission` / `home_position` | GPS 关、无任务、无 home | 掩码 `0x38`(AUTO_MISSION/LOITER/RTL) 等 | 否（只影响 AUTO 模式） |
| `0x01A893E0` `0x011D3727` | 未知名 | 不在 PX4 1.14 commander/checks 名单（厂商自定义或其他模块） | 每次报告都在 | 未知 |

### 4.3 为什么 yaw 检查一直失败

磁航向配置：`EKF2_MAG_TYPE=0`（磁航向始终融合）、`SYS_HAS_MAG=1`、`CAL_MAG0_ID=396809`（磁力计已标定、优先级 75），同时又 `EKF2_EV_CTRL=11`（外部视觉水平位置+高度+**航向**融合，未启用速度融合）。室内磁干扰 + 视觉航向双源 → 磁创新比长期在 1 附近 → `mag_test_ratio > 0.5` → "Preflight Fail: Yaw estimate error"。手册里写的"Compass disable"并没有体现在飞控参数上。

### 4.4 结论

1. **根因**：`check_estimator_yaw_est_err`（磁航向检查），对所有模式阻断，遥控器开不开都一样。
2. 开遥控器仍然值得做一次区分试验（§6 第 1 步），用来顺带验证 `check_modes_manual_control` 是否也在阻断。
3. 不要再花时间在 statustext / 遥控器 / 外来流上——外来流问题（服务和脚本各起一个 native 流，被我们自己的安全检测拦住）已经通过"真机走 HTTP 服务、单一 setpoint 拥有者"解决。

## 5. 参数快照（2026-12-03 16:33，`/mavros/param/get`）

| 参数 | 值 | 备注 |
|---|---|---|
| `COM_RC_IN_MODE` | 3 | RC optional（手册语义；代码里 `==4` 才视为"RC 禁用"） |
| `COM_ARM_WO_GPS` | 1 | 允许无 GPS 解锁 |
| `COM_ARM_EKF_HGT` / `_POS` / `_VEL` / `_YAW` | 1.0 / 0.5 / 0.5 / **0.5** | FLOAT；yaw 项就是根因 |
| `COM_ARM_MAG_STR` | 2 | 磁干扰检查：警告级 |
| `COM_ARM_SDCARD` | 1 | 有此参数（值 1） |
| `COM_ARM_CHK_ESCS` / `COM_ARM_SWISBTN` | 0 / 0 | |
| `EKF2_EV_CTRL` | 11 | 外部视觉：水平位置 + 高度 + 航向；不含速度 |
| `EKF2_HGT_REF` | 3 | vision |
| `EKF2_MAG_TYPE` | **0** | 磁航向始终使用 |
| `SYS_HAS_MAG` / `SYS_HAS_GPS` | 1 / 1 | |
| `CAL_MAG0_ID` / `CAL_MAG0_PRIO` | 396809 / 75 | 磁力计已标定 |
| `NAV_DLL_ACT` / `NAV_RCL_ACT` | 0 / 1 | 数据链丢失：禁用；RC 丢失：Return |
| `COM_RCL_EXCEPT` / `COM_OBL_RC_ACT` | 0 / 0 | |
| `COM_RC_LOSS_T` (FLOAT) / `COM_RC_IN_MODE` | 0.5 s / 3 | |
| `MAV_0_CONFIG` / `MAV_1_CONFIG` | 101 / 103 | 两路 mavlink，mode 均 0(Normal) |
| `SENS_IMU_MODE` | 1 | 单 EKF |

补充（20:20，飞行后读）：`MPC_THR_HOVER=0.25`（飞前飞后相同 → HTE 没漂）、`MPC_USE_HTE=1`、`MPC_THR_MIN=0.12`、`MPC_THR_MAX=1.0`、`MPC_Z_P=1.2`、`MPC_Z_VEL_I_ACC=2.0`、`MPC_Z_VEL_D_ACC=0`、`MPC_Z_VEL_MAX_UP/DN=3.0`、`EKF2_HGT_REF=3`、`EKF2_BARO_NOISE=3.5`、`EKF2_EV_CTRL=11`、`EKF2_EV_DELAY=0`、`SYS_HAS_MAG=1`。白天改过 `EKF2_MAG_TYPE` / `COM_ARM_EKF_YAW`，本文只有 16:33 快照，上机复核后再定。

## 6. 下一步（按顺序，2026-12-03 21:05 更新）

1. 用网页控制台在真机上走一遍：起飞 → 键盘速度控制 → 航点 → 降落（接口已分别用 `flight_test.sh maneuver/waypoint` 验证，页面链路在仿真服务上验证）。
2. 根治垂速偏置（可选，改飞控参数需操作者批准）：`EKF2_EV_CTRL` 11→15（增加外部速度融合；必须先接入有效 ODOMETRY 速度）。改前记原值；改后飞 `maneuver_check`，看保持段 `vz_est` 是否回到 0 附近、配平是否归零。
3. 速度腿内 +3～7 cm：若要再压，`ALT_HOLD_K` 2→3 或加慢积分；注意 10 Hz 估计下的振荡。
4. 上机复核 `EKF2_MAG_TYPE` / `COM_ARM_EKF_YAW` 当前值（§5 只有 16:33 快照）。
5. 网页起飞/航点没有"按 Enter"这道人工确认（HTTP API 本来就没有），只在操作者在飞机旁时使用。
## 7. 本次改动的代码（接口层）

- `robot_sdk/owl/native.py`：`NativeControl`（默认后端）。20 Hz `PositionTarget` 流；起飞 = warm → 外来流实测 → OFFBOARD → arm → 参考高度 0.3 m/s 爬升；`goto/set_goal/move_by`（waypoint）；`set_velocity/stop_velocity`（body/world，deadman，低空不下行）；`land_smooth`（位置控制降到 ground+0.4 → AUTO.LAND）；常驻订阅 `/mavros/statustext/recv`（虽然本机 PX4 不发，代码保留以兼容）。
- `robot_sdk/owl/robot.py`、`server.py`（`POST/GET /velocity`、`/state` 带 velocity）、`client.py`（`velocity()`）、`web/teleop.html`（速度模式勾选，按住发 `/velocity`）、`deploy/owl/robot.json`。
- `flight_tests/flight_test.py`：**真机走 HTTP 服务**（`_HttpRobot`），机上只允许服务一个 setpoint 流；服务返回 409 时转成 `ControlError`，带 PX4 原话。`--sim` 仍直连 SDK。
- `flight_tests/flight_test.sh`：自动读 `~/uav_agent/token`。`FLIGHT_CONFIRM=YES` = 非交互的"按 Enter"替身（操作者仍须在飞机旁）。
- `sim/fake_ros.py`：新增 `SetMode/CommandBool` 服务、`statustext` 订阅；`tests/test_sdk.py` 49 个全绿。

## 8. 踩坑清单（速记）

- 两个进程各起一个 native setpoint 流 → 起飞被我们自己的"外来 setpoint 流"检测拦住。真机上只有服务能拥有流，脚本一律走 HTTP。
- `deploy_flat.sh` 曾用 `cmp telemetry.py <md5列表>` 判断 SDK 是否变化（永远不等 → 每次都重启服务）。已改成比较 md5 列表。
- `rosnode cleanup` 无 `-y`；陈旧节点注册无需清理。
- `rosservice call` 启动慢（rospy 初始化 2~3 s），限时脚本里用 rospy `ServiceProxy`。
- mavros 帧头是 10 字节，EVENT 的 id 在 payload 最前面——第一次按 `time,id` 顺序解出来全是递增的"时间戳"，白跑一轮。
- 读 FLOAT 参数别用 `.integer`。
- `apply_patch` 调用方式：`& "D:\nodejs\node_global\node_modules\@openai\codex\node_modules\@openai\codex-win32-x64\vendor\x86_64-pc-windows-msvc\bin\codex.exe" --codex-run-as-apply-patch ($patch -replace '"', '\"')`；**多 hunk 必须按文件顺序**，任一 hunk 匹配失败则整个文件不生效；超长含中文引号的 hunk 可能被拒绝，此时退回"精确字符串替换 + 每项计数断言"。

## 9. 2026-12-03 晚：起飞之后的三类问题与根因（真机验证）

### 9.1 起飞后原地打转 7 圈 —— yaw 变换差了 180°

- 现象：19:07 第 4 次起飞，解锁后机头持续旋转 ~7.1 圈/16 s；EKF 与 FAST-LIO 两个独立航向估计同步变化 → **物理打转**，不是估计翻转。白天当成"EKF 偏航翻转"去改 `EKF2_MAG_TYPE` 等参数，是在治幻影。
- 根因：`native.yaw_to_map` 照抄 TJK `frames.setpoint` 用了 `yaw + 3π/2`，而厂商 `mavros_controller.cpp::world2Map` 是 **`yaw + π/2`**。多出的 180° 让"保持航向"变成"转到反方向"；起飞循环末尾把目标冻结成当前航向后，目标永远在正后方 → PX4 偏航速率环饱和。
- 修复：`topics.YAW_WORLD_TO_MAP_RAD = π/2`、`world_yaw_to_map()/map_yaw_to_world()`，`native.yaw_to_map` 走它；`sim/fake_drone.py` 的逆变换原来硬编码 `-1.5π`，和 SDK 一起错、互相自洽，仿真永远测不出——已改为调用 `topics.map_yaw_to_world`。
- 地面验证（不解锁）：SDK 发出的 hold setpoint yaw == 飞控 `local_position/pose` 的 yaw（dyaw = 0.0；修前 180°）。坐标系事实：**`pose`(ENU) = `odom`(厂商 world) + 90°**；位置 `world_to_map = (-y, x, z)`。`_ekf_yaw_offset()` 发布时用实时 `s.yaw − s.heading` 修正，保证 API 的 yaw 永远是 world 系。
- 验证：19:47 起飞 0.2°→0.2°；20:18 yaw+ 腿 −3.3° → +41.7°，yaw− 回到 −6.8°。

### 9.2 偏航失控保护（`YAW_RUNAWAY_DPS=75`，窗口 ≥ 0.6 s）

- 没人下发 `yaw_rate`，但 1 s 窗口内航向平均转得太快 → 清 `_vel/_goal`、`_landing=True`、切 `AUTO.LAND`、`_wait` 抛 `SafetyError`；`hover()` 不会取消 runaway 的降落。
- **必须用窗口平均，不能用逐 tick 角速度**：估计 10–30 Hz、流 20 Hz，相邻 tick 常共用一个样本，逐 tick 会读到 0 把计时器清零。
- `logerr` 用 `getattr` 防御且放在切模式之后；仿真假 rospy 原本没有 `logerr`，已补。

### 9.3 `yaw_rate` 符号

- 真机 `+0.4 rad/s` 飞成了顺时针：`m.yaw_rate = -yaw_rate` 的负号是错的，mavros 自己做 ENU→NED 翻号，改为 `m.yaw_rate = yaw_rate`。速度模式 type_mask：带 `yaw_rate` 时 `IGNORE_YAW`，否则 `IGNORE_YAW_RATE`。
- mavros_msgs 1.17.0 位掩码：`IGNORE_YAW=1024`、`IGNORE_YAW_RATE=2048`（`FORCE=512`），**不是**老文档的 512/1024。记录器 `mask` 列：`2048`=位置保持，`2503`=速度+yaw 角，`1479`=速度+yaw_rate。

### 9.4 速度模式不保高度（`ALT_HOLD_K`）

- PX4 速度模式只保 `vz_est = 0`，而 `vz_est` 有偏（9.5），每条 1.5 s 腿爬 +0.18～0.35 m。`_tick` 速度分支在 `vz=0` 时加 `vz = clamp(2.0 × (z_ref − z), ±0.5)`（`z_ref` 在 `set_velocity` 记录），用户给了 `vz` 时不干预。真机：腿内爬升降到 +0.00～0.07 m。

### 9.5 保持段持续爬升 + "每腿追认"（最重要）

现象（用户肉眼 + 20:18 记录）：纯"起飞→悬停→降落"几乎不爬（20:01 垂直诊断 ±0.04 m）；一旦有水平运动，之后每个保持段都以 ~0.05 m/s 匀速爬、越爬越快后饱和；一套机动下来 +0.9 m 触发 ABORT。三层原因，按发现顺序：

1. **SDK 把爬升"追认"了**：`hover()`/deadman 把参考重置成**测量**位姿，`flight_test` 每条腿结束都调 `hover()` → 每条腿爬的 ~0.1 m 都成了新参考，PX4 永远看不到高度误差，一路 ratchet。修法：平飞腿（`vz=0`）共享一个**高度锁** `_z_lock`（第一条平飞腿的起始高度），deadman/`hover()` 的 z 参考用锁而不是测量值（`_hold_z()`）；`vz≠0` 腿、`goto`、起飞、降落清锁。语义：高度只在被明确要求时改变。
2. **配平在起飞爬升阶段被倒灌**（20:36 发现）：起飞时参考故意领先测量 0.2 m（`TAKEOFF_LEAD_M`），保持模式的配平积分把这当成"飞机偏低"，正向积到 +0.3 m → 第一条腿后飞机被指令飞到 1.38 m（+0.2 m）。修法：`_takeoff_climb` 期间不积分；配平只在保持模式（无 goal、非降落、已解锁 OFFBOARD、odom 新鲜）积分，跨腿保留，goal/起飞/降落清零，±1 m 限幅。
3. **飞控侧根因：EKF 垂速偏置**。20:36/20:43 记录里，保持段 z 平的时候 `vz_est = −0.10～−0.23 m/s`（它以为在下降）→ PX4 速度环往上顶 → 平衡点比参考高 ~0.12 m；速度腿 `vz_sp=0` 时同样往上顶（被 9.4 的 P 环压到 +0.05～0.07 m/腿）。配平稳定值 ≈ −0.10～−0.14 m 正好抵消。纯悬停不爬是因为偏置在第一次水平运动后才出现（疑似气压计受气流 / IMU 偏置状态影响）。
   - 排除项：外来流（`sp_hz` 全程 20）；PX4 没收到参考（`tgt_z ≈ sp_z`）；油门跑飞（`rc_mean` 保持段恒 ~690）；HTE 漂（`MPC_THR_HOVER` 飞前飞后 0.25）。
   - 想根治：`EKF2_EV_CTRL` 11→15（增加外部速度融合；必须先接入有效 ODOMETRY 速度），**未试、需批准**。
   - 连带修正：起飞"稳定"判据只看 `|vz|<0.1`，被同一偏置骗到 0.9 m 就停 → 加 `TAKEOFF_SETTLE_M`（先 0.1 仍压线停在 0.90，改 0.03 后停在 0.97）；起飞结束把 `_z_lock` 设成目标高度，后续 `hover()` 保持目标而不是"刚好停在哪"。

结果：20:43 整套机动（F/B/L/R/yaw±/升/降）无中止，z 全程 0.75～1.00 m，每个保持段回到锁；腿内仍有 +3～5 cm（9.5-3 残留），保持段拉回。

### 9.6 Waypoint 控制与网页控制台

- `flight_test.sh waypoint`（`waypoint_check.ps1`）：起飞 → `goto` 正前方 1 m（机体系按视觉航向换算成 world）→ 稳定 1.5 s 量误差 → `goto` 回起飞点 → `land_smooth`。真机 20:54：**前向 0.05 m / 回原点 0.06 m**，横向 0，高度 +0.01～0.03 m，航向变化 ≤0.2°；20:58：0.05 / 0.06 m。`goto` 在到达容差（`ARRIVE_M`）内即返回，参考继续滑向目标，所以"on arrival" 0.2～0.3 m 是正常的，看 settled。
- 服务端 op：`goto(x,y,z,yaw)`、`move_by(dx,dy,dz,frame=body|world)`、`set_goal`（非阻塞）、`return_home`、`rotate`、`set_yaw`、`set_gimbal`。
- 网页 `robot_sdk/web/teleop.html`（服务 `GET /` 每次读文件，scp 即生效）：相机 `/camera` 250 ms 轮询；状态/电量/离地高度；**起飞**（高度输入 0.5～2.5 m，默认 1.0）；键盘默认 teleop 模式（按键 → `/teleop`，carrot 目标），勾选"速度模式"后按住键 → `/velocity`（0.6 s deadman，松开 → `/goal/stop`）；**航点面板**：相对（机体系 前/左/上 → `move_by`）/ 绝对（world → `goto`）、"回到起飞点"（记起飞时位置）、"填入当前位置"；俯视 canvas（起飞点绿、航点红圈、60 s 轨迹蓝、机头箭头）；平稳降落 / 直接降落。页面没有"按 Enter"确认，HTTP API 本来就没有——只在操作者在飞机旁时用。
- 本机仿真同一页面：`python -m robot_sdk.sim.run_sim --port 8802 --token sim` → `http://127.0.0.1:8802/#token=sim`（假相机 + 运动学假飞机）。无头截图检查：`msedge --headless=new --screenshot=x.png --window-size=1500,980 URL`。
- 真机：`http://192.168.2.20:8801/#token=<token>`，token 在机上 `~/uav_agent/token`。

### 9.7 记录器与脚本（`D:\uav_runs\owl_fetch\`）

- `maneuver_check.ps1` / `waypoint_check.ps1`（→ `.sh`）：等 FAST-LIO → 部署 → 未解锁时 `rosnode kill /mavros_controller` + POSCTL → 重启服务（`/state` 要 `localisation_ok && vision_fresh`，否则不飞）→ 发布者检查 → 记录器 → `flight_test.sh <step>` → `server.log` 摘要 → 参数（飞前/飞后）→ 分析。
- CSV `/tmp/owl_rec_man2.csv` 列：`t, armed, mode, x, y, z(odom), ekf_yaw, lio_yaw, sp_yaw_rad, mask, sp_z(我们发的 z = hold.z + 配平), tgt_z(PX4 回显 setpoint_raw/target_local), vz_est(velocity_local), rc1..4(rc/out), sp_hz(最近 1 s setpoint 条数，20 = 只有我们)`。本地副本 `owl_rec_man2_2018/2036.csv`。
- `hover_check.ps1`：起飞→3 s 悬停→`land_smooth`；`vhold_diag.ps1`：经 HTTP 做固定参考悬停诊断；`lidar_now.sh`：雷达 hz / eth0 rx；`param_now.sh`：读参数。
- 服务：`python3 -u -m robot_sdk.server --config deploy/owl/robot.json`，`OWL_TOKEN=$(cat ~/uav_agent/token)`，HTTP `Authorization: Bearer`；**重启后不自启**。`/command {"op":...,"wait":true}` 实际 ~1 s 就返回 running，要自己 sleep。
- 厂商 `/mavros_controller` 开机即 100 Hz 发 setpoint，飞前 disarmed 时杀；`rosnode kill` 不清注册，`rostopic info` 会列出多个 `robot_sdk_owl_0_*`，只有 `ps -p` 活着的那个是真的。
- 降落触地瞬间航向估计会跳 20～40°（EKF 与 LIO 同步跳，是地面近距点云/磁航向重对齐），落地后的 yaw 不可信，不影响飞行。

### 9.8 雷达过热停摆

- 今天 3 次：开机 15～40 min 后 `/livox/lidar` 无数据（hz 空）、`eth0 rx 0 KB/s`，FAST-LIO 随之失去输入；只有整机断电能恢复（19:42 那次开机活了 60+ min）。用户判断是过热。
- 不加看门狗（用户决定：FAST-LIO 不需要）。上机先 `lidar_now`，长飞行前留足时间。

### 9.9 双网卡与 PowerShell 坑

- 双网卡：`Wi-Fi`→BHI-free、`Wi-Fi 3`→`owl3_ap-…`，`Wi-Fi 3` metric 120 保证默认路由走 BHI-free。`owl.ps1 -Mode dual` 全程不碰 Wi-Fi；单网卡仍用 `auto`/`switch`。`-Script` 必须**绝对路径**（.NET cwd 不跟 `Set-Location`）。`netsh wlan show networks` 扫不到 AP，`netsh wlan connect name=owl3_ap-… interface="Wi-Fi 3"` 直接连；无人机重启后 `Wi-Fi 3` 常常要手动连一次。
- PS 5.1 给原生 exe 传参时会**吃掉内层双引号**：`ssh host 'pgrep -af "a|b"'` 到远端变成 `pgrep -af a|b` → `|` 成了管道，报 `b: command not found`。复杂远程命令一律写成 `.sh` 经 `owl.ps1` 跑。PowerShell 里 `[IO.File]::WriteAllText($p, $t, (New-Object System.Text.UTF8Encoding $false))` 结尾括号别多写（本文两次因此整段没执行）。
- `test_keyboard_up_and_down_and_yaw` 的 yaw 阈值（−0.2 rad）整套跑时有时差 0.02（−0.1814）不达标，单跑/再跑一遍能过，与高度改动无关。