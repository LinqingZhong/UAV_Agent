# flight_tests/ — 真机测试脚本（机上 `~/uav_agent/tests/`）

`bash deploy/owl/deploy.sh mty` 会把这里推到无人机 `~/uav_agent/tests/`。全部通过 SDK（`~/uav_agent/sdk`），
不直接发 ROS 话题。机上目录：`~/uav_agent/{sdk,tests,logs}`，以后要传的文件都放这个项目目录下。

| 命令（机上） | 做什么 | 起飞 |
|---|---|---|
| `bash ~/uav_agent/tests/read_only_check.sh` | 厂商栈节点、`/control` 与 `/mavros/setpoint_raw/local` 的发布者、Captain 参数、其他 agent、SDK 门禁 | 否，什么都不发 |
| `bash ~/uav_agent/tests/flight_test.sh check` | 只跑 SDK 门禁：Captain 在线 / odom 新鲜 / 电量 / 相机；遥控器没开只给 WARN | 否 |
| `ssh -t … bash ~/uav_agent/tests/flight_test.sh takeoff` | 起飞 1.0 m → 悬停 3 s 看漂移 → 平稳降落 | 是 |
| `... flight_test.sh nudge` | 起飞 → 按住 W 0.5 s（和网页同一条 teleop 链路）→ 看前进距离 → 平稳降落 | 是 |
| `... flight_test.sh rotate` | 起飞 → 左转 30° → 平稳降落 | 是 |
| `... flight_test.sh all` | 一次飞行：起飞 + 悬停 + W + 左转 + 平稳降落 | 是 |
| `bash ~/uav_agent/tests/flight_test.sh hover` / `land_smooth` | 已经在空中时悬停 / 平稳降落（不受门禁限制） | 不起飞，只收尾 |

规则
- 飞行步骤的启动信号**二选一**：遥控器在线（`rc_ok`），或遥控器没开时操作者在终端**按 Enter** 确认
  （输入别的 / Ctrl-C 取消；**30 s 不按也取消**，免得本机一直挂在无人机 AP 上）。两者都没有 → 拒绝、什么都不发。
  按 Enter 需要真终端：`ssh -t`；非交互会话按不了，就等于拒绝。
- 自动化/调试：`FLIGHT_CONFIRM=YES` 等价于"已按 Enter"（`FLIGHT_CONFIRM=YES bash ~/uav_agent/tests/flight_test.sh takeoff`，
  或从本机经 `owl.ps1` 非交互地跑），但人仍必须在飞机旁边。
- 试飞脚本跟随机上 HTTP 服务选择的后端。`ego_planner` 同样接受 `FLIGHT_CONFIRM=YES`，并额外检查 EGO 心跳、点云和飞控的地面状态。该变量只在当前试飞脚本进程中生效，PX4 仍按自己的条件决定是否解锁。
- `--dry-run`：飞行步骤只走门禁 + 倒数，**不发任何运动指令**，用来非交互地验证整条路径。
- `ssh -t` 断链（本机切走 Wi-Fi）时远端脚本不会被 SIGHUP 杀掉：它忽略 SIGHUP、输出写不进去也不崩，
  继续把计划飞完并 `land_smooth`；所以断链不会让飞机悬停在空中等人。
- 门禁通过后倒数 3 s 再动，这时 Ctrl-C 还来得及。
- 每个飞行步骤**先过门禁**（Captain 订阅 `/control`、odom 新鲜、电量 ≥ 30%、在地面未解锁，加上上面的启动信号），
  **结尾一定 `land_smooth`**——成功、报错、Ctrl-C 都会降；脚本本身挂掉飞机也不会一直悬停。
- 门禁会打印**地面参考 z**（起飞时的 odom z）：厂商估计的 z 会漂（台架上 50 分钟漂了 1.7 m，飞机没动），
  所以 SDK 的平稳降落、键盘高度上下限都相对地面参考，不看 world z=0；遥测行里的 `agl` 是离地高度。
- 定位门禁 = odom 新鲜 **且** 位置在 ±30 m 内 **且** 最近 2 s 没有跳变（跳变：相邻两帧 > 0.5 m 或偏航 > 45°）。FAIL 时直接打印原因
  （`odom stale` / `estimate diverged` / `odom jump`）。**估计发散时（比如 pos 到 -1e6）不要飞**：重启厂商栈（`~/visquad.sh`）或整机断电重启，
  再跑 `read_only_check.sh` 看位置回到原点附近、观察几分钟。
- 每步都打印遥测（位置/偏航/模式/解锁/`landed`=PX4 land detector/电量/定位/遥控器），`takeoff` 看 `hold_check` 的最大漂移，
  `nudge` 看机体坐标系的前进距离，`rotate` 看偏航前后值。
- 遥控器全程在手，随时切 POSCTL 接管；场地清空、桨叶附近无人。

本机先验脚本本身（运动学假无人机，不碰 ROS）：

```powershell
cd D:\UAV_agent\robot
$env:PYTHONPATH='D:\UAV_agent\robot'
python flight_tests/flight_test.py --sim check
python flight_tests/flight_test.py --sim all
```
