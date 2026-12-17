# WRP 室内 agent → real_uav_agent 适配说明

本文保留早期适配记录。当前运行方法和 Web 配置见 [WRP 室内搜索与仿真回归](WRP_INDOOR.md)，后续实验结果见[阶段进展](阶段进展.md)。

本分支：`wrp-indoor-adapt`（基于 LinqingZhong/UAV_Agent，仅本地与服务器 `/shared2/wrp_uav/real_uav_agent`，未推送）。
结果目录：`/shared2/wrp_uav/results/real_agent/`。

## 1. 结论

| 任务（AirSim，室内基准，real agent 跑） | 结果 |
|---|---|
| 小车围捕（2 机，120 s） | **7/7**，用时 41–77 s |
| 工具箱搜索（1 机，不限时，上限 900 s） | **4/10**，成功用时 203 / 234 / 303 / 410 s |
| 工具箱搜索（1 机，180 s） | **3/36**（最近 10 批）；我们原版 agent 在同一任务是 10/15。原因见 §5 |

| 你提的三点 | 状态 |
|---|---|
| 1. 从雷达点云建图（不用预知地图） | 室内：已做，地图只来自仿真 LiDAR；室外：建图模块和验证已做，未接进室外任务（§3.1） |
| 2. 实时点云更新地图，规划路线附近突然出现障碍要能避开 | 已做，实测见 §4 |
| 3. 地面本体（只能绕行）+ EGO planner backend | 已做：仿真里实现 `ego_planner` 语义的 backend，带地面模式（固定高度、只绕行） |

## 2. 两套系统怎么对应

real_uav_agent 的结构：System 0（机上 SDK，HTTP 接口）→ System 1（本地 1B 解析指令、选视点、识别）→ 可选 System 2（云端）。
我们的室内工作放进它的扩展位，不改它的主流程：

| 我们的做法 | 放到哪里 |
|---|---|
| 建图前置技能 `map_room` | 新技能 `map_area`：有找物/拍照步骤时自动插在第一个探索步骤前；探索走它原有的 frontier 逻辑，每个视点存关键帧 |
| 云端关键帧普查（Qwen3.8 框出物体、报各部件颜色，程序判断是否符合） | `cloud_vision.CloudVisionDetector`，填进它的 open-vocabulary 检测接口；匹配结果写进它的 semantic sightings，复用它的"回到看见过的视点再接近"流程 |
| 近距云端复核（部件看不到就判 unknown，不许猜） | 接受照片前的 `_final_check`；被否的物体位置记黑名单，接着去下一个候选 |
| 任务文本理解（云端） | `normalize_instruction`：把基准任务原文改写成它的指令语法（它的解析器拒收原文） |
| 两机围捕 | 新的 team 技能 `encircle.py`（它的指令模式只支持单机） |
| 仿真接入 | `airsim_robot.py`：按它的 SDK 接口（state/camera/local_map/goal/command）实现 AirSim 版 System 0 |

它的 1B 是/否判断会接受颜色相近的干扰物。在它自带的 2D 仿真里加了"工具箱 + 干扰物"场景（`--scene toolbox-a..d`）：

| 2D 仿真 | 拍对目标 | 拍了干扰物 |
|---|---|---|
| 原版 | 2/5 | 2/5 |
| 加云端检测 + 建图前置（较早一版） | 2/4 | 0/4 |
| 最终版（再加近距复核等） | 0/4 | 0/4（拍照步骤超出动作预算，未查明） |

## 3. 三点要求

### 3.1 雷达点云建图
- 室内（`scripts/launch_indoor_search.py`，`INDOOR_LIDAR=1`）：给每架机加了按 OWL 的 Livox MID360 设置的仿真 LiDAR（360°，−7°~+52°，10 Hz）。
  `VoxelMap` 用每帧点云做体素占据（0.1 m），沿射线清空自由空间，所以挪走的障碍会被清掉、新出现的会被加上。
  地面高度靠落地标定（触地高度 + 8 cm）。实测把一个 0.6 m 方块放进视野，地图边界误差在一个体素内。
- 室外（Town01，`scripts/launch_town01.py`，`UAV_LIDAR=1`）：`agent/lidar_dsm.py` 用点云在线生成和原 DSM 同接口的高程图。
  发现：**MID360 只能往下看 7°，在 25 m 高度要 200 m 外才看得到地面，等于看不到脚下**。换成下倾 LiDAR（−60°~+10°）后，
  一圈 160 s 覆盖任务区 60%；和预置 DSM 比，逐格平均高程 66% 在 3 m 内（有约 2 m 的系统偏差）。
  没接进室外四机任务：需要先把转场高度逻辑改成"未知格按巡航高度飞"，并重跑整套室外评测，这次先聚焦室内。

### 3.2 实时更新与临时障碍
`AirSimWorld` 每 0.1 s：读点云 → 更新地图 → 检查当前路径前 2 m 和下一秒的运动是否被新障碍挡住 → 挡住就先刹车再重规划。
另外：被遮挡的背面按障碍处理（"阴影"），卡住会加大余量重规划。

### 3.3 地面本体与 EGO backend
- backend 对外报告 `ego_planner`，语义和它的 SDK 一致：收一个目标点，自己在实时地图上规划、跟踪、到达后报 `arrived`；
  它的 harness 因此可以发长航段（和真机 EGO 返航一样）。
- 地面模式（`--ground 0.3`）：机体固定高度，规划层取 0.08–0.75 m 整个车身高度，障碍只能绕。
  做不到的部分：AirSim 室内场景里没有轮式车，地面模式是用无人机固定低高度模拟，碰撞体是无人机外形。

## 4. 导航实测（只用点云地图，飞行中把 0.6×0.6×2.2 m 方块放到前方航线上）

| 场景 | 结果 |
|---|---|
| 搜索场景，无人机（标准 AirSim 机型，翼展约 1.3 m） | 3/3 绕开并到达，无碰撞 |
| 围捕场景，无人机（0.4 m 机型） | 3/3 绕开并到达，无碰撞 |
| 围捕场景，地面模式，空旷侧目标 | 2/2 绕开并到达，无碰撞，高度保持 ±3 cm |
| 地面模式，障碍密集侧 / 搜索场景（车身 1.3 m） | 报"无可行路径"，未碰撞（缝隙确实比车身窄） |

调通过程中修掉的问题（都在代码里有注释）：雷达位姿要用扫描自带的位姿；楼层高度不能从 MID360 点云估（看不到脚下）；
规划余量要按真实机身；新航线急转弯前要先刹车。

## 5. 室内任务实测（real agent）

**围捕 7/7**：云端从任务原文读出半径、夹角、高度、保持时间；两机起飞后原地转找 ArUco 标记，用同帧深度定位小车，
共享一条轴分两侧占位，规划器绕障；编队到位后停取图像、按预测轨迹保持，避免拖慢仿真采样。

**搜索偏低**。最后一版已经能在远处识别并排除干扰物（5 轮都排除了桌下的 黄壳蓝柄），但在时限内找到真目标的次数很少。主要原因：
1. 时间：它的 harness 每一步都要"到点、停稳、观察、判断"，加上云端每次 4–8 s，一个观察循环 10–15 s；180 s 里建图占 40–60 s，剩余只够 6–8 个循环。
2. 云端在远处会把桌下 黄壳蓝柄 干扰物的提手看成黑色，agent 会先去追它；近距复核能挡住拍错，但时间已经花掉。
3. 桌下的物体从 1.3 m 高度靠近时会被桌面挡住；我们原版 agent 有"低视角"检查，它的 harness 没有。

## 6. 运行

```bash
cd /shared2/wrp_uav/bench_1204
export PYTHONPATH=$PWD:/shared2/wrp_uav/real_uav_agent/src:/shared2/wrp_uav/real_uav_agent/robot
python -m uav_agent.airsim_run encircle --case indoor_encirclement --port 59241 --gpu 1 --rounds 3 --output OUT
python -m uav_agent.airsim_run mission  --case indoor_toolbox_search --port 59231 --gpu 0 \
       --cloud-vision-url http://127.0.0.1:18000/v1 --rounds 3 --output OUT
python -m uav_agent.airsim_run nav-test --port 59231 --gpu 0 --obstacle [--ground 0.35] --output OUT
python -m uav_agent simulate --scene toolbox-a --map-limited --exploration-strategy frontier \
       --edge-model /data/wrp/models/InternVL3_5-1B-HF --cloud-vision-url http://127.0.0.1:18000/v1 \
       --instruction "Fly to the yellow toolbox with a black handle and take a photo, then return to the starting point and land."
```
它原有的 148 个单元测试在改动后仍全部通过。

## 7. 不限时搜索（case `indoor_toolbox_search_unlimited`，只把 deadline 改为 900 s）

4/10 成功（203–410 s）。6 次失败：
- 5 次到 800 s 左右仍未找到：建图后再也没有确认到真目标（它在东北角桌上，前沿探索从较远处看过去，目标太小，云端认不出）；
  其中 1 次在 0.7 m 处近距复核把真目标误判成黑壳并拉黑（已修：目标几乎占满画面时不再拉黑）。
- 1 次前沿探索判定"可达视点已用尽"（342 s）就结束了，同样没见到真目标。
- 排查中修掉一处对齐问题：它的拍照步骤默认允许目标被画面边缘截断，基准要求目标完整入画；现在对拍照步骤要求完整轮廓（`--partial-outline` 可关）。
