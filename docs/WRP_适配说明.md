# WRP 室内 agent → real_uav_agent 适配说明

本分支：`wrp-indoor-adapt`（基于 LinqingZhong/UAV_Agent，已推送；服务器副本 `/shared2/wrp_uav/real_uav_agent`）。
结果目录：`/shared2/wrp_uav/results/real_agent/`。

## 1. 结论

| 任务（AirSim，室内基准，real agent 跑） | 结果 |
|---|---|
| 小车围捕（2 机，不限时，上限 900 s） | **10/10**，用时 57–98 s，中位数 62 s |
| 小车围捕（2 机，120 s） | **7/7**，用时 41–77 s |
| 工具箱搜索（1 机，不限时，上限 900 s） | **10/10**，用时 97–584 s，中位数 286 s（版本演进见 §7） |
| 工具箱搜索（1 机，180 s） | **4/10**，用时 124–156 s；我们原版 agent 在同一任务是 10/15。原因见 §5 |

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

**围捕 120 s 7/7，不限时 10/10**：云端从任务原文读出半径、夹角、高度、保持时间；两机起飞后原地转找 ArUco 标记，
用同帧深度定位小车，共享一条轴分两侧占位，规划器绕障；编队到位后停取图像、按预测轨迹保持，避免拖慢仿真采样。
不限时的 10 轮都在 98 s 内完成，其中 2 轮第一次保持没被评测认可，调整后重试成功。

**180 s 搜索 4/10**（不限时 10/10）。限时失败的几轮里，建图 + 家具巡视在 6 轮中有 4 轮占了 80–120 s，剩下的时间不够接近拍照。
它的 harness 每一步都要"到点、停稳、观察、判断"，加上云端每次 4–5 s，一个观察循环约 10 s。
可改进：限时任务按截止时间分配巡视预算、先看最近的家具；普查用精简输出；目标框够大时合并检测与复核。

## 6. 运行

```bash
cd /shared2/wrp_uav/bench_1204
export PYTHONPATH=$PWD:/shared2/wrp_uav/real_uav_agent/src:/shared2/wrp_uav/real_uav_agent/robot
python -m uav_agent.airsim_run encircle --case indoor_encirclement[_unlimited] --port 59241 --gpu 1 --rounds 3 --output OUT
python -m uav_agent.airsim_run mission  --case indoor_toolbox_search --port 59231 --gpu 0 \
       --cloud-vision-url http://127.0.0.1:18000/v1 --rounds 3 --output OUT
python -m uav_agent.airsim_run nav-test --port 59231 --gpu 0 --obstacle [--ground 0.35] --output OUT
python -m uav_agent simulate --scene toolbox-a --map-limited --exploration-strategy frontier \
       --edge-model /data/wrp/models/InternVL3_5-1B-HF --cloud-vision-url http://127.0.0.1:18000/v1 \
       --instruction "Fly to the yellow toolbox with a black handle and take a photo, then return to the starting point and land."
```
它原有的 148 个单元测试在改动后仍全部通过。

## 7. 不限时用例与搜索版本演进

不限时用例只在基准快照 `bench_1204` 里新增，主仓库未改：
`indoor_toolbox_search_unlimited`、`indoor_encirclement_unlimited`（deadline 改为 900 s；围捕任务文本去掉"限时 120 秒"）。

| 版本（每版 10 轮，不限时搜索） | 新增内容 | 成功 |
|---|---|---|
| 基础适配 | 云端检测 + 建图前置 + 近距复核 | 4/10 |
| + 家具巡视 | 从 LiDAR 地图聚类出家具，逐个近看 | 7/10 |
| + 拍照距离对齐、深度直飞 | 按相机深度 ≤ 1.6 m 取图；深度定位后一段直飞到拍照位 | 8/10 |
| 当前版 | + 干扰物按位置排除、目标方位保留 20 s | **10/10** |

排查中修掉的对齐问题：拍照步骤要求目标完整入画（`--partial-outline` 可关）；评测按机体中心计距离，相机在机体前 0.5 m；
评测器在相机转动后的第一帧检测可能过期，拍照后多保持 3 帧。
