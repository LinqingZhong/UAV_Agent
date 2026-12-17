# Go2 端侧接近与预览

基线为 `d7dcd9f`。仅在 Go2 静态目标的最后一个接近航点传递目标坐标。FAR 和 local planner 继续负责规划路径。机载网关限制平移、转速和控制权。独立转向仍执行原有扫掠、漂移和停稳检查。

## 连续搜索实验

以 `d0f7ef2` 为对照。仅在 Go2 实机任务的 `live_worker.Search` 启用。沿用现有网关和 ROS 航点执行器，实机任务仍由操作员从界面提交。

- `moving_observation` 在距搜索航点 0.85 至 1.35 米时最多触发一次。候选可提示保留朝向，运动帧不计入确认。观察点停止转发运动指令、低速且位姿稳定时，提前处理一张新图。相机缓存早于稳定窗口、里程计中断或位姿变化时丢弃，最多再尝试一次。只有收到成功回执且位姿仍一致时才复用。最终匹配仍需两个不同的静止图像通过原复核。
- `view_preplanned` 在视觉检测期间用地图副本估算下一视点。`preplan_validated` 表示最新地图和当前位姿仍支持同一首选点，可按覆盖优先级选择。侧向换位和目标接近沿用原逻辑。
- 大角度转向保留 75° 检查点。近期扫视帧覆盖该方向、没有候选和疑义且漂移余量足够时，`scan_continued` 表示省去一次重复检测。保留原有停车和防碰检查。
- 已观察方向的搜索回退点、返航中间点可以和下一航点组成同一个任务。两段都需要地面支撑和足够净空，第二段按执行器默认的 0.30 米通过半径预留距离。修改执行器通过半径时需同步修改校验。发出任务前复查失败可退回逐点执行。发出后若回执异常，不自动重发。接近目标和最终返航仍检查停稳。
- 界面在“决策与执行”中展示带框的识别取样帧，最多保留 4 秒。实时 RGB 保持独立。对照测试重点记录 `settling_reused`、`transit_planned`、`transit_fallback`、实际到点回执、连续静止超过 3 秒的次数与总时长、误检漏检和返航误差。

## 安装可选的路径跟踪器

在 Jetson 的独立发布目录中构建。先加载与现有规划服务相同的 Unitree 和 autonomy 环境。脚本校验上游源码哈希，只编译私有副本里的 pathFollower。目标目录必须是尚未创建的绝对路径。

```bash
source ~/unitree_ros2/setup.sh
source ~/autonomy_stack_go2/install/setup.bash
patches=robot/robot_sdk/unitree/go2_waypoint_executor/patches
bash "$patches/build_approach_follower.sh" \
    "$HOME/autonomy_stack_go2/src/base_autonomy/local_planner" \
    "$PWD/approach_overlay"
export GO2_APPROACH_OVERLAY="$PWD/approach_overlay"
```

只给该发布的 planner 启动脚本设置 `GO2_APPROACH_OVERLAY`。用进程的实际可执行文件路径和 ROS 的 `approach_target` 发布、订阅计数验证加载。未加载时沿用普通跟踪和停车后对准。切换版本前确认无活动任务、无遥控接管且底盘静止。回滚时将所有组件切回同一旧发布。

## 验证

- 静态目标选点评价停车余量、视线和预期转角。停稳后若旋转余量偏小，可在原有航段预算内另选一次有地面支撑的近邻点。触发保护后禁止自动重试转向。
- 仅在前进行驶的最后 0.15 至 0.85 米，且当前位置与终点都通过扫掠检查时发送短时提示。按里程计时钟计，提示在 220 毫秒后失效。航点回执的 `heading_hints` 表示发送次数，实际效果用里程计和 `approach_alignment` 复核。
- 观察点只对本任务主动发起的停车处理 ROS 成功与取消重叠，检查任务和目标标识、遗漏航点、停稳位置及底盘状态。外部取消、保护停止和异常终态仍会中止。
- 转向中的图像仅作方向提示。队列同时保留一张推理中和一张最新候选图。统计 `turn_frame_superseded` 和静止复核结果，关注小目标漏检。
- Jetson 模式仅缩小普通 RGB 预览。雷达叠加和模型保留原图。页面显示不同预览图片的到达帧率、HTTP 请求耗时和状态更新时间。画面过期时不能依据上次画面判断当前位置。
