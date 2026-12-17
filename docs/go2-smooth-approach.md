# Go2 端侧接近与预览

基线为 `d7dcd9f`。仅在 Go2 静态目标的最后一个接近航点传递目标坐标。FAR 和 local planner 继续负责规划路径。机载网关限制平移、转速和控制权。独立转向仍执行原有扫掠、漂移和停稳检查。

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
