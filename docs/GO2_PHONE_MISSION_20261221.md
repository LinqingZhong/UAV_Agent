# Go2 手机热点实测与避障验收 · 2026-12-21

本轮只调整 Go2。无人机参数保持不变。实测结束后机器狗停稳，底盘控制权已释放，部署清单保留 `allow_motion: false`。[15 时 27 分只读复核](../outputs/go2_large_test_20261221_130827/wireless_1353/last_readonly.json)电量 44%，最高关节温度 51°C，原厂避障和雷达均正常，未执行运动。手机热点使用临时连接，热点断开或重启后要复核 SSH 地址。

[交互轨迹与照片](../outputs/go2_large_test_20261221_130827/wireless_1353/Go2_report.html) · [机器狗专用指令和参数](../robot/deploy/go2/README.md) · [状态请求统计](../outputs/go2_large_test_20261221_130827/wireless_1353/phone_metrics.json)

## 实机记录

| 项目 | 实测结果 | 证据 |
| --- | --- | --- |
| 完整往返 | 1.32 米航点停车时偏差 3.45 厘米、1.51°。绿色树两帧确认后拍照，自动返回本趟起点，里程计偏差 5.99 厘米、1.41°。重载起点地图估计约 6.3 厘米、5.3° | [任务](../outputs/go2_large_test_20261221_130827/wireless_1353/phone_trip04/trip/result.json) · [重定位](../outputs/go2_large_test_20261221_130827/wireless_1353/phone_trip04/relocalize/result.json) · [地图](../maps/survey/GO2_Trip_20261221_145644.uavmap) |
| 区域建图与搜索 | 机身中心限于起点前 1.8 米、后 0.22 米、左右各 0.6 米。原地双帧确认树，区域内 242 个已知格。连续 3 次复查无可用新视点，未额外行走。尚未测量树的三维位置 | [结果](../outputs/go2_large_test_20261221_130827/wireless_1353/bounded04/trip/result.json) · [地图](../maps/survey/Go2_Area_20261221_150846.uavmap) |
| 全局建图试跑 | 两个自主航点停车偏差 4.81、4.65 厘米。估计已观测面积从 14.19 增至 18.40 平方米。达到本次两步预算时仍有 45 个候选视点，标记未完成并自动返程，里程计偏差 4.81 厘米、0.29° | [结果](../outputs/go2_large_test_20261221_130827/wireless_1353/global01/trip/result.json) · [部分地图](../maps/survey/Go2_Global_20261221_150937.uavmap) |
| 提速 | 直线指令峰值 1.00 m/s，里程计峰值 0.764 m/s，原厂运动状态峰值 0.739 m/s。1.95 米任务中途因近身占用停车，未到终点。完整往返中角速度实测峰值 43.56°/s | [提速记录](../outputs/go2_large_test_20261221_130827/wireless_1353/faster01/telemetry.jsonl) |
| 避障 | 实机已验证不可达目标拦截、运行中刹停，以及最多 3 次重规划后中止。实机仍未走完一条前方 5 米的绕障路线 | [实机重规划](../outputs/go2_large_test_20261221_130827/wireless_1353/phone_trip03/telemetry.jsonl) · [占用拦截](../outputs/go2_large_test_20261221_130827/wireless_1353/scope_start/previews.json) |

19 段手机热点任务合计约 571 秒，2,591 次状态请求，记录到 0 次请求失败。往返延迟中位数 78 ms、P95 188 ms、P99 297 ms、最大值 593 ms，包含 SDK 处理。期间一次原厂避障或 MCF 状态未确认，系统停车，重新连接后恢复。状态请求统计不能代表无线链路零丢包。

## 长时间定位偏差

原始参照为 [14 时 17 分起点地图](../maps/survey/GO2_Start_20261221_141724.uavmap)。经过约一小时多次转向，按旧里程计坐标回位后，停车读数约差 4.8 厘米，但照片明显不一致。使用离地结构、上下高度分层比对，估计当时偏差约 28 厘米、42.8°。按两份起点地图一致的方向做一次低速相对航点与左转修正。最终照片与原始视角接近，估计仍偏前 18.75 厘米、偏右 6.25 厘米，合计约 20 厘米、1.6°。后方覆盖不足，未继续盲退。栅格分辨率 6.25 厘米，结果没有外部真值。

[起点照片](../outputs/go2_large_test_20261221_130827/wireless_1353/ap_150/before.jpg) · [修正前配准](../outputs/go2_large_test_20261221_130827/wireless_1353/realhomecheck/home_check.json) · [修正后配准](../outputs/go2_large_test_20261221_130827/wireless_1353/final_aligned/home_check.json) · [最终照片](../outputs/go2_large_test_20261221_130827/wireless_1353/final_aligned/front.jpg)

后续返程报告增加 `lidar_home_check`，点云匹配仅作复核。该检查已用本轮实测点云回放验证，未在修改后的新实机往返中再测试。长时间任务仍需独立复核起点，尚未实现持续修正漂移的全局定位。

## 仿真与回归

- 5 米场景在前方 1.8 至 2.5 米放置宽 1 米的箱体。机器狗经过 7 个航点，绕行时最大横向偏移 0.95 米，抵达 (5, 0)，无净空违规。[仿真记录](../outputs/go2_large_test_20261221_130827/wireless_1353/sim5m.txt)
- 房间内全局建图自主执行 19 个航点，连续 3 次扫描无未访问的可用视点后回位。该停止条件只覆盖当前可观测、可到达的空间。[全局记录](../outputs/go2_large_test_20261221_130827/wireless_1353/sim2.txt)
- 机器狗、混合机队、网页和地图回归共 155 项测试、57 个子测试通过。[测试结果](../outputs/go2_large_test_20261221_130827/wireless_1353/final_suite.txt)
