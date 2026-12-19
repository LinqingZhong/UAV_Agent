# Go2 自然语言任务部署

在启动服务时选择推理位置。两种方式共用 `multi.html`、任务预览和确认流程。页面的 **Agent 任务** 栏显示当前服务的推理位置。切换前先确认任务已结束、机器狗已停稳，退出旧的任务服务。不要让两个服务同时控制同一台机器狗。

| | 笔记本推理 | 端侧推理 · Jetson |
|---|---|---|
| 任务服务启动位置 | 笔记本，`--live-input --far-ssh user@host` | Go2，`--jetson JOINT_DIR` |
| 指令解析、视觉推理、任务调度 | 笔记本 GPU | Jetson GPU |
| 相机、雷达、FAR、局部规划和执行器 | Go2 | Go2 |
| 笔记本需要 | Python、模型、SDK 令牌、SSH 和浏览器 | SSH 和浏览器 |
| 端口转发 | SDK 8810 | 页面 8785 |
| 示例页面 | [笔记本 8775](http://127.0.0.1:8775/multi.html) | [端侧 8785](http://127.0.0.1:8785/multi.html) |

两种方式均需先按 [Go2 SDK 安装与接入](../README.md) 配好机载环境，确认网关、规划器和底盘桥状态。下文只启动任务服务，不启动底盘，也不会自动提交运动任务。命令从完整仓库根目录执行。单独的 SDK 发布包不包含 Agent 源码。

## 笔记本推理

沿用 [Windows 工作站环境](../../../../src/uav_agent/README.md#workstation-monitor)，包括模型 `D:/models/InternVL3_5-1B-HF`。按 SDK 指南配置 `.venv/unitree.token`，在第一个 PowerShell 窗口建立 SDK 转发。

```powershell
$go2 = Read-Host '机器狗 SSH 目标，例如 unitree@主机名'
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8810:127.0.0.1:8810 $go2
```

保持转发，在第二个 PowerShell 窗口激活 Agent 环境，使用同一个 SSH 目标。后台进程需要能够独立登录。

```powershell
$env:PYTHONPATH = 'src;robot'
$go2 = Read-Host '机器狗 SSH 目标'
New-Item -ItemType Directory -Force -Path outputs/tree-check | Out-Null
python -m uav_agent.unitree.watch --live-input --far-ssh $go2 --port 8775
```

打开 8775 页面，确认显示 **笔记本推理**。该入口使用原来的 Transformers 推理路径，不加载 Jetson 原生库。

## 端侧推理

### 1. 在 Go2 上核对依赖

沿用已配置的 Jetson Orin 环境和本机 SDK 令牌 `~/uav_agent/unitree.token`。Python 环境需具备 CUDA 版 PyTorch、Transformers、Accelerate 和 Pillow。脚本默认使用 `~/anaconda3/envs/vlm_bench/bin/python`，可通过 `GO2_PYTHON` 覆盖。

| 路径 | 所需内容 |
|---|---|
| `GO2_LAB`，默认 `~/go2-onboard-lab` | `InternVL3_5-1B-HF/` 完整本地检查点和处理器 |
| `$GO2_LAB/current/bin/` | 同一构建的 llama.cpp、mtmd 和 ggml 动态库 |
| `$GO2_LAB/current/trt/` | 已部署的 TensorRT 8.5 运行库 `libgo2trt.so` |
| `GO2_JOINT`，默认 `$GO2_LAB/current/runs/joint-KJNLh2Ap` | `pre.plan`、`post.plan`、`attn.so` |
| `$GO2_JOINT/both/` | `bridge.so` 和 `InternVL3_5-1B-Q8_0.gguf` |

仓库不分发权重、令牌、动态库或 TensorRT 引擎。新设备需要另行准备兼容的部署资产。计划文件须匹配设备与 TensorRT 版本。如需从源码编译桥接和融合算子，见 [Orin NX 构建说明](native/README.md)。

### 2. 在 Go2 启动服务

```bash
bash robot/deploy/unitree/edge-demo/serve.sh
```

脚本配置动态库路径并执行 `python -m uav_agent.unitree.watch --jetson "$GO2_JOINT" --port 8785`。如需更换资源目录，可在运行脚本前设置上表环境变量。令牌路径可通过脚本参数 `--token-file /path/to/unitree.token` 指定。

启动时会比较视觉首层输出，用空白图预热，再检查指令解析。看到 `Go2 Jetson ready` 后检查网关连接和页面状态。缺少资源或校验失败时启动会报错，不会自动切换到笔记本。单独的 `--onboard-model PATH` 用于 Transformers 检查点，界面会显示 **端侧推理 · Transformers**，不启用这套加速引擎。

### 3. 在笔记本连接页面

```powershell
$go2 = Read-Host '机器狗 SSH 目标'
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8785:127.0.0.1:8785 $go2
```

打开 8785 页面，确认显示 **端侧推理 · Jetson**。笔记本只负责指令输入和可视化。保留 SSH 窗口和机载服务进程。关闭浏览器或断开转发不会取消任务。两种部署均需在页面预览并确认后才执行。任务目录 `outputs/tree-check/<任务编号>/` 位于启动任务服务的设备上。

### 4. 验证推理路径

端侧使用单图块 FP16 视觉编码、融合 Attention 和 Q8_0 语言模型。先判断有无，命中后用同帧图像前缀定位，再单独编码裁剪图复核。换帧后重新编码。短输出和坐标分隔符验证由原生桥接层完成。查看机载 `outputs/tree-check/visual.jsonl` 中的 `seconds` 和 `calls` 下的 `vision_s`、`first_s`、`decode_s`、`cached`。每次启动的前两次检测用于预热，统计实际任务时需排除。首 token 用时已包含视觉编码。

2026-12-16 在同一台 Orin NX 上分别预热旧部署和本分支的原生构建，各回放相同的 17 张图一次。两版的 9 次未命中、8 次命中和 8 个原始定位框逐帧一致。

| 单次检测平均耗时 | 原机载部署 | 本分支 |
|---|---:|---:|
| 未命中 | 0.478 s | 0.486 s |
| 命中并完成裁剪复核 | 1.289 s | 1.283 s |
| 全部图片 | 0.860 s | 0.861 s |

计时范围为预热后的 `model.detect`，不含采图、跨帧校正、雷达投影、规划和运动。本次只验证版本一致性，没有独立标注准确率。另通过隔离网关从笔记本预览了“寻找绿色假树，靠近后返回起点”，未启动底盘或执行实机路线。

## 当前实机规划器与回退

推理位置与 FAR 版本独立。常规安装见 [SDK 指南](../README.md) 和 [精确航点说明](../../../robot_sdk/unitree/README.md#精确航点)。以下入口依赖同一发布目录下的 `workspace`、`executor/install` 和 `far_ws/install`。请勿在仓库源码目录直接运行这两个组件脚本。

如需在接近时逐渐对准目标，请按[路径跟踪器构建说明](../../../../docs/go2-smooth-approach.md#安装可选的路径跟踪器)把 `approach_overlay` 构建在与 `component.sh` 同级的发布目录。仅 `planner` 加载它。目录存在但缺少可执行文件时，预检会失败。未构建且未配置 `GO2_APPROACH_OVERLAY` 时继续使用原跟踪器。

| 机载入口 | FAR 行为 | 已核验部署的二进制 SHA-256 |
|---|---|---|
| `component.sh` | 独立精确 FAR，移除近邻吸附，保留避障重投影 | `179a253873ec6735cdee0345ed6a19a6a318787a4f7fa5e3969c3b48dd75a0e4` |
| `component-previous.sh` | 沿用原启动环境，未配置 `GO2_FAR_SETUP` 时使用系统 FAR | `4fa374a7165850879a37c11f0092a3ff3397fd5d45db382427be62e948f33003` |

在固定部署目录执行 `bash component.sh check-planner` 仅校验路径、执行器和哈希。切换前确认无活动任务、无手动控制且底盘静止，核对 `planner.pid` 与进程组，正常结束旧规划器并确认退出。仅启动所选入口的 `planner`，复核实际 FAR 进程路径、哈希、执行器、定位、地图与遥控状态。上一版依赖启动环境，回退前需核实 `GO2_FAR_SETUP`。旧部署的速度桥和界面依赖 `home-hxPuvx2g`，切勿随旧实验目录一起删除。
