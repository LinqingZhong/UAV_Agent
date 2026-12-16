# Orin NX 原生推理组件

在 Go2 的完整仓库根目录执行。使用 SM87 对应的 CUDA 工具链、g++、llama.cpp `2850bc6` 的头文件及同一版本的共享库。设置 `LLAMA_CPP` 指向含 `include/`、`ggml/` 和 `tools/mtmd/` 的源码根目录。下面的命令需要已有的机载模型和 TensorRT 部署资产，构建产物放在独立目录。

```bash
set -e
export GO2_LAB="${GO2_LAB:-$HOME/go2-onboard-lab}"
assets="$GO2_LAB/current"
source_dir="${GO2_JOINT:-$assets/runs/joint-KJNLh2Ap}"
ll="${LLAMA_CPP:?Set LLAMA_CPP to the llama.cpp source directory}"
src=robot/deploy/unitree/edge-demo/native
export GO2_JOINT="$(mktemp -d "$assets/runs/jetson-XXXXXXXX")"
mkdir "$GO2_JOINT/both"
ln -s "$source_dir"/{pre,post}.plan "$GO2_JOINT/"
ln -s "$source_dir/both/InternVL3_5-1B-Q8_0.gguf" "$GO2_JOINT/both/"
g++ -std=c++17 -O3 -shared -fPIC -I"$ll/include" -I"$ll/tools/mtmd" \
  -I"$ll/ggml/include" "$src/bridge.cpp" -L"$assets/bin" \
  -lmtmd -lllama -lggml -lggml-base -o "$GO2_JOINT/both/bridge.so"
/usr/local/cuda/bin/nvcc -std=c++14 -O3 -arch=sm_87 --use_fast_math \
  -Xcompiler=-fPIC --shared "$src/attn.cu" -o "$GO2_JOINT/attn.so"
echo "$GO2_JOINT"
```

在同一终端按[端侧推理说明](../README.md#端侧推理)启动。重新登录后需将 `GO2_JOINT` 设为上面输出的目录。符号链接依赖原部署中的两个引擎和模型文件。切回原版本时先结束测试服务，再恢复原有环境变量。
