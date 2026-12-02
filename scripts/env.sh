# Common paths for all scripts. Override any of them in the environment before calling a script.
export REPO=${REPO:-/shared2/wrp_uav/uav_agent}                 # this repository
export BENCH=${BENCH:-/shared2/wrp_uav/bench_1123}              # benchmark snapshot (simulator, cases, evaluator)
export RESULTS=${RESULTS:-/shared2/wrp_uav/results}             # where runs are written
export PY=${PY:-/data/wrp/vlm/.venv/bin/python}                 # python with torch / transformers / airsim
export CLOUD_URL=${CLOUD_URL:-http://127.0.0.1:18000}           # vLLM server (scripts/serve_qwen38.sh)
export CLOUD_MODEL=${CLOUD_MODEL:-qwen3.8-27b}
export WUREN3_REF=${WUREN3_REF:-/shared2/wrp_uav/wuren3_ref}    # unpacked wuren3 repository (baseline only)
export PYTHONPATH=$BENCH PYTHONIOENCODING=utf8
