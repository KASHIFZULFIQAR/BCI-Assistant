#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run-agent.sh -- 在野火 RK3588 的图形桌面上启动 Mindshuttle BCI Assistant。
#
# 本脚本刻意对齐板上已验证的约定（见 /home/cat/ssvep_rk3588/run_ssvep.sh）：
#     export LANG/LC_ALL=C.UTF-8
#     source /home/cat/miniconda3/etc/profile.d/conda.sh
#     conda activate <env>
#     DISPLAY=:0 / XAUTHORITY=/home/cat/.Xauthority
# 这样两套程序在同一个桌面会话里行为一致，排障口径也相同。
#
# 为什么要 cd 到程序目录:
#     程序把 mindshuttle.json / workflows.yaml 当相对路径读，工作目录不对会直接报
#     "mindshuttle.json is missing"。
#
# 为什么可能设置 SDL_VIDEODRIVER=x11:
#     刺激窗口（pygame/SDL）用 SDL_VIDEO_WINDOW_POS 定位，该变量只在 X11 下有效。
#     纯 Wayland 时强制走 XWayland；已是 X11 时无副作用。
#
# 用法:
#     ./deploy/run-agent.sh                  # 启动 GUI
#     ./deploy/run-agent.sh --check          # 无窗口自检（不需要图形会话）
#     BCI_ENV_NAME=other ./deploy/run-agent.sh   # 换一个 conda 环境
# ---------------------------------------------------------------------------

export LANG="${LANG:-C.UTF-8}"
export LC_ALL="${LC_ALL:-C.UTF-8}"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROGRAM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONDA_SH="${CONDA_SH:-/home/cat/miniconda3/etc/profile.d/conda.sh}"
ENV_NAME="${BCI_ENV_NAME:-mindshuttle}"

if [[ -f "$CONDA_SH" ]]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    if conda activate "$ENV_NAME" 2>/dev/null; then
        :
    else
        echo "[run-agent] conda 环境 '$ENV_NAME' 激活失败，退回当前 python。" >&2
        echo "[run-agent] 先执行: ./deploy/install-linux.sh" >&2
    fi
else
    echo "[run-agent] 未找到 conda（$CONDA_SH），使用当前 PATH 里的 python3。" >&2
fi

if command -v python >/dev/null 2>&1; then
    PY="$(command -v python)"
elif command -v python3 >/dev/null 2>&1; then
    PY="$(command -v python3)"
else
    echo "[run-agent] 找不到 python，请先执行 ./deploy/install-linux.sh" >&2
    exit 1
fi

cd "$PROGRAM_DIR"

# 图形会话：与 run_ssvep.sh 保持一致（DISPLAY 为空时默认 :0）
if [[ -z "${DISPLAY:-}" ]]; then
    export DISPLAY=:0
fi
if [[ -z "${XAUTHORITY:-}" && -f /home/cat/.Xauthority ]]; then
    export XAUTHORITY=/home/cat/.Xauthority
fi

# 纯 Wayland 时，SDL 窗口定位必须走 XWayland 才有效
if [[ -n "${WAYLAND_DISPLAY:-}" && -z "${SDL_VIDEODRIVER:-}" ]]; then
    export SDL_VIDEODRIVER=x11
fi

export PYTHONUTF8="${PYTHONUTF8:-1}"
export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"

echo "[run-agent] 程序目录  : $PROGRAM_DIR"
echo "[run-agent] 解释器    : $PY"
echo "[run-agent] DISPLAY   : ${DISPLAY:-未设置}   WAYLAND: ${WAYLAND_DISPLAY:-未设置}"
echo "[run-agent] XAUTHORITY: ${XAUTHORITY:-未设置}"
echo "[run-agent] SDL 驱动  : ${SDL_VIDEODRIVER:-默认}"

exec "$PY" BCI_Assistent.py "$@"
