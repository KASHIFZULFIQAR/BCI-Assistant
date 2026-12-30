#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# install-linux.sh -- 在野火 RK3588 上装 Mindshuttle BCI Assistant 的运行环境。
#
# 为什么用 conda 而不是 python3 -m venv:
#     板上已经有一套 miniconda（/home/cat/miniconda3）和跑 SSVEP 用的 bci 环境，
#     这是板上已验证的约定（见 /home/cat/ssvep_rk3588/run_ssvep.sh）。用 conda
#     可以直接复用已经装好的 numpy / scipy / scikit-learn，省掉一大半下载。
#
# 为什么不直接装进 bci 环境:
#     bci 里有 PsychoPy，而 PsychoPy 自己依赖 pygame；本程序也要 pygame。
#     一旦版本互踩，SSVEP 刺激程序可能就坏了。所以默认新建一个独立环境。
#
# 用法:
#     ./deploy/install-linux.sh                      # 新建 conda 环境 mindshuttle
#     ./deploy/install-linux.sh --clone-from bci     # 克隆 bci（最快，复用科学计算包）
#     ./deploy/install-linux.sh --mode venv          # 不用 conda，改用 python3 -m venv
#     ./deploy/install-linux.sh --skip-apt           # 系统包已装好，只装 Python 侧
#
# 退出码: 0 = 装好且自检无阻断项；非 0 = 失败或自检有阻断项。
# ---------------------------------------------------------------------------

export LANG="${LANG:-C.UTF-8}"
export LC_ALL="${LC_ALL:-C.UTF-8}"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROGRAM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="conda"
ENV_NAME="mindshuttle"
CLONE_FROM=""
CONDA_SH="${CONDA_SH:-/home/cat/miniconda3/etc/profile.d/conda.sh}"
VENV_DIR="${PROGRAM_DIR}/.venv-linux"
SKIP_APT=0

# usage 必须在参数解析循环之前定义：循环里的 -h|--help 分支要调用它。
usage() {
    cat <<'USAGE'
install-linux.sh -- 在野火 RK3588 上装 Mindshuttle BCI Assistant 的运行环境。

用法:
    ./deploy/install-linux.sh                      # 新建 conda 环境 mindshuttle
    ./deploy/install-linux.sh --clone-from bci     # 克隆 bci（最快，复用科学计算包）
    ./deploy/install-linux.sh --mode venv          # 不用 conda，改用 python3 -m venv
    ./deploy/install-linux.sh --env NAME           # 换一个 conda 环境名
    ./deploy/install-linux.sh --conda-sh PATH      # 指定 conda.sh 的位置
    ./deploy/install-linux.sh --venv DIR           # venv 模式的目录
    ./deploy/install-linux.sh --skip-apt           # 系统包已装好，只装 Python 侧
    ./deploy/install-linux.sh -h | --help          # 显示本帮助

环境变量:
    CONDA_SH        等价于 --conda-sh

退出码:
    0 = 装好且自检无阻断项；非 0 = 失败或自检发现阻断项。
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --mode)       MODE="$2"; shift 2 ;;
        --env)        ENV_NAME="$2"; shift 2 ;;
        --clone-from) CLONE_FROM="$2"; shift 2 ;;
        --conda-sh)   CONDA_SH="$2"; shift 2 ;;
        --venv)       VENV_DIR="$2"; shift 2 ;;
        --skip-apt)   SKIP_APT=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
note() { printf '    %s\n' "$*"; }
die()  { printf '\n[错误] %s\n' "$*" >&2; exit 1; }

# --------------------------------------------------------------- 0. 平台检查
say "平台检查"
note "架构: $(uname -m)   内核: $(uname -r)"
case "$(uname -m)" in
    aarch64|arm64) ;;
    *) note "警告: 不是 aarch64。脚本继续，但目标平台是 RK3588。" ;;
esac

note "程序目录: ${PROGRAM_DIR}"
[ -f "${PROGRAM_DIR}/BCI_Assistent.py" ] \
    || die "在 ${PROGRAM_DIR} 下找不到 BCI_Assistent.py，请确认程序目录。"

# --------------------------------------------------------------- 1. 系统包
if [ "${SKIP_APT}" -eq 0 ]; then
    say "安装系统包（apt）"
    if ! command -v apt-get >/dev/null 2>&1; then
        note "没有 apt-get，跳过系统包安装。"
    else
        SUDO=""
        [ "$(id -u)" -ne 0 ] && SUDO="sudo"
        # 必需: 中文字体 + emoji 字体 + 语音后端 + SDL/GL 运行库
        ${SUDO} apt-get update
        ${SUDO} apt-get install -y \
            espeak-ng \
            fonts-noto-cjk \
            fonts-noto-color-emoji \
            fontconfig \
            libgl1 \
            libegl1 \
            libgles2
        if [ "${MODE}" = "venv" ]; then
            # conda 的 python 自带 tk；系统 python 需要单独装
            ${SUDO} apt-get install -y python3-tk python3-venv
        fi
        if ! command -v chromium >/dev/null 2>&1 \
           && ! command -v chromium-browser >/dev/null 2>&1 \
           && ! command -v google-chrome >/dev/null 2>&1; then
            note "注意: 未检测到 Chromium 家族浏览器。"
            note "      Chrome 没有 ARM64 桌面版；Debian 用 apt install chromium，"
            note "      Ubuntu 是 snap 包。缺了它页面仍能开，但助手无法自动按"
            note "      Station 页面里的 时域/频域 按钮。"
        fi
    fi
else
    say "按 --skip-apt 跳过系统包安装"
fi

# --------------------------------------------------------------- 2. 运行环境
PY=""

if [ "${MODE}" = "conda" ]; then
    say "准备 conda 环境: ${ENV_NAME}"
    [ -f "${CONDA_SH}" ] || die "未找到 conda: ${CONDA_SH}
    用 --conda-sh /path/to/etc/profile.d/conda.sh 指定，或改用 --mode venv。"
    # shellcheck disable=SC1090
    source "${CONDA_SH}"

    if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        note "环境已存在，直接复用: ${ENV_NAME}"
        note "（要重建：conda env remove -n ${ENV_NAME}，再跑本脚本）"
    elif [ -n "${CLONE_FROM}" ]; then
        note "克隆 ${CLONE_FROM} -> ${ENV_NAME}（复用 numpy/scipy 等）"
        conda create -y -n "${ENV_NAME}" --clone "${CLONE_FROM}"
    else
        note "新建 ${ENV_NAME}（python 3.11）"
        conda create -y -n "${ENV_NAME}" python=3.11
    fi

    conda activate "${ENV_NAME}"
    PY="$(command -v python)"
    note "python: ${PY}  ($(python -V 2>&1))"
else
    say "准备 venv: ${VENV_DIR}"
    command -v python3 >/dev/null 2>&1 || die "没有 python3"
    if [ -x "${VENV_DIR}/bin/python" ]; then
        note "已存在，复用"
    else
        python3 -m venv "${VENV_DIR}"
    fi
    PY="${VENV_DIR}/bin/python"
    note "python: ${PY}  ($("${PY}" -V 2>&1))"
fi

[ -n "${PY}" ] || die "没有可用的 python"

say "升级 pip / wheel"
"${PY}" -m pip install --upgrade pip setuptools wheel

# --------------------------------------------------------------- 3. 依赖
say "安装 Python 依赖"
"${PY}" -m pip install -r "${SCRIPT_DIR}/requirements-linux.txt"
note "已安装的关键包:"
"${PY}" -m pip list 2>/dev/null | grep -Ei \
    'customtkinter|dotenv|httpx|openai|numpy|yaml|scipy|scikit|pygame|websockets' \
    || true

# --------------------------------------------------------------- 4. 自检
say "环境自检"
cd "${PROGRAM_DIR}"
set +e
"${PY}" "${SCRIPT_DIR}/preflight.py"
RC=$?
set -e

say "完成"
if [ "${RC}" -eq 0 ]; then
    note "没有阻断项。启动方式:"
    note "    cd ${PROGRAM_DIR}"
    note "    ./deploy/run-agent.sh"
else
    note "自检发现阻断项（见上面 [FAIL]），先修掉再启动。"
    note "重新自检:  cd ${PROGRAM_DIR} && ./deploy/run-agent.sh --check"
fi
exit "${RC}"
