#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preflight.py -- 上板前环境自检（只读；不安装、不改配置）。

职责边界:
    在野火 RK3588（aarch64 Linux）上逐项检查运行 Mindshuttle BCI Assistant 所需的
    前提条件，并给出可直接照抄的修复命令。它只回答“差什么”，不负责安装，也不
    代替真实的启动验证（那要靠 run-agent.sh 与 --check）。

用法:
    必须在智能体程序目录下执行（脚本要定位同目录的 mindshuttle.json 与 .env）:

        python3 deploy/preflight.py

    只检查不联网:

        python3 deploy/preflight.py --skip-network

退出码:
    0 = 没有阻断项；1 = 存在阻断项（必须修完才能启动）。

唯一会写盘的动作:
    在程序目录建一个临时文件再删掉，用来验证“离线数据/记忆库能否落盘”。
    除此之外全程只读。
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

PROGRAM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATION_URL = "http://127.0.0.1:8001/api/status"

# 需要哪些 aarch64 轮子是按 CPython 小版本分档的，这几个版本最稳。
GOOD_PYTHONS = ((3, 10), (3, 11), (3, 12))

#: (import 名, pip 名, 用途) —— 缺任何一个都起不来
REQUIRED_DEPS = (
    ("customtkinter", "customtkinter", "GUI 主窗口"),
    ("dotenv", "python-dotenv", "读取 .env 中的 API Key"),
    ("httpx", "httpx", "调用 BHB-EEG Station 的 HTTP 路由"),
    ("openai", "openai", "调用大模型（DeepSeek 兼容接口）"),
    ("numpy", "numpy", "EEG 解码与特征计算"),
    ("yaml", "PyYAML", "加载 workflows.yaml"),
)

#: 三个范式的依赖：缺了对应范式不可用，但不影响助手本身启动
PARADIGM_DEPS = (
    ("scipy", "scipy", "滤波 / CCA"),
    ("pygame", "pygame", "SSVEP 刺激窗口"),
)

#: 实时流
STREAM_DEPS = (
    ("websockets", "websockets", "/ws/eeg 实时数据流"),
)

#: 可选：缺失时代码里有明确的降级路径，只是功能变少
OPTIONAL_DEPS = (
    ("websocket_client", "websocket-client", "CDP 通道（有 websockets 兜底）"),
    ("pyttsx3", "pyttsx3", "语音播报（需要 espeak-ng）"),
    ("pylsl", "pylsl", "仅接入 L1/LSL 设备时需要"),
    ("bleak", "bleak", "仅智能体直连 BLE 设备时需要"),
    ("chromadb", "chromadb", "向量记忆；缺失降级为 BM25（建议不装）"),
)

#: Linux 上 Chromium 家族的可执行名，与 BCI_Assistent.py 保持一致
BROWSER_NAMES = (
    "google-chrome-stable", "google-chrome", "chromium", "chromium-browser",
    "microsoft-edge", "microsoft-edge-stable", "brave-browser",
)

_BLOCKERS: list = []
_WARNINGS: list = []


def _head(title: str) -> None:
    print(f"\n{title}")
    print("-" * 66)


def ok(label: str, detail: str = "") -> None:
    print(f"  [OK]   {label}" + (f"   {detail}" if detail else ""))


def warn(label: str, detail: str = "", fix: str = "") -> None:
    print(f"  [WARN] {label}" + (f"   {detail}" if detail else ""))
    if fix:
        print(f"         修复: {fix}")
    _WARNINGS.append(label)


def fail(label: str, detail: str = "", fix: str = "") -> None:
    print(f"  [FAIL] {label}" + (f"   {detail}" if detail else ""))
    if fix:
        print(f"         修复: {fix}")
    _BLOCKERS.append(label)


def _has_module(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------
# 各项检查
# ----------------------------------------------------------------------

def check_platform() -> None:
    _head("1. 平台与解释器")
    machine = platform.machine()
    system = platform.system()
    if system == "Linux" and machine in ("aarch64", "arm64"):
        ok("目标平台", f"{system} / {machine}")
    else:
        warn("平台不是 aarch64 Linux",
             f"当前 {system} / {machine}",
             "这套检查是给 RK3588 写的；在别的平台上结论仅供参照。")

    v = sys.version_info
    ok("Python", f"{v.major}.{v.minor}.{v.micro}  ({sys.executable})")
    if (v.major, v.minor) not in GOOD_PYTHONS:
        warn("Python 小版本不在推荐档位",
             f"{v.major}.{v.minor} 不在 {GOOD_PYTHONS}",
             "aarch64 轮子按 cp310/cp311/cp312 分档；其它版本可能要现场编译。")
    # conda 环境在 CPython 眼里不是 venv：env 里带着完整的 lib/pythonX.Y，
    # 所以 sys.base_prefix 会等于 sys.prefix。只用那一个判据会把 conda 环境
    # 误判成"没做隔离" —— 板上实测踩过这个坑。
    in_venv = sys.prefix != sys.base_prefix
    in_conda = bool(os.environ.get("CONDA_PREFIX")) or \
        "/envs/" in sys.prefix.replace("\\", "/")
    if in_venv or in_conda:
        ok("运行环境隔离", f"{'conda' if in_conda else 'venv'}: {sys.prefix}")
    else:
        warn("当前不在虚拟环境 / conda 环境里",
             f"sys.prefix = {sys.prefix}",
             "用 deploy/install-linux.sh 建独立环境（默认 conda 环境 mindshuttle）。"
             "不要装进系统 Python，也不要装进跑 SSVEP 的 bci 环境。")


def check_graphics() -> None:
    _head("2. 图形环境（GUI 与刺激窗口的前提）")
    disp = os.environ.get("DISPLAY")
    wayland = os.environ.get("WAYLAND_DISPLAY")
    if disp:
        ok("DISPLAY", disp)
    if wayland:
        ok("WAYLAND_DISPLAY", wayland)
    if not disp and not wayland:
        if os.environ.get("SSH_CONNECTION"):
            # 板上实测：SSH 会话天然没有 DISPLAY。这不是环境缺陷，
            # 只说明"当前这个会话开不了 GUI"，不该算阻断项。
            warn("SSH 会话没有图形显示（DISPLAY 为空）",
                 "不影响部署，也不影响 --check 自检",
                 "GUI 请从板子的桌面终端启动（那里自动带 DISPLAY）。"
                 "一定要从 SSH 启动的话：先在本机桌面执行 "
                 "xhost +SI:localuser:cat，再设 "
                 "DISPLAY=:0 XAUTHORITY=/home/cat/.Xauthority")
        else:
            fail("没有图形会话",
                 "DISPLAY 与 WAYLAND_DISPLAY 都为空",
                 "本程序是桌面 GUI，请在板子的桌面终端里运行。")

    # RK3588 上的显示授权：run_ssvep.sh 用 :0 + /home/cat/.Xauthority
    xauth = os.environ.get("XAUTHORITY")
    if xauth:
        ok("XAUTHORITY", xauth)
    elif os.path.isfile("/home/cat/.Xauthority"):
        warn("XAUTHORITY 未设置",
             "但 /home/cat/.Xauthority 存在",
             "run-agent.sh 会自动设成 /home/cat/.Xauthority；"
             "从 SSH 启动 GUI 还需先在本机桌面终端执行 xhost +SI:localuser:cat")
    if wayland and not disp:
        warn("只有 Wayland，没有 XWayland",
             f"WAYLAND_DISPLAY={wayland}",
             "pygame 的 SDL_VIDEO_WINDOW_POS 在纯 Wayland 下会被忽略；"
             "run-agent.sh 已自动设置 SDL_VIDEODRIVER=x11 走 XWayland。")

    if _has_module("tkinter"):
        import tkinter
        ok("tkinter", f"Tk {tkinter.TkVersion}")
    else:
        fail("tkinter 不可用",
             "CustomTkinter 依赖它，缺了连窗口都建不出来",
             "sudo apt install -y python3-tk")


def check_deps() -> None:
    _head("3. Python 依赖")
    missing_required = []
    for mod, pip_name, why in REQUIRED_DEPS:
        if _has_module(mod):
            ok(f"{pip_name}", why)
        else:
            missing_required.append(pip_name)
            fail(f"{pip_name} 缺失", why, f"pip install {pip_name}")

    if not any(_has_module(m) for m, _, _ in PARADIGM_DEPS):
        warn("三个范式的依赖一个都没装",
             "SSVEP 不可用（助手本身仍能启动）",
             "pip install scipy pygame")
    else:
        for mod, pip_name, why in PARADIGM_DEPS:
            if _has_module(mod):
                ok(f"{pip_name}", why)
            else:
                warn(f"{pip_name} 缺失",
                     f"{why} 不可用",
                     f"pip install {pip_name}")

    for mod, pip_name, why in STREAM_DEPS:
        if _has_module(mod):
            ok(f"{pip_name}", why)
        else:
            warn(f"{pip_name} 缺失", f"{why} 可能不可用", f"pip install {pip_name}")

    for mod, pip_name, why in OPTIONAL_DEPS:
        if _has_module(mod):
            ok(f"{pip_name}", f"{why}（可选）")
        else:
            print(f"  [--]   {pip_name} 未安装   {why}")


def check_browser() -> None:
    _head("4. 浏览器（打开 BHB-EEG Station 页面 + 时域/频域 按钮）")
    found = None
    for name in BROWSER_NAMES:
        path = shutil.which(name)
        if path:
            found = (name, path)
            break
    if found:
        ok("Chromium 家族浏览器", f"{found[0]} -> {found[1]}")
        print("         说明: 程序会用私有 profile 启动它，并开 DevTools 端口，")
        print("               以便自动按下页面里的 时域/频域 按钮。")
    else:
        warn("没找到 Chromium 家族浏览器",
             "将退回系统默认浏览器",
             "sudo apt install -y chromium   # 注意: Chrome 没有 ARM64 桌面版；"
             "缺了它，页面仍能打开，但助手无法自动按 时域/频域 按钮。")


def check_system_tools() -> None:
    _head("5. 系统工具与字体")
    if shutil.which("espeak-ng"):
        ok("espeak-ng", "pyttsx3 的 Linux 语音后端")
    else:
        warn("espeak-ng 未安装",
             "语音播报不可用（不影响其它功能）",
             "sudo apt install -y espeak-ng espeak-ng-data")

    fc = shutil.which("fc-list")
    if not fc:
        warn("fc-list 不可用", "无法确认中文字体",
             "sudo apt install -y fontconfig fonts-noto-cjk fonts-noto-color-emoji")
        return
    try:
        out = subprocess.run([fc, ":lang=zh", "family"],
                             capture_output=True, text=True, timeout=10)
        zh = [ln for ln in (out.stdout or "").splitlines() if ln.strip()]
    except Exception as exc:
        warn("中文字体检查失败", str(exc))
        return
    if zh:
        ok("中文字体", f"{len(zh)} 个 family，例如 {zh[0].strip()[:48]}")
    else:
        fail("没有任何中文字体",
             "界面与刺激窗口里的中文会显示成方块",
             "sudo apt install -y fonts-noto-cjk")

    try:
        out = subprocess.run([fc, "family"], capture_output=True, text=True,
                             timeout=10)
        if "Emoji" in (out.stdout or ""):
            ok("彩色 emoji 字体")
        else:
            warn("没找到 emoji 字体", "界面里的 emoji 可能显示成方块",
                 "sudo apt install -y fonts-noto-color-emoji")
    except Exception:
        pass


def check_program_dir() -> None:
    _head("6. 程序目录（记忆库 / 离线数据 / 模型都要能落盘）")
    print(f"         程序目录: {PROGRAM_DIR}")
    if not os.path.isdir(PROGRAM_DIR):
        fail("程序目录不存在", PROGRAM_DIR)
        return

    manifest = os.path.join(PROGRAM_DIR, "mindshuttle.json")
    if os.path.isfile(manifest):
        ok("mindshuttle.json", "设备清单在")
    else:
        fail("mindshuttle.json 不在程序目录",
             "程序把清单当相对路径读，所以必须从程序目录启动",
             "用 deploy/run-agent.sh 启动，它会先 cd 到程序目录。")

    workflows = os.path.join(PROGRAM_DIR, "workflows.yaml")
    if os.path.isfile(workflows):
        ok("workflows.yaml")
    else:
        warn("workflows.yaml 不在程序目录", "工作流会全部加载失败")

    probe = os.path.join(PROGRAM_DIR, ".preflight_write_probe")
    try:
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("probe")
        os.remove(probe)
        ok("目录可写", "sqlite 记忆库与导出文件能落盘")
    except Exception as exc:
        fail("目录不可写", str(exc),
             "记忆库用 sqlite、模型与导出都写在这里；"
             "若装在只读位置，请改用可写目录或 chown 给运行用户。")


def check_env_file() -> None:
    _head("7. API Key（.env）")
    env_path = os.path.join(PROGRAM_DIR, ".env")
    if not os.path.isfile(env_path):
        fail(".env 不存在",
             "大模型调用会失败（聊天/意图路由依赖它）",
             "在程序目录新建 .env，内容一行:  DEEPSEEK_API_KEY=你的key")
        return

    ok(".env 存在")
    # 只判断“键在不在、值非空”，不打印值本身。
    try:
        with open(env_path, encoding="utf-8-sig") as fh:
            lines = fh.readlines()
    except Exception as exc:
        fail(".env 读不了", str(exc))
        return

    wanted = ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "API_KEY")
    hit = None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k.strip().upper() in wanted and v.strip().strip('"').strip("'"):
            hit = k.strip()
            break
    if hit:
        ok(f"{hit} 已配置", "（只检查存在性，不读取内容）")
    else:
        fail(".env 里没有可用的 API Key",
             f"期望其中之一: {', '.join(wanted)}",
             "在 .env 里补一行:  DEEPSEEK_API_KEY=你的key")


def check_station(skip_network: bool) -> None:
    _head("8. BHB-EEG Station（127.0.0.1:8001）")
    if skip_network:
        print("  [--]   已按 --skip-network 跳过")
        return
    try:
        with urllib.request.urlopen(STATION_URL, timeout=3) as resp:
            body = resp.read(200).decode("utf-8", "replace")
        ok("Station 可达", f"HTTP {resp.status}  {STATION_URL}")
        print(f"         {body[:120]}")
    except urllib.error.HTTPError as exc:
        warn("Station 有响应但返回错误", f"HTTP {exc.code}",
             "后端在跑但路由异常，先看 Station 自己的日志。")
    except Exception as exc:
        warn("Station 不可达", f"{type(exc).__name__}: {exc}",
             "先把 BHB-EEG Station 起起来再启动本程序；"
             "只做界面演示时可以先不管。")


def main(argv: list) -> int:
    skip_network = "--skip-network" in argv
    print("=" * 66)
    print("Mindshuttle BCI Assistant -- RK3588 上板前环境自检")
    print("=" * 66)

    check_platform()
    check_graphics()
    check_deps()
    check_browser()
    check_system_tools()
    check_program_dir()
    check_env_file()
    check_station(skip_network)

    print("\n" + "=" * 66)
    print(f"结论: 阻断项 {len(_BLOCKERS)} 个，警告 {len(_WARNINGS)} 个")
    if _BLOCKERS:
        print("\n必须修掉才能启动:")
        for b in _BLOCKERS:
            print(f"  - {b}")
    else:
        print("\n没有阻断项。接下来:")
        print("    cd " + PROGRAM_DIR)
        print("    python3 BCI_Assistent.py --check    # 无窗口自检")
        print("    ./deploy/run-agent.sh               # 真正启动 GUI")
    print("=" * 66)
    return 1 if _BLOCKERS else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
