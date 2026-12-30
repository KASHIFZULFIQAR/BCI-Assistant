"""
Chinese / English command understanding for the BCI assistant.

One place decides what a typed or spoken sentence means, so a command works the
same in Chinese, in English, typed, or heard through the microphone.

Speech recognition rarely returns a sentence exactly as typed ("check the
impedance please", "检查一下阻抗", "impedence"), so matching is done on a
normalised form of the text (lower case, full-width folded, spaces and
punctuation removed) and an intent fires when a TOPIC word and an ACTION word
are both present. Questions such as "what is impedance" / "什么是阻抗" are left
to the language model.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

_DROP = re.compile(r"[\s\u3000,.;:!?，。！？；：、'\"“”‘’()（）\-_/\\]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")

# Common speech-recognition spellings folded to one form.
_FOLD = {
    "impedence": "impedance", "impedanse": "impedance", "impendance": "impedance",
    "impudence": "impedance", "impedants": "impedance",
    "ssvp": "ssvep", "ssv p": "ssvep", "s s v e p": "ssvep",
    "阻抗值": "阻抗", "阻坑": "阻抗", "组抗": "阻抗", "阻亢": "阻抗",
    "脑电图": "脑电", "eeg脑电": "eeg",
}

QUESTION_START = (
    "whatis", "whatsthe", "whatdoes", "whyis", "whydoes", "how", "explain",
    "tellmeabout", "shouldi", "什么是", "什么叫", "为什么", "为何", "怎么", "怎样",
    "如何", "解释", "介绍一下", "是什么", "讲讲",
)

# Intent -> (topic words, action words). Empty actions = the topic alone is enough.
_INTENTS = {
    "dock": (
        ("window", "windows", "layout", "窗口", "布局", "界面"),
        ("dock", "fix", "arrange", "move", "reset", "整理", "排列", "归位", "重置",
         "修复", "错位", "挡住", "移回"),
    ),
    "impedance": (
        ("impedance", "electrodecheck", "electrodecontact", "阻抗", "电极接触",
         "电极检查", "电极检测"),
        ("open", "check", "measure", "show", "run", "test", "see", "start", "view",
         "打开", "检查", "检测", "测量", "测试", "查看", "看看", "看一下", "测",
         "显示", "开启", "开始", "进入", "做", "page", "页面", "界面"),
    ),
    "stop_eeg": (
        ("recording", "eeg", "录制", "采集", "脑电", "记录"),
        ("stop", "end", "finish", "halt", "停止", "结束", "停", "关闭", "关掉"),
    ),
    "start_eeg": (
        ("recording", "eeg", "录制", "采集", "脑电", "记录"),
        ("open", "start", "begin", "record", "show", "run", "打开", "开始", "启动",
         "开启", "录", "显示", "查看", "进入"),
    ),
}
_ORDER = ("dock", "impedance", "stop_eeg", "start_eeg")


def has_cjk(text: str) -> bool:
    return bool(_CJK.search(text or ""))


def detect_language(text: str) -> str:
    """'zh' if the text contains Chinese characters, otherwise 'en'."""
    return "zh" if has_cjk(text) else "en"


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = _DROP.sub("", t)
    for bad, good in _FOLD.items():
        t = t.replace(_DROP.sub("", bad), good)
    return t


def is_question(compact: str) -> bool:
    return compact.startswith(QUESTION_START)


def detect_intent(text: str) -> Optional[str]:
    """Return 'dock' | 'impedance' | 'stop_eeg' | 'start_eeg' | None."""
    c = normalise(text)
    if not c or is_question(c):
        return None
    if any(w in c for w in ("上位机", "软件", "station", "ssvep", "一键")):
        return None                      # station / SSVEP / one-click commands own these
    for name in _ORDER:                  # "stop eeg" is tested before "start eeg"
        topics, actions = _INTENTS[name]
        if not any(t in c for t in topics):
            continue
        if name in ("stop_eeg", "start_eeg") and ("阻抗" in c or "impedance" in c):
            continue                     # an impedance sentence is not an EEG sentence
        bare_ok = (name == "impedance" and len(c) <= 12) or (name == "start_eeg" and len(c) <= 6)
        if any(a in c for a in actions) or bare_ok:
            return name
    return None


STOP_WORDS = {"stop", "cancel", "abort", "停", "停止", "取消", "停下", "中止", "别说了",
              "stopit", "停下来"}


def is_stop(text: str) -> bool:
    return normalise(text) in {normalise(w) for w in STOP_WORDS}
