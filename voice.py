"""
Bilingual (Chinese / English) voice output for the BCI assistant.

Each reply is spoken in the language it is written in:

    Chinese characters present -> Mandarin voice
    otherwise                  -> English voice

Two engines, tried in this order:

    1. edge-tts   neural voices, same quality on every OS, needs internet.
    2. pyttsx3    offline system voices (Windows SAPI5 / Linux espeak-ng). A
                  Chinese voice is picked for Chinese text and an English voice
                  for English text, per sentence. If the machine has no Chinese
                  voice installed, a one-line hint is returned by `hint()`
                  instead of reading Chinese with an English voice.

If edge-tts fails (offline), it is skipped for 60 seconds and pyttsx3 is used,
so speech never blocks on a dead network.
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, List, Optional

IS_WINDOWS = sys.platform.startswith("win")

EDGE_VOICES = {"zh": "zh-CN-XiaoxiaoNeural", "en": "en-US-AriaNeural"}

_CJK = re.compile(r"[\u4e00-\u9fff]")
_EMOJI = re.compile("[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F\u200d]")
_SPLIT = re.compile(r"(?<=[。！？!?；;\n])|(?<=[.])\s+")

_ZH_UNITS = (("kΩ", "千欧"), ("Ω", "欧姆"), ("ohms", "欧姆"), ("ohm", "欧姆"),
             ("Hz", "赫兹"), ("SSVEP", "S S V E P"), ("EEG", "E E G"))


def detect_language(text: str) -> str:
    return "zh" if _CJK.search(text or "") else "en"


def speakable(text: str, lang: Optional[str] = None) -> str:
    """Strip markdown, emoji and symbols that a voice would read out loud."""
    lang = lang or detect_language(text)
    out = _EMOJI.sub("", text or "")
    out = out.replace("*", "").replace("#", "").replace("`", "").replace("_", " ")
    out = out.replace("->", " 到 " if lang == "zh" else " to ")
    if lang == "zh":
        for a, b in _ZH_UNITS:
            out = out.replace(a, b)
    return " ".join(out.split())


def chunks(text: str, limit: int = 180) -> List[str]:
    """Split into sentences, then pack them into pieces of at most `limit` chars."""
    parts = [p.strip() for p in _SPLIT.split(text) if p and p.strip()]
    out: List[str] = []
    cur = ""
    for p in parts:
        if cur and len(cur) + len(p) + 1 > limit:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        out.append(cur)
    return out


# ----------------------------------------------------------------------
# mp3 playback (edge-tts produces mp3)
# ----------------------------------------------------------------------
class _Player:
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._alias = "bci_tts"
        self._cmd = None
        if not IS_WINDOWS:
            for cmd in (["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"],
                        ["mpg123", "-q"], ["mpv", "--no-video", "--really-quiet"],
                        ["cvlc", "--play-and-exit", "--quiet"]):
                if shutil.which(cmd[0]):
                    self._cmd = cmd
                    break

    @property
    def available(self) -> bool:
        return IS_WINDOWS or self._cmd is not None

    def play(self, path: str) -> None:
        if IS_WINDOWS:
            import ctypes
            mci = ctypes.windll.winmm.mciSendStringW
            mci(f'close {self._alias}', None, 0, None)
            if mci(f'open "{path}" type mpegvideo alias {self._alias}', None, 0, None):
                raise RuntimeError("Windows could not open the audio file")
            try:
                mci(f'play {self._alias} wait', None, 0, None)
            finally:
                mci(f'close {self._alias}', None, 0, None)
        else:
            self._proc = subprocess.Popen(self._cmd + [path],
                                          stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL)
            self._proc.wait()
            self._proc = None

    def stop(self) -> None:
        if IS_WINDOWS:
            try:
                import ctypes
                mci = ctypes.windll.winmm.mciSendStringW
                mci(f'stop {self._alias}', None, 0, None)
                mci(f'close {self._alias}', None, 0, None)
            except Exception:
                pass
        elif self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass


# ----------------------------------------------------------------------
# The public class
# ----------------------------------------------------------------------
class Voice:
    """Drop-in speaker: Voice(enabled=True).say(text) / .stop() / .enabled."""

    def __init__(self, enabled: bool = True, prefer_online: bool = True) -> None:
        self.enabled = enabled
        self.prefer_online = prefer_online
        self._lock = threading.Lock()
        self._gen = 0
        self._player = _Player()
        self._edge = None                  # module, or False if missing
        self._edge_down_until = 0.0
        self._engine = None                # pyttsx3 engine
        self._voices: Any = None
        self._zh_missing_reported = False
        self.last_hint = ""

    # -- engines -----------------------------------------------------
    def _edge_module(self) -> Any:
        if self._edge is None:
            try:
                import edge_tts
                self._edge = edge_tts
            except Exception:
                self._edge = False
        return self._edge

    def _edge_ok(self) -> bool:
        return (self.prefer_online and self._player.available
                and time.time() >= self._edge_down_until
                and bool(self._edge_module()))

    def _speak_edge(self, text: str, lang: str, gen: int) -> None:
        edge = self._edge_module()
        voice = EDGE_VOICES[lang]
        for piece in chunks(text):
            if gen != self._gen:
                return
            fd, path = tempfile.mkstemp(suffix=".mp3", prefix="bci_tts_")
            os.close(fd)
            try:
                asyncio.run(edge.Communicate(piece, voice).save(path))
                if gen != self._gen:
                    return
                self._player.play(path)
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _pick_voice(self, lang: str) -> Optional[str]:
        if self._voices is None:
            try:
                self._voices = list(self._engine.getProperty("voices") or [])
            except Exception:
                self._voices = []
        keys = (("zh", "chinese", "mandarin", "huihui", "yaoyao", "kangkang", "cmn")
                if lang == "zh" else
                ("en-us", "en_us", "en-gb", "english", "david", "zira", "mark", "hazel", "en"))
        for v in self._voices:
            blob = " ".join([str(getattr(v, "id", "")), str(getattr(v, "name", "")),
                             " ".join(str(x) for x in (getattr(v, "languages", []) or []))]).lower()
            if any(k in blob for k in keys):
                return v.id
        return None

    def _speak_local(self, text: str, lang: str, gen: int) -> None:
        try:
            import pyttsx3
        except ImportError:
            self.last_hint = "Voice output needs: pip install edge-tts pyttsx3"
            return
        if self._engine is None:
            self._engine = pyttsx3.init()
            try:
                self._engine.setProperty("rate", 175)
            except Exception:
                pass
        vid = self._pick_voice(lang)
        if vid is None and lang == "zh":
            if not self._zh_missing_reported:
                self._zh_missing_reported = True
                self.last_hint = ("没有中文语音：请安装 edge-tts（pip install edge-tts）"
                                  "或在 Windows 设置中添加中文语音。 / No Chinese voice found: "
                                  "pip install edge-tts or add a Chinese voice in Windows.")
                print(f"[voice] {self.last_hint}")
            return                          # never read Chinese with an English voice
        if vid is not None:
            self._engine.setProperty("voice", vid)
        for piece in chunks(text):
            if gen != self._gen:
                return
            self._engine.say(piece)
            self._engine.runAndWait()

    # -- public ------------------------------------------------------
    def say(self, text: str) -> None:
        if not self.enabled or not text:
            return
        lang = detect_language(text)
        clean = speakable(text, lang)
        if not clean:
            return
        self._gen += 1                      # interrupts whatever is playing now
        gen = self._gen
        self._interrupt()
        with self._lock:
            if gen != self._gen:
                return
            try:
                if self._edge_ok():
                    try:
                        self._speak_edge(clean, lang, gen)
                        return
                    except Exception as exc:
                        self._edge_down_until = time.time() + 60
                        print(f"[voice] online voice unavailable ({exc}); using offline voice")
                self._speak_local(clean, lang, gen)
            except Exception as exc:
                print(f"[voice] {exc}")
                self._engine = None
                self._voices = None

    def _interrupt(self) -> None:
        self._player.stop()
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass

    def stop(self) -> None:
        self._gen += 1
        self._interrupt()

    def hint(self) -> str:
        return self.last_hint
