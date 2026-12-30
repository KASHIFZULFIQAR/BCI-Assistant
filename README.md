# BCI Assistant (MindShuttle / BHB EEGSuite)

A bilingual (Chinese / English) voice and text agent for the BHB-EEG headset. It checks electrode
contact, runs an SSVEP speller, and explains what it does from your papers and project documents.
SSVEP only.

## Quick start
    pip install -r requirements.txt
    copy .env.example .env          (then put your own DEEPSEEK_API_KEY in .env)
    python BCI_Assistent.py         (or double-click run.bat)

Start the BHB EEGSuite station before measuring. Install the packages into the same Python that runs
`BCI_Assistent.py` (`python -m pip install -r requirements.txt`); the console names that Python if one is missing. Running `BCI_Assistent.py` is enough for everything
else; it starts these by itself in the background:

| Service | Address | What it is |
|---|---|---|
| A2A Device Agent | 127.0.0.1:9001 | owns the headset; skills `check_impedance`, `run_ssvep`; the safety gate lives here |
| AG-UI events | 127.0.0.1:9002 | `POST /agent` runs a turn, `GET /events` watches every run |
| MCP server | 127.0.0.1:8765/mcp | the same two skills as MCP tools (fastmcp) |
| Paper index | `papers/` + `docs/` | built in the background (first time: about 220 MB model download) |

Switch any off with `A2A_ENABLED=0`, `AGUI_ENABLED=0`, `MCP_ENABLED=0`, `RAG_AUTOBUILD=0`.
Browser pages are refused by default (`A2A_ALLOW_ORIGIN`, `AGUI_ALLOW_ORIGIN`, `AGUI_TOKEN`, `A2A_TOKEN`).

## Say or type (Chinese or English)
| Command | English | 中文 |
|---|---|---|
| Impedance page + safety gate | check impedance | 检查阻抗 / 测阻抗 |
| Start / stop EEG | start recording / stop recording | 开始采集 / 停止采集 |
| Station | open station / close station | 打开上位机 / 关闭上位机 |
| SSVEP speller | run ssvep | 启动ssvep |
| One click | start everything | 一键启动 |
| Fix windows | fix windows | 整理窗口 |
| Stop | stop | 停 / 取消 |

Anything else goes to the agent, which answers in your language and only about BCI / EEG.

## How it works
- **PAMLA loop** (`pamla.py`): Perception -> Planning -> Action -> Memory -> Learning on every turn.
  Memory writes an `episodes` row per turn (use it for study setup times). Learning reviews a subject
  once per finished SSVEP session; `PAMLA_LEARNING=off` keeps parameters fixed.
- **Safety gate** (`safety.py`, limits in `safety_limits.json`, log in `gate_log.jsonl`). Dry electrodes,
  page colours: green 0-5000, yellow to 20000, red above. Work with up to 4 red and at most 1 red visual
  electrode (PO7/PO3/PO4/PO8). Reject (reset electrodes) with 5 or more red, 2 or more red visual, or fewer
  than 8 readings. Enforced inside the tools, not by the language model.
- **Speller** (`ssvep_speller.py`): 4x4 grid, 3 pages (A-L, M-X, Y-Z + 0-9), NEXT / BACK / DELETE / SPACE on
  every screen; choosing a letter shows 12 predicted words. FBCCA, 6-40 Hz band-pass, 50 Hz notch, 2.5 s window
  (`eeg_filters.py`). `python manual_speller.py --subject S01 --text "HELLO"` is the no-prediction baseline.
- **Knowledge**: `docs/*.md` (device, SSVEP, safety gate, architecture) and your PDFs in `papers/`.
  After changing a rule, edit its file in `docs/`; the index rebuilds itself at the next start.
  `python rag_engine.py "question"` searches from the command line.

## Folder
    BCI_Assistent.py     the application (run this)
    pamla.py  agui.py  a2a.py  device_agent.py  mcp_server.py  services.py
    safety.py  lang.py  voice.py  eeg_filters.py  rag_engine.py
    device.py  memory.py  workflow.py  ssvep_speller.py  manual_speller.py
    workflows.yaml  safety_limits.json  agent_card.json  mindshuttle.json  words.txt
    docs/  papers/  memory/  deploy/ (RK3588 notes)  tests/

## If the embedding model will not download (China)
The first RAG build downloads a 220 MB model from huggingface.co. If that is blocked or slow, set a mirror
before starting the app: `set HF_ENDPOINT=https://hf-mirror.com` (Windows) or
`export HF_ENDPOINT=https://hf-mirror.com`. The model is stored in a cache, so this is needed only once.

## Check everything
    python tests/run_all.py     the code, with fake devices (about 20 seconds, no headset or internet)
    python check_system.py      this computer: packages, key, station, papers, microphone, running services
    python check_services.py    (app running) really calls RAG, A2A, AG-UI and MCP and prints what came back
    python check_services.py    with the app running: really calls RAG, A2A, AG-UI and MCP

## Before the user study
Confirm on one live reading that the page's numbers are x10 ohm, confirm with the vendor which 8 of the 9 electrodes are recorded,
run a pilot with 0-5 red electrodes, fix the limits, set `PAMLA_LEARNING=off`, and make sure the consent
form covers the speech recognition (offline Vosk; put the model folders model-cn and model-en beside BCI_Assistent.py).
