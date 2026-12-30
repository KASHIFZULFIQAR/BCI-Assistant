# Agent architecture - PAMLA loop and protocols

## PAMLA loop (pamla.py)
Every user turn passes through five stages, each announced as an event:
1. Perception: language (Chinese or English), bad words, device connected, last electrode verdict, subject.
2. Planning: route to a workflow, the knowledge base, or the LLM with tools; add grounding text and the
   gate warning when the last electrode check was rejected.
3. Action: run the workflow or let the LLM call tools. Safety is inside the tools.
4. Memory: one episode per turn (request, route, tools, outcome, duration) in the SQLite store.
5. Learning: after a newly finished SSVEP session, review the subject and apply bounded, logged
   parameter changes. PAMLA_LEARNING=off disables it.

## Protocols
- A2A: the Device Agent (device_agent.py) serves an Agent Card at /.well-known/agent-card.json on
  127.0.0.1:9001 with two skills, check_impedance and run_ssvep. Protocol version 0.3.0.
- MCP: mcp_server.py (fastmcp) exposes the same two skills as MCP tools; they forward to the Device Agent.
- AG-UI: agui.py streams the run as AG-UI events over Server-Sent Events on 127.0.0.1:9002
  (POST /agent for a run, GET /events to watch every run).
- Browser pages are refused unless their origin is listed in A2A_ALLOW_ORIGIN or AGUI_ALLOW_ORIGIN.

## Languages
The assistant understands and answers in Chinese and English, typed or spoken, and speaks both.
It only answers BCI and EEG questions and politely refuses everything else.
