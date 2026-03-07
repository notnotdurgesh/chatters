# AI Chatter

You now have a localhost chat UI that renders the rolling fake chat like a stream chat panel.

## Run the chat engine

```powershell
python main.py --ticks 0
```

## Run the local chat window

Open another terminal and run:

```powershell
python serve_ui.py
```

Then open:

```text
http://127.0.0.1:8787
```

## What it shows

- rolling chat feed from `data/chat_log.jsonl`
- current stream context from `data/runtime_state.json`
- active app label
- transcript line
- provider status
- pending follow-up count

## Main UI files

- `serve_ui.py`
- `ai_chatter/ui_server.py`
- `web/index.html`
- `web/app.css`
- `web/app.js`
