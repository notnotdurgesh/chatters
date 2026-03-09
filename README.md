# AI Chatter

## Run the chat engine

```powershell
python main.py --ticks 0
```

## STT provider choices

Microphone and system-audio transcription now support these providers in [data/config.json](data/config.json):

- `sherpa_onnx`: local, fast, no API cost
- `deepgram`: cloud STT, stronger transcription quality for daily use
- `accurate`: local Whisper-family fallback for slower offline transcription

Recommended Deepgram setup for daily use:

- provider: `deepgram`
- model: `nova-2`

That is the budget-conscious default wired into the app because it is a practical quality/cost choice for short chunk transcription. If you want to spend more for better accuracy later, switch to `nova-3`.

Set your Deepgram key:

```powershell
setx DEEPGRAM_API_KEY "your-key"
```

Example microphone config:

```json
"microphone": {
  "enabled": true,
  "provider": "deepgram",
  "phrase_seconds": 3,
  "cooldown_seconds": 1,
  "deepgram_api_key_env": "DEEPGRAM_API_KEY",
  "deepgram_model": "nova-2",
  "deepgram_smart_format": true
}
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


## Reset runtime state

To clear generated memory, logs, latest outputs, and archived captures without touching code, config, chatters, or model files:

```powershell
python reset_runtime.py
```

Preview first:

```powershell
python reset_runtime.py --dry-run
```

If you also want the app to ask for permissions again on next boot:

```powershell
python reset_runtime.py --reset-permissions
```


## Large chatter counts

If you increase `runtime.active_chatter_count`, the app now persists extra generated regulars in `data/generated_chatters.json`.
That means large rooms like `32` keep stable usernames and character traits across runs instead of recycling the same few synthetic names.


## Local multimodal provider

The app now supports `ollama` as a fully local multimodal provider for screenshots/camera input.

Recommended local model for this project:
- `qwen2.5vl:3b`

Reason:
- better fit for screenshot-heavy understanding, UI text, documents, and visual reasoning while staying small enough for local parallel use

Good fallback if you want a very simple broadly capable local model:
- `gemma3:4b`

### Ollama setup

Install Ollama, then pull a model:

```powershell
ollama pull qwen2.5vl:3b
```

Optional Windows session tuning for more parallel local requests:

```powershell
$env:OLLAMA_NUM_PARALLEL="6"
$env:OLLAMA_MAX_QUEUE="128"
```

Start Ollama normally so the local API is available on `http://127.0.0.1:11434`.

### App config for local mode

Set the provider block in `data/config.json` to:

```json
"provider": {
  "name": "ollama",
  "model": "qwen2.5vl:3b",
  "ollama_base_url": "http://127.0.0.1:11434",
  "ollama_keep_alive": "10m",
  "ollama_num_ctx": 4096,
  "temperature": 0.9,
  "max_output_tokens": 160,
  "request_timeout_seconds": 25
}
```

When `provider.name` is `ollama`, live chatter generation stays local and the runtime stops trying Gemini-backed roster generation.
