# 🌌 PulseChat: Pro AI Context Engine & Stream Companion

PulseChat is a state-of-the-art AI companion suite designed for creators, streamers, and power users. It combines real-time multimodal sensing with a high-performance persona director to create an AI experience that "sees" what you see and reacts to your world with perfect context.

---

## ✨ Key Features

### 🧠 Context-Aware Brain
*   **Multimodal Vision**: Powered by `gemini-3.1-flash-lite-preview` for lighting-fast reasoning.
*   **Smart Screen Sensing**: Restricted to your **second (right-most) monitor** only, ensuring privacy and focused analysis of your gameplay or workspace.
*   **Deep Transcripts**: Real-time microphone and desktop audio analysis using Deepgram Nova-2.

### 🎥 Streamer-First OBS Overlay
*   **Zero-Click Initialization**: The overlay automatically starts your camera and UI without needing manual button prompts.
*   **Premium Glassmorphism**: A stunning, transparent "glass" interface that remains readable over any background.
*   **Twitch-Style Layout**: High-density message stacking with avatar badges, optimized for vertical stream sidebars.
*   **Monitor Separation**: Allows you to run the overlay in OBS while the AI independently watches your secondary screen.

### 🎛️ PulseChat Control Panel
*   **Persona Director**: Effortlessly manage a roster of multiple AI chatters. Tweak their "activity weight" on the fly to control how chatty they are.
*   **Brain Trace**: Real-time console logs showing the AI's internal reasoning, event detection (`DEEP_FOCUS`, `QUIET_STRETCH`), and sensing status.
*   **Hardware Monitoring**: Instant visibility into what the AI is currently focused on, listening to, or "seeing".

---

## 🚀 Quick Start

### 1. Prerequisites
*   **Python 3.10+**
*   **Windows OS** (required for native screen/audio sensing hooks)

### 2. Installation
```powershell
# Clone the repository
git clone https://github.com/notnotdurgesh/chatters.git
cd chatters

# Install dependencies
pip install -r requirements.txt
```

### 3. API Keys
Create a `.env` file or set environment variables:
```powershell
# Required for AI Reasoning
setx GEMINI_API_KEY "your_gemini_key"

# Required for High-Quality Audio Transcription
setx DEEPGRAM_API_KEY "your_deepgram_key"
```

### 4. Zero-Friction Launch
Run the unified launcher to boot the AI Engine, Web UI, and Control Panel all at once:
```powershell
python start.py
```
> [!TIP]
> Use `python start.py --reset true` to clear all past memory and logs for a fresh broadcast session.

---

## 🖥️ Usage & Workflow

### **The Control Panel**
The Command Center for your AI experience.
- **Launch Main UI**: Opens the pulsating chat window in your browser.
- **Launch OBS Overlay**: Specifically for streamers. Opens the zero-click transparent layout.
- **Enabled Chatters**: Toggle specific AI personalities on/off and adjust their frequency sliders.

### **OBS Studio Setup**
1. Launch PulseChat using `start.py`.
2. In OBS, add a **Browser Source**.
3. Set the URL to `http://127.0.0.1:8787/obs`.
4. Set dimensions (e.g., `1920x1080` or a custom sidebar size).
5. **Transparency**: Right-click the source -> **Interact** if you need to manually click "Allow" on the camera prompt (though it usually auto-starts!).

---

## 🛠️ Architecture

| Component | Responsibility | Tech |
| :--- | :--- | :--- |
| **Sensing** | High-speed screen cropping, audio capture, and window tracking. | `PIL`, `ctypes`, `OpenCV` |
| **Brain** | Multi-chatter roster management and reasoning dispatch. | `Gemini 2.0/3.1 SDK` |
| **Director** | Modern GUI for real-time persona and logic control. | `CustomTkinter` |
| **UI** | Glassmorphic web interfaces and WebRTC broadcast layouts. | `HTML5`, `CSS Grid/Flex`, `JS` |

---

## ⚙️ Configuration (`data/config.json`)

Customize the core behavior of your engine:
- `runtime.active_chatter_count`: How many AI personalities are in the room.
- `provider.model`: Defaults to `gemini-3.1-flash-lite-preview` for the best balance of speed and cost.
- `sensing.screenshot_interval_seconds`: How often the AI "looks" at your second monitor.

---

> [!IMPORTANT]
> **Monitor Focus**: By design, PulseChat targets the **right-most** monitor for screenshots. Ensure your gameplay or primary work app is on the correct screen for the AI to react to it.

---
Developed with ❤️ for the next generation of AI-integrated streaming.
