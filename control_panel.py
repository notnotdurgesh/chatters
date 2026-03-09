import os
import sys
import json
import time
import subprocess
import webbrowser
import threading
from pathlib import Path
try:
    import customtkinter as ctk  # type: ignore
except ImportError:
    print("FATAL: customtkinter is not installed. Please run `pip install customtkinter`.")
    sys.exit(1)

# Ensure modern, premium dark setup
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
RUNTIME_STATE_PATH = DATA_DIR / "runtime_state.json"
CHATTERS_PATH = DATA_DIR / "chatters.json"

class PulseChatControlPanel(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("PulseChat Director | Live Logic & Context Engine")
        self.geometry("1400x850")
        self.minsize(1000, 600)
        
        # Grid Layout
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1, minsize=400) # Left Monitor
        self.grid_columnconfigure(1, weight=2, minsize=600) # Right Roster
        
        # Load local state
        self.running = True
        self.last_state_ts = ""
        self.chatter_widgets = {}
        self.base_chatters = []
        
        # Pre-seed the roster in memory to build the UI immediately
        self._load_base_roster()
        
        self.setup_ui()
        
        # Start background poller
        self.poller_thread = threading.Thread(target=self._poll_state, daemon=True)
        self.poller_thread.start()

    def _load_base_roster(self):
        try:
            with open(CHATTERS_PATH, "r", encoding="utf-8") as f:
                self.base_chatters = json.load(f)
        except Exception:
            self.base_chatters = []

    def setup_ui(self):
        # LEFT PANE: Monitor & Logic
        self.left_frame = ctk.CTkFrame(self, corner_radius=10, fg_color="#1e1e24")
        self.left_frame.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")
        self.left_frame.grid_rowconfigure(3, weight=1)
        
        # Engine Engine Header
        self.engine_header = ctk.CTkLabel(
            self.left_frame, 
            text="ENGINE CONTEXT & LOGIC", 
            font=ctk.CTkFont(family="Inter", size=18, weight="bold"),
            text_color="#4cc9f0"
        )
        self.engine_header.grid(row=0, column=0, padx=20, pady=(20, 5), sticky="w")
        
        # Status / Hardware Indicator
        self.hardware_frame = ctk.CTkFrame(self.left_frame, fg_color="transparent")
        self.hardware_frame.grid(row=1, column=0, padx=20, pady=5, sticky="ew")
        
        self.lbl_focus = ctk.CTkLabel(self.hardware_frame, text="Current Focus: Offline", font=ctk.CTkFont(size=14))
        self.lbl_focus.pack(anchor="w", pady=2)
        self.lbl_mic = ctk.CTkLabel(self.hardware_frame, text="Mic Activity: None", font=ctk.CTkFont(size=14))
        self.lbl_mic.pack(anchor="w", pady=2)
        self.lbl_sys = ctk.CTkLabel(self.hardware_frame, text="Desktop Audio: None", font=ctk.CTkFont(size=14))
        self.lbl_sys.pack(anchor="w", pady=2)

        self.lbl_engine_stats = ctk.CTkLabel(
            self.hardware_frame, 
            text="Pending: 0 | Inflight: 0", 
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#fca311"
        )
        self.lbl_engine_stats.pack(anchor="w", pady=(10, 0))

        # Recent Events / Internal Logic Trace
        self.events_header = ctk.CTkLabel(
            self.left_frame, 
            text="INTERNAL BRAIN PROCESSES", 
            font=ctk.CTkFont(family="Inter", size=14, weight="bold"),
            text_color="#a0a0a0"
        )
        self.events_header.grid(row=2, column=0, padx=20, pady=(20, 5), sticky="w")
        
        self.logic_box = ctk.CTkTextbox(self.left_frame, font=ctk.CTkFont(family="Consolas", size=13), fg_color="#121214", text_color="#00f5d4")
        self.logic_box.grid(row=3, column=0, padx=20, pady=5, sticky="nsew")
        self.logic_box.insert("0.0", "Waiting for AI Engine ticks...\nStart `python main.py`\n")
        self.logic_box.configure(state="disabled")
        
        # Pop Out Web UI Buttons
        self.button_frame = ctk.CTkFrame(self.left_frame, fg_color="transparent")
        self.button_frame.grid(row=4, column=0, padx=20, pady=20, sticky="ew")
        self.button_frame.grid_columnconfigure(0, weight=1)
        self.button_frame.grid_columnconfigure(1, weight=1)

        self.btn_popout = ctk.CTkButton(
            self.button_frame, 
            text="Launch Main UI ↗", 
            font=ctk.CTkFont(size=14, weight="bold"),
            height=45,
            fg_color="#4361ee",
            hover_color="#3a0ca3",
            command=self._launch_ui
        )
        self.btn_popout.grid(row=0, column=0, padx=(0, 5), sticky="ew")

        self.btn_obs_popout = ctk.CTkButton(
            self.button_frame, 
            text="Launch OBS Overlay ↗", 
            font=ctk.CTkFont(size=14, weight="bold"),
            height=45,
            fg_color="#f72585",
            hover_color="#b5179e",
            command=self._launch_obs_ui
        )
        self.btn_obs_popout.grid(row=0, column=1, padx=(5, 0), sticky="ew")

        # RIGHT PANE: Persona Director
        self.right_frame = ctk.CTkFrame(self, corner_radius=10, fg_color="#1a1a1d")
        self.right_frame.grid(row=0, column=1, padx=(0, 15), pady=15, sticky="nsew")
        self.right_frame.grid_rowconfigure(1, weight=1)
        self.right_frame.grid_columnconfigure(0, weight=1)
        
        self.roster_header = ctk.CTkLabel(
            self.right_frame, 
            text="PERSONA DIRECTOR - CHOOSE CHATTERS", 
            font=ctk.CTkFont(family="Inter", size=18, weight="bold"),
            text_color="#f72585"
        )
        self.roster_header.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="w")
        
        # Scrollable grid of chatters
        self.scroll_roster = ctk.CTkScrollableFrame(self.right_frame, fg_color="transparent")
        self.scroll_roster.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")
        self.scroll_roster.grid_columnconfigure(0, weight=1)
        self.scroll_roster.grid_columnconfigure(1, weight=1)
        self.scroll_roster.grid_columnconfigure(2, weight=1)
        
        self._build_roster_ui()

    def _build_roster_ui(self):
        # Build cards for each chatter
        col = 0
        row = 0
        
        for ch in self.base_chatters:
            username = ch.get("username", "Unknown")
            weight = ch.get("activity_weight", 1.0)
            
            card = ctk.CTkFrame(self.scroll_roster, corner_radius=8, fg_color="#2b2d42" if weight > 0 else "#222222")
            card.grid(row=row, column=col, padx=10, pady=10, sticky="nsew")
            
            name_lbl = ctk.CTkLabel(card, text=username, font=ctk.CTkFont(size=16, weight="bold"), text_color="#ffffff" if weight > 0 else "#666666")
            name_lbl.pack(anchor="w", padx=15, pady=(15, 0))
            
            arch_lbl = ctk.CTkLabel(card, text=ch.get("archetype", "Regular"), font=ctk.CTkFont(size=12), text_color="#8d99ae")
            arch_lbl.pack(anchor="w", padx=15, pady=(0, 10))
            
            # Switch & Slider logic
            slider_var = ctk.DoubleVar(value=weight)
            enabled_var = ctk.BooleanVar(value=(weight > 0.0))
            
            def slider_event(val, uname=username, c_frame=card, c_namel=name_lbl, svar=slider_var, evar=enabled_var):
                if val <= 0.05:
                    svar.set(0.0)
                    evar.set(False)
                    c_frame.configure(fg_color="#222222")
                    c_namel.configure(text_color="#666666")
                else:
                    evar.set(True)
                    c_frame.configure(fg_color="#2b2d42")
                    c_namel.configure(text_color="#ffffff")
                self._update_chatter_weight(uname, svar.get())

            def switch_event(uname=username, c_frame=card, c_namel=name_lbl, svar=slider_var, evar=enabled_var):
                if evar.get():
                    svar.set(1.0)
                    c_frame.configure(fg_color="#2b2d42")
                    c_namel.configure(text_color="#ffffff")
                else:
                    svar.set(0.0)
                    c_frame.configure(fg_color="#222222")
                    c_namel.configure(text_color="#666666")
                self._update_chatter_weight(uname, svar.get())

            switch = ctk.CTkSwitch(card, text="Enabled", variable=enabled_var, command=switch_event, progress_color="#4cc9f0")
            switch.pack(anchor="w", padx=15, pady=5)
            
            slider = ctk.CTkSlider(card, from_=0.0, to=2.0, number_of_steps=20, variable=slider_var, command=slider_event, button_color="#f72585", progress_color="#b5179e")
            slider.pack(anchor="w", padx=15, pady=(5, 15), fill="x")
            
            self.chatter_widgets[username] = {
                "card": card,
                "name_lbl": name_lbl,
                "switch_var": enabled_var,
                "slider_var": slider_var
            }
            
            col += 1
            if col > 2:
                col = 0
                row += 1

    def _update_chatter_weight(self, target_username: str, new_weight: float):
        try:
            with open(CHATTERS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            for ch in data:
                if ch.get("username", "") == target_username:
                    ch["activity_weight"] = round(new_weight, 2)
                    break
                    
            with open(CHATTERS_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Failed to update chatters: {e}")

    def _launch_ui(self):
        # We start serve_ui.py if we can, but mostly we just pop the browser
        def run_serve():
            try:
                subprocess.Popen([sys.executable, "serve_ui.py"], cwd=str(APP_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass
        t = threading.Thread(target=run_serve, daemon=True)
        t.start()
        
        # Give it a second to boot
        def open_browser():
            import webbrowser
            webbrowser.open("http://127.0.0.1:8787")
            
        self.after(500, open_browser)

    def _launch_obs_ui(self):
        # Ensure server is running
        def run_serve():
            try:
                subprocess.Popen([sys.executable, "serve_ui.py"], cwd=str(APP_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass
        t = threading.Thread(target=run_serve, daemon=True)
        t.start()
        
        def open_browser():
            import webbrowser
            webbrowser.open("http://127.0.0.1:8787/obs")
            
        self.after(500, open_browser)

    def _poll_state(self):
        while self.running:
            if RUNTIME_STATE_PATH.exists():
                try:
                    with open(RUNTIME_STATE_PATH, "r", encoding="utf-8") as f:
                        state = json.load(f)
                    
                    updated = state.get("updated_at", "")
                    if updated != self.last_state_ts:
                        self.last_state_ts = updated
                        # Push UI updates to main thread
                        self.after(0, lambda s=state: self._update_monitor_ui(s))
                except Exception:
                    pass
            time.sleep(0.5)

    def _update_monitor_ui(self, state: dict):
        ctx = state.get("context", {})
        focus = ctx.get("focus", {})
        app_name = focus.get("app_name", "None")
        win_title = focus.get("window_title", "None")
        
        events = state.get("events", [])
        sys_txt = ctx.get("system_audio", {}).get("text", "")
        mic_txt = ctx.get("transcript", {}).get("text", "")
        
        pending_count = state.get("pending_messages", 0)
        inflight_count = state.get("inflight_generations", 0)
        
        # Hardware Status
        self.lbl_focus.configure(text=f"Focus: {app_name} | {win_title[:30] + '...' if len(win_title) > 30 else win_title}")
        self.lbl_mic.configure(text=f"Mic: {mic_txt[:40] + '...' if len(mic_txt) > 40 else (mic_txt or 'Listening...')}")
        self.lbl_sys.configure(text=f"Desktop: {sys_txt[:40] + '...' if len(sys_txt) > 40 else (sys_txt or 'Listening...')}")
        
        stat_color = "#fca311" if pending_count == 0 and inflight_count == 0 else "#06d6a0"
        self.lbl_engine_stats.configure(
            text=f"Generations Pending: {pending_count} | Analyzing: {inflight_count}",
            text_color=stat_color
        )
        
        # Logic / Event Traces
        trace_lines = []
        for ev in reversed(events):
            trace_lines.append(f"> [{ev.get('kind', 'EVENT')}] {ev.get('detail', '')}")
            
        typing = state.get("typing_usernames", [])
        if typing:
            trace_lines.insert(0, f">> AWAITING AI: {', '.join(typing)}")
            
        if not trace_lines:
            trace_lines.append("> Waiting for observable events...")
            
        trace_str = "\n".join(trace_lines[:15])  # Keep last 15 traces
        
        self.logic_box.configure(state="normal")
        self.logic_box.delete("0.0", "end")
        self.logic_box.insert("0.0", trace_str + "\n")
        self.logic_box.configure(state="disabled")

    def on_closing(self):
        self.running = False
        self.destroy()

if __name__ == "__main__":
    app = PulseChatControlPanel()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
