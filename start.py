import argparse
import subprocess
import sys
import time
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Unified launcher for PulseChat AI Engine, Web UI, and Desktop Control Panel.")
    parser.add_argument("--reset", type=str, choices=["true", "false"], default="false", help="Set to 'true' to completely reset all runtime memory, captures, and logs before starting.")
    args = parser.parse_args()

    app_dir = Path(__file__).resolve().parent

    if args.reset == "true":
        print(">>> Dispatched Runtime Reset...")
        try:
            subprocess.run([sys.executable, "reset_runtime.py"], cwd=str(app_dir), check=True)
            print(">>> Runtime cleared successfully.\n")
        except subprocess.CalledProcessError:
            print("!!! Failed to reset runtime. Aborting start.")
            sys.exit(1)

    print(">>> Booting PulseChat Suite...")
    
    processes = []
    
    try:
        # 1. Start the core AI Engine
        print(">>> Starting AI Engine (main.py)")
        p_engine = subprocess.Popen([sys.executable, "main.py", "--ticks", "0"], cwd=str(app_dir))
        processes.append(("AI Engine", p_engine))
        
        # Give the engine a very brief moment to spin up its sensors
        time.sleep(1.0)
        
        # 2. Start the Web UI Server
        print(">>> Starting Web UI Server (serve_ui.py)")
        p_ui = subprocess.Popen([sys.executable, "serve_ui.py"], cwd=str(app_dir))
        processes.append(("Web UI", p_ui))
        
        time.sleep(1.0)
        
        # 3. Start the Desktop Control Panel
        print(">>> Starting Desktop Control Panel (control_panel.py)")
        p_cp = subprocess.Popen([sys.executable, "control_panel.py"], cwd=str(app_dir))
        processes.append(("Control Panel", p_cp))

        print("\n>>> All systems live. Close the Control Panel or press Ctrl+C to shut everything down.\n")
        
        # Wait for control panel to close or user interrupt
        p_cp.wait()
        
    except KeyboardInterrupt:
        print("\n>>> Received shutdown signal. Terminating all processes...")
    finally:
        for name, proc in processes:
            if proc.poll() is None:
                print(f">>> Stopping {name}...")
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print(">>> PulseChat Suite shutdown complete.")

if __name__ == "__main__":
    main()
