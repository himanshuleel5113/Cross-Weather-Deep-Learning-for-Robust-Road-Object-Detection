"""
Launcher for the Cross-Weather Object Detection Studio UI.
Starts the Flask server and opens the browser.
"""
import sys
import os
import time
import webbrowser
from pathlib import Path

# Add project root and ui folder to sys.path
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR
UI_DIR = PROJECT_DIR / "ui"

sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(UI_DIR))

# Import the Flask app from app.py
from app import app, PROJECT_ROOT, get_yolo_model

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  STARTING CROSS-WEATHER OBJECT DETECTION STUDIO")
    print("  Cross-Weather Deep Learning for Road Object Detection")
    print("  Author: Himanshu Leel")
    print("=" * 70 + "\n")
    
    # Preload baseline model
    try:
        print("  [1/2] Preloading YOLO11 baseline_mixed weights...")
        get_yolo_model("baseline_mixed")
        print("  ✓ Model ready!")
    except Exception as e:
        print(f"  [WARN] Preload skipped: {e}")

    url = "http://127.0.0.1:5000"
    print(f"  [2/2] Launching Web UI at: {url}")
    
    # Open browser after a short delay
    def open_browser():
        time.sleep(1.2)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    import threading
    threading.Thread(target=open_browser, daemon=True).start()

    print("\n  >>> App is live at http://127.0.0.1:5000 (Press Ctrl+C to stop) <<<\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
