#!/usr/bin/env python3
"""
Script untuk menjalankan WAN 2.2 Web App di Google Colab / Kaggle dengan ngrok.
Jalankan: python run_colab.py

Atau di Colab:
!git clone https://github.com/YOUR_REPO/wan_video_implementation.git
%cd wan_video_implementation
!pip install flask flask-cors python-dotenv requests pyngrok
!python run_colab.py
"""

import os
import sys
import subprocess
import threading
import time
from pathlib import Path

# Detect Colab/Kaggle
IS_COLAB = "google.colab" in sys.modules
IS_KAGGLE = "KAGGLE_KERNEL_RUNNABLE" in os.environ

def main():
    base_dir = Path(__file__).resolve().parent
    os.chdir(base_dir)

    port = int(os.getenv("FLASK_PORT", 5000))

    # Install pyngrok if not present
    try:
        from pyngrok import ngrok
    except ImportError:
        print("Installing pyngrok...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyngrok"])
        from pyngrok import ngrok

    # Ngrok token dari env (untuk akun gratis, daftar di ngrok.com)
    token = os.getenv("NGROK_AUTH_TOKEN", "")
    if token:
        ngrok.set_auth_token(token)

    # Start Flask di background dulu (ngrok perlu port yang sudah listen)
    env = os.environ.copy()
    env["FLASK_PORT"] = str(port)

    proc = subprocess.Popen(
        [sys.executable, "app.py"],
        cwd=str(base_dir),
        env=env,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )

    time.sleep(2)  # Tunggu Flask siap

    # Start ngrok tunnel
    print("Starting ngrok tunnel...")
    public_url = ngrok.connect(port)
    print(f"\n{'='*60}")
    print(f"  WAN 2.2 Web App")
    print(f"  URL: {public_url}")
    print(f"  Buka link di atas di browser")
    print(f"{'='*60}\n")

    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
    finally:
        ngrok.kill()


if __name__ == "__main__":
    main()
