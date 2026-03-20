"""
Flask Web App untuk WAN 2.2 Text & Image to Video.
"""

import os
import json
import threading
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

# Paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = os.getenv("MODELS_DIR", str(BASE_DIR / "models"))
LORA_DIR = os.getenv("LORA_DIR", str(BASE_DIR / "models" / "lora"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", str(BASE_DIR / "outputs"))
UPLOAD_DIR = os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads"))
WAN_MODEL_ID = os.getenv("WAN_MODEL_ID", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")

# Global state untuk progress & logs
_generation_state = {
    "status": "idle",  # idle | loading | downloading | generating | done | error
    "progress": 0,
    "progress_text": "",
    "logs": [],
    "result": None,  # {video_path, meta_path}
    "error": None,
}

_app = Flask(__name__)
CORS(_app)
_app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB upload
_app.config["UPLOAD_EXTENSIONS"] = {".jpg", ".jpeg", ".png", ".webp"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LORA_DIR, exist_ok=True)


def _log(msg: str):
    _generation_state["logs"].append(msg)
    _generation_state["progress_text"] = msg
    # Keep last 100 logs
    if len(_generation_state["logs"]) > 100:
        _generation_state["logs"] = _generation_state["logs"][-100:]


def _set_progress(pct: float, text: str = ""):
    _generation_state["progress"] = min(100, max(0, pct))
    if text:
        _generation_state["progress_text"] = text


@_app.route("/")
def index():
    from prompts import PROMPT_PRESETS, DEFAULT_NEGATIVE_PROMPT

    return render_template(
        "index.html",
        prompt_presets=PROMPT_PRESETS,
        default_negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        default_model_link=os.getenv("CIVITAI_MODEL_LINK", ""),
        default_api_key=os.getenv("CIVITAI_API_KEY", ""),
    )


@_app.route("/api/config", methods=["GET", "POST"])
def config():
    """Get/set Civitai config (bisa disimpan di session/file untuk persist)."""
    if request.method == "POST":
        data = request.get_json() or {}
        # Bisa extend: simpan ke file config
        return jsonify({"ok": True})
    return jsonify({
        "civitai_model_link": os.getenv("CIVITAI_MODEL_LINK", ""),
        "civitai_api_key": os.getenv("CIVITAI_API_KEY", ""),
    })


@_app.route("/api/load-model", methods=["POST"])
def load_model():
    """Download dari Civitai (jika perlu) dan load LoRA model."""
    global _generation_state
    _generation_state["status"] = "loading"
    _generation_state["logs"] = []
    _generation_state["error"] = None

    data = request.get_json() or {}
    model_link = data.get("model_link", "").strip() or os.getenv("CIVITAI_MODEL_LINK", "")
    api_key = data.get("api_key", "").strip() or os.getenv("CIVITAI_API_KEY", "")

    if not model_link:
        _generation_state["status"] = "error"
        _generation_state["error"] = "Model link is required"
        return jsonify({"ok": False, "error": "Model link is required"})

    def _run():
        global _generation_state
        try:
            from civitai_downloader import download_lora_from_civitai

            def _cb(msg):
                _log(msg)
                if "%" in str(msg):
                    try:
                        pct = float(msg.split(":")[-1].strip().replace("%", ""))
                        _set_progress(pct, msg)
                    except ValueError:
                        pass

            _set_progress(0, "Starting download...")
            success, message, filepath = download_lora_from_civitai(
                model_link, api_key or None, LORA_DIR, progress_callback=_cb
            )
            if success:
                _generation_state["status"] = "done"
                _generation_state["result"] = {"lora_path": filepath}
                _set_progress(100, "Model loaded successfully")
            else:
                _generation_state["status"] = "error"
                _generation_state["error"] = message
        except Exception as e:
            _generation_state["status"] = "error"
            _generation_state["error"] = str(e)
            _log(str(e))

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"ok": True, "message": "Load started"})


@_app.route("/api/generate", methods=["POST"])
def generate():
    """Generate video dari form data."""
    global _generation_state
    _generation_state["status"] = "generating"
    _generation_state["logs"] = []
    _generation_state["progress"] = 0
    _generation_state["error"] = None
    _generation_state["result"] = None

    prompt = request.form.get("prompt", "").strip()
    negative_prompt = request.form.get("negative_prompt", "").strip()
    model_link = request.form.get("model_link", "").strip() or os.getenv("CIVITAI_MODEL_LINK", "")
    api_key = request.form.get("api_key", "").strip() or os.getenv("CIVITAI_API_KEY", "")
    height = int(request.form.get("height", 704))
    width = int(request.form.get("width", 1280))
    num_frames = int(request.form.get("num_frames", 121))
    num_inference_steps = int(request.form.get("num_inference_steps", 50))
    guidance_scale = float(request.form.get("guidance_scale", 5.0))

    image_file = request.files.get("image")
    image_path = None
    if image_file and image_file.filename:
        ext = Path(image_file.filename).suffix.lower()
        if ext in _app.config["UPLOAD_EXTENSIONS"]:
            fn = f"upload_{os.urandom(8).hex()}{ext}"
            image_path = os.path.join(UPLOAD_DIR, fn)
            image_file.save(image_path)

    if not prompt:
        _generation_state["status"] = "error"
        _generation_state["error"] = "Prompt is required"
        return jsonify({"ok": False, "error": "Prompt is required"})

    lora_path = None
    if model_link:
        from civitai_downloader import download_lora_from_civitai, parse_civitai_url, get_model_version_id, get_version_files

        mid, mvid = parse_civitai_url(model_link)
        vid = get_model_version_id(mid, mvid, api_key or None)
        if vid:
            files = get_version_files(vid, api_key or None)
            safet = [f for f in files if f.get("name", "").lower().endswith(".safetensors")]
            if safet:
                fname = safet[0].get("name", "lora.safetensors")
                lora_path = os.path.join(LORA_DIR, fname)
                if not os.path.exists(lora_path):
                    success, _, fp = download_lora_from_civitai(model_link, api_key or None, LORA_DIR)
                    if success and fp:
                        lora_path = fp

    def _run():
        global _generation_state
        try:
            from video_generator import generate_video

            def _cb(msg):
                _log(msg)
                if "Step" in str(msg):
                    try:
                        pct = float(msg.split("(")[-1].replace("%)", ""))
                        _set_progress(pct, msg)
                    except ValueError:
                        pass

            _log("Starting video generation...")
            success, video_path, meta = generate_video(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image_path=image_path,
                model_id=WAN_MODEL_ID,
                lora_path=lora_path,
                output_dir=OUTPUT_DIR,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                progress_callback=_cb,
            )
            if success and video_path:
                meta_path = video_path.replace(".mp4", ".json")
                _generation_state["status"] = "done"
                _generation_state["result"] = {
                    "video_path": video_path,
                    "meta_path": meta_path,
                    "video_filename": os.path.basename(video_path),
                    "meta_filename": os.path.basename(meta_path),
                }
                _set_progress(100, "Video generated successfully!")
            else:
                _generation_state["status"] = "error"
                _generation_state["error"] = meta.get("error", "Unknown error") if meta else "Generation failed"
        except Exception as e:
            _generation_state["status"] = "error"
            _generation_state["error"] = str(e)
            _log(str(e))

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"ok": True, "message": "Generation started"})


@_app.route("/api/status")
def status():
    """Poll untuk progress & logs."""
    return jsonify({
        "status": _generation_state["status"],
        "progress": _generation_state["progress"],
        "progress_text": _generation_state["progress_text"],
        "logs": _generation_state["logs"],
        "result": _generation_state["result"],
        "error": _generation_state["error"],
    })


@_app.route("/api/download/<path:filename>")
def download(filename):
    """Download video atau metadata."""
    # Security: hanya allow filename dalam OUTPUT_DIR
    if ".." in filename or "/" in filename.replace("\\", "/").strip("/"):
        return jsonify({"error": "Invalid path"}), 400
    base = Path(OUTPUT_DIR)
    fp = base / os.path.basename(filename)
    if not fp.exists():
        return jsonify({"error": "File not found"}), 404
    return send_file(fp, as_attachment=True, download_name=os.path.basename(filename))


def main():
    port = int(os.getenv("FLASK_PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    _app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)


if __name__ == "__main__":
    main()
