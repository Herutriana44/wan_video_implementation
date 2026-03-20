"""
Modul untuk generate video dengan WAN 2.2 TI2V model.
Mendukung text-to-video dan image-to-video dengan LoRA opsional.
"""

import os
import json
import uuid
from pathlib import Path
from datetime import datetime

# Lazy import untuk avoid load saat startup
_pipe = None
_vae = None


def _get_pipeline(model_id: str, lora_path: str | None, device: str = "cuda"):
    """Load pipeline sekali, cache di memory."""
    global _pipe, _vae

    if _pipe is not None and _vae is not None:
        current_lora = getattr(_pipe, "_loaded_lora", None)
        if current_lora != lora_path:
            try:
                _pipe.unload_lora_weights()
            except Exception:
                pass
            _pipe._loaded_lora = None
            if lora_path and os.path.exists(lora_path):
                _pipe.load_lora_weights(lora_path, adapter_name="civitai_lora")
                _pipe.set_adapters(["civitai_lora"])
                _pipe._loaded_lora = lora_path
        return _pipe

    import torch
    from diffusers import WanPipeline, AutoencoderKLWan
    from diffusers.utils import export_to_video, load_image

    dtype = torch.bfloat16
    if not torch.cuda.is_available():
        device = "cpu"
        dtype = torch.float32

    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=dtype)
    pipe.to(device)

    if lora_path and os.path.exists(lora_path):
        pipe.load_lora_weights(lora_path, adapter_name="civitai_lora")
        pipe.set_adapters(["civitai_lora"])
        pipe._loaded_lora = lora_path
    else:
        pipe._loaded_lora = None

    _pipe = pipe
    _vae = vae
    return pipe


def generate_video(
    prompt: str,
    negative_prompt: str,
    image_path: str | None,
    model_id: str,
    lora_path: str | None,
    output_dir: str,
    height: int = 704,
    width: int = 1280,
    num_frames: int = 121,
    num_inference_steps: int = 50,
    guidance_scale: float = 5.0,
    progress_callback=None,
) -> tuple[bool, str | None, dict | None]:
    """
    Generate video dengan WAN 2.2 TI2V.
    Returns: (success, output_video_path, metadata_dict)
    """
    from diffusers.utils import export_to_video, load_image

    os.makedirs(output_dir, exist_ok=True)
    run_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_filename = f"wan22_{timestamp}_{run_id}.mp4"
    meta_filename = f"wan22_{timestamp}_{run_id}.json"
    output_video = os.path.join(output_dir, video_filename)
    output_meta = os.path.join(output_dir, meta_filename)

    metadata = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "image_path": image_path,
        "model_id": model_id,
        "lora_path": lora_path,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "video_filename": video_filename,
        "generated_at": datetime.now().isoformat(),
    }

    try:
        if progress_callback:
            progress_callback("Loading pipeline...")

        pipe = _get_pipeline(model_id, lora_path)

        if progress_callback:
            progress_callback("Generating video...")

        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "guidance_scale": guidance_scale,
            "num_inference_steps": num_inference_steps,
        }

        if image_path and os.path.exists(image_path):
            image = load_image(image_path)
            kwargs["image"] = image

        # Progress callback jika didukung
        def _callback(pipe, step_index, timestep, callback_kwargs):
            if progress_callback:
                pct = (step_index + 1) / num_inference_steps * 100
                progress_callback(f"Step {step_index + 1}/{num_inference_steps} ({pct:.0f}%)")
            return callback_kwargs

        try:
            output = pipe(**kwargs, callback_on_step_end=_callback).frames[0]
        except TypeError:
            output = pipe(**kwargs).frames[0]
        export_to_video(output, output_video, fps=24)

        metadata["output_path"] = output_video
        metadata["status"] = "success"
        with open(output_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        if progress_callback:
            progress_callback("Video saved successfully!")

        return True, output_video, metadata

    except Exception as e:
        metadata["status"] = "error"
        metadata["error"] = str(e)
        with open(output_meta, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        if progress_callback:
            progress_callback(f"Error: {e}")
        return False, None, metadata
