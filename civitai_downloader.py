"""
Modul untuk download model LoRA dari Civitai.
Mendukung link format: https://civitai.com/models/12345 atau dengan modelVersionId
"""

import os
import re
import requests
from pathlib import Path


def parse_civitai_url(url: str) -> tuple[int | None, int | None]:
    """
    Parse URL Civitai untuk mendapatkan modelId dan modelVersionId.
    Returns: (model_id, model_version_id)
    """
    if not url or not url.strip():
        return None, None

    url = url.strip()
    model_id = None
    model_version_id = None

    # Format: modelVersionId=12345
    vid_match = re.search(r"modelVersionId=(\d+)", url, re.IGNORECASE)
    if vid_match:
        model_version_id = int(vid_match.group(1))

    # Format: models/12345
    mid_match = re.search(r"models/(\d+)", url, re.IGNORECASE)
    if mid_match:
        model_id = int(mid_match.group(1))

    return model_id, model_version_id


def get_model_version_id(model_id: int, model_version_id: int | None, api_key: str | None) -> int | None:
    """
    Jika model_version_id sudah ada, return. Jika hanya model_id, fetch latest version dari API.
    """
    if model_version_id:
        return model_version_id

    if not model_id:
        return None

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"https://civitai.com/api/v1/models/{model_id}"
    try:
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        versions = data.get("modelVersions", [])
        if versions:
            return versions[0].get("id")
    except Exception:
        pass
    return None


def get_version_files(model_version_id: int, api_key: str | None) -> list[dict]:
    """Ambil daftar files dari model version, filter .safetensors"""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"https://civitai.com/api/v1/model-versions/{model_version_id}"
    try:
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        files = data.get("files", [])
        # Filter hanya .safetensors untuk LoRA
        return [f for f in files if f.get("name", "").lower().endswith(".safetensors")]
    except Exception:
        return []


def download_lora_from_civitai(
    model_link: str,
    api_key: str | None,
    output_dir: str,
    progress_callback=None,
) -> tuple[bool, str, str | None]:
    """
    Download LoRA .safetensors dari Civitai.
    Returns: (success, message, filepath_or_none)
    """
    model_id, model_version_id = parse_civitai_url(model_link)
    if not model_id and not model_version_id:
        return False, "Invalid Civitai URL. Format: https://civitai.com/models/12345 or with modelVersionId", None

    version_id = get_model_version_id(model_id, model_version_id, api_key)
    if not version_id:
        return False, "Could not get model version. Check API key if model requires auth.", None

    files = get_version_files(version_id, api_key)
    if not files:
        return False, "No .safetensors file found in this model version.", None

    # Ambil file pertama (biasanya primary) atau primary
    file_info = next((f for f in files if f.get("primary")), files[0])
    filename = file_info.get("name", "lora.safetensors")
    download_url = file_info.get("downloadUrl")

    if not download_url:
        # Fallback: build download URL
        token_param = f"&token={api_key}" if api_key else ""
        download_url = f"https://civitai.com/api/download/models/{version_id}?type=Model&format=SafeTensor{token_param}"

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)

    if os.path.exists(output_path):
        if progress_callback:
            progress_callback(f"Model already exists: {output_path}")
        return True, f"Model already exists: {filename}", output_path

    try:
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if progress_callback:
            progress_callback(f"Downloading {filename}...")

        resp = requests.get(download_url, headers=headers, stream=True, timeout=60)
        resp.raise_for_status()

        # Handle redirect - follow to get actual file
        if resp.history:
            final_url = resp.url
            resp = requests.get(final_url, stream=True, timeout=60)

        total = int(resp.headers.get("content-length", 0))
        downloaded = 0

        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback and total > 0:
                        pct = (downloaded / total) * 100
                        progress_callback(f"Downloading: {pct:.1f}%")

        if progress_callback:
            progress_callback(f"Download complete: {filename}")
        return True, f"Downloaded: {filename}", output_path

    except Exception as e:
        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        return False, str(e), None
