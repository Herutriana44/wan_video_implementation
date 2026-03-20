# WAN 2.2 Text & Image to Video - Web Implementation

Aplikasi web Flask untuk generate video dengan model **WAN 2.2** (Text-to-Video & Image-to-Video) dengan dukungan LoRA dari Civitai.

## Fitur

1. **Civitai Konfigurasi**: Input link model LoRA dan API Key (opsional) via web atau `.env`
2. **Load Model**: Download LoRA `.safetensors` dari Civitai, load ke pipeline
3. **Generation**: Prompt, negative prompt, upload image, parameter (width, height, steps, dll)
4. **Prompt Presets**: Daftar prompt bisa dipilih dari `prompts.py`
5. **Log & Progress**: Tampilan log proses dan progress bar saat generating
6. **Download**: Video hasil + metadata JSON (prompt, negative prompt, filepath, parameter)

## Instalasi

```bash
# Clone (atau gunakan proyek ini)
git clone https://github.com/YOUR_USER/wan_video_implementation.git
cd wan_video_implementation

# Buat virtual env (opsional)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# atau: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Copy .env
cp .env.example .env
# Edit .env jika perlu (CIVITAI_MODEL_LINK, CIVITAI_API_KEY, dll)
```

## Menjalankan

```bash
python app.py
```

Buka http://localhost:5000

## Google Colab / Kaggle

1. Upload proyek ke GitHub (atau gunakan repo ini)
2. Buka [Google Colab](https://colab.research.google.com) atau Kaggle Notebook
3. Jalankan notebook `run_colab.ipynb`:
   - Cell 1: Clone repo (ganti `REPO_URL` dengan URL Anda)
   - Cell 2: Install dependencies
   - Cell 3: Install pyngrok
   - Cell 4: (Opsional) Paste NGROK_TOKEN dari https://ngrok.com
   - Cell 5: `python run_colab.py` - akan muncul URL ngrok, buka di browser

Atau gunakan script langsung:

```python
!git clone https://github.com/YOUR_REPO/wan_video_implementation.git
%cd wan_video_implementation
!pip install flask flask-cors python-dotenv requests pyngrok
!python run_colab.py
```

## Konfigurasi `.env`

| Variabel | Deskripsi |
|----------|-----------|
| `CIVITAI_MODEL_LINK` | Link model Civitai (default via web) |
| `CIVITAI_API_KEY` | API Key Civitai (opsional, untuk model yang butuh auth) |
| `WAN_MODEL_ID` | Model Hugging Face (default: Wan-AI/Wan2.2-TI2V-5B-Diffusers) |
| `MODELS_DIR` | Direktori model |
| `LORA_DIR` | Direktori LoRA |
| `OUTPUT_DIR` | Direktori output video |
| `FLASK_PORT` | Port Flask (default: 5000) |

## Prompt Presets

Edit `prompts.py` untuk menambah/mengubah daftar prompt yang bisa dipilih user:

```python
PROMPT_PRESETS = [
    {"id": "my_preset", "label": "My Preset", "prompt": "Your prompt here"},
]
```

## Persyaratan

- Python 3.10+
- GPU dengan VRAM ≥24GB (mis. RTX 4090) untuk WAN 2.2 TI2V-5B
- PyTorch ≥ 2.4.0

## Lisensi

Mengikuti lisensi model WAN 2.2 (Apache 2.0) dan Civitai ToS.
