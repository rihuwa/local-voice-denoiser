# Sidon Denoise

A small command-line script that cleans up noisy speech recordings using
[Sidon](https://github.com/sarulab-speech/Sidon) (`sidon-v0.1`).
Output is always 48 kHz mono 16-bit WAV.

## Requirements

- Python 3.10 or newer
- [ffmpeg](https://ffmpeg.org/) available on your PATH
- Python packages: see `requirements.txt`

### Install ffmpeg

- Windows: `winget install ffmpeg` (or download from ffmpeg.org and add it to PATH)
- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt install ffmpeg`

Check it works with `ffmpeg -version`.

### Install the Python packages

CPU only (no GPU needed, works on any machine):

```
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install huggingface_hub
```

With an NVIDIA GPU: install PyTorch using the command from
https://pytorch.org/get-started/locally/ for your CUDA version, then
`pip install huggingface_hub`.

## Usage

```
python denoise.py input.wav
python denoise.py input.mp3 -o clean.wav
python denoise.py input.wav --mix 0.9
python denoise.py input.wav --cpu
```

Any audio or video file that ffmpeg can read works as input.

| Option | Meaning |
|--------|---------|
| `-o`, `--output` | Output file (default: `<input>_clean.wav`) |
| `--mix` | 1.0 = fully restored (default). 0.9 = 90% restored + 10% original. Mixing can sound phasey or doubled, so listen before relying on it. |
| `--cpu` | Run on CPU even if a GPU is available |
| `--chunk` | Chunk length in seconds (default 20). Lower it if you run out of GPU memory. |

## Notes

- The model (about 1 GB per device type) is downloaded from Hugging Face on
  the first run and cached after that.
- CPU mode works but is slower than GPU. If you have a small GPU (for example
  4 GB) and run out of memory, use `--cpu` or lower `--chunk`.

## Credits and license

This script follows the inference steps from the Sidon authors' code
(MIT): https://github.com/sarulab-speech/Sidon
Model: https://huggingface.co/sarulab-speech/sidon-v0.1 (MIT)

This script is released under the MIT License. See `LICENSE`.
