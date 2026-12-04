# Local Voice Denoiser

Remove background noise from voice recordings, locally on your own computer.
It works on any audio or video file that ffmpeg can read and writes a clean
48 kHz mono WAV. It runs fine on CPU, so no GPU is needed.

It uses [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), an
open-source speech enhancement model. It only removes noise and does not
re-synthesize the voice, so recordings with several speakers or loud noise
keep the original voices.

## Requirements

- Python 3.10 or newer
- [ffmpeg](https://ffmpeg.org/) (with ffprobe) on your PATH
- Python packages: see `requirements.txt`

### Install ffmpeg

- Windows: `winget install ffmpeg`
- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt install ffmpeg`

Check it works with `ffmpeg -version`.

### Install the Python packages

CPU only (works on any machine):

```
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install deepfilternet
```

With an NVIDIA GPU, install PyTorch from https://pytorch.org/get-started/locally/
first, then run `pip install deepfilternet`.

The DeepFilterNet model is downloaded automatically the first time you run
the script (it is small).

## Usage

```
python denoise_deep.py input.wav
python denoise_deep.py input.mp3 -o clean.wav
python denoise_deep.py input.wav --cpu
python denoise_deep.py input.wav --atten-lim 20
python denoise_deep.py input.wav --mix 0.9
```

## Options

| Option | Meaning |
|--------|---------|
| `-o`, `--output` | Output file (default: `<input>_clean.wav`) |
| `--mix` | 1.0 = fully denoised (default). 0.9 = 90% denoised + 10% original, which keeps a little natural room tone. |
| `--atten-lim` | Caps the noise reduction in dB (for example 20). Lower values keep more noise but sound more natural. |
| `--model` | `DeepFilterNet3` (default), `DeepFilterNet2` or `DeepFilterNet` |
| `--pf` | Enable the post-filter: extra noise reduction, but can sound slightly more processed |
| `--cpu` | Run on CPU even if a GPU is available |
| `--chunk` | Chunk length in seconds (default 60). Lower it if you run out of memory on very long files |

## Notes

- This tool removes noise. It will not fix reverb or restore missing high
  frequencies.
- Output is always 48 kHz mono 16-bit WAV.
- Listen to the result before relying on it. Results depend on the recording.
- - Tested on Windows with Python 3.10, torch 2.6.0, torchaudio 2.6.0 and
  deepfilternet 0.5.6.

## Credits and license

Uses [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) by Hendrik
Schröter et al., which is dual-licensed under MIT or Apache-2.0.

This script is released under the MIT License. See `LICENSE`.
