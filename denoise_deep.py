"""
denoise_deep.py - Step 1: speech denoising with DeepFilterNet (default: DeepFilterNet3).

Usage:
    python denoise_deep.py input.wav
    python denoise_deep.py input.mp3 -o clean.wav
    python denoise_deep.py input.wav --cpu
    python denoise_deep.py input.wav --atten-lim 20
    python denoise_deep.py input.wav --mix 0.9

Needs: torch, torchaudio, deepfilternet, and ffmpeg on PATH.
The model is downloaded on first run (small, from the DeepFilterNet GitHub repo).

Output is always 48 kHz mono 16-bit wav.

DeepFilterNet removes noise; it does not re-synthesize the voice like Sidon, so
it will not fix reverb or missing high frequencies. Because it keeps the original
phase, --mix is safe to use (no phasey/doubled sound):
    1.0 = fully denoised (default)
    0.9 = 90% denoised + 10% original (keeps a bit of natural room tone)
--atten-lim is the other way to keep some noise: it caps the noise reduction in dB.
"""

import os
import sys

# Must happen before torch is imported, otherwise the GPU may still be picked up.
if "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import subprocess
import types
from pathlib import Path

import torch
import torchaudio

PRETRAINED = ("DeepFilterNet3", "DeepFilterNet2", "DeepFilterNet")
CONTEXT_S = 1.0          # seconds of extra audio on each side of a chunk (discarded after)


def patch_torchaudio():
    """df/io.py imports torchaudio.backend.common, which newer torchaudio removed.
    We never use df's own audio loader (ffmpeg does that), so a stub is enough."""
    try:
        from torchaudio.backend.common import AudioMetaData  # noqa: F401
        return
    except Exception:
        pass
    backend = types.ModuleType("torchaudio.backend")
    common = types.ModuleType("torchaudio.backend.common")

    class AudioMetaData:  # minimal stand-in, only used for type hints
        pass

    common.AudioMetaData = AudioMetaData
    backend.common = common
    sys.modules.setdefault("torchaudio.backend", backend)
    sys.modules["torchaudio.backend.common"] = common


def load_audio(src: Path):
    """Decode any audio/video file to mono float32 at its own sample rate."""
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate", "-of", "csv=p=0", str(src)],
            check=True, capture_output=True, text=True)
        if not probe.stdout.strip():
            sys.exit(f"No audio stream in {src}")
        sr = int(probe.stdout.split()[0].strip(","))
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:a:0", "-ac", "1",
             "-f", "f32le", "-"],
            check=True, capture_output=True).stdout
    except FileNotFoundError:
        sys.exit("ffmpeg/ffprobe not found. Install ffmpeg.")
    except subprocess.CalledProcessError as e:
        err = e.stderr if isinstance(e.stderr, str) else e.stderr.decode(errors="ignore")
        sys.exit(f"ffmpeg failed:\n{err}")
    if not raw:
        sys.exit(f"No audio decoded from {src}")
    return torch.frombuffer(bytearray(raw), dtype=torch.float32), sr


def save_audio(path: Path, audio: torch.Tensor, sr: int):
    """Write mono 16-bit wav at the given sample rate."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr),
           "-ac", "1", "-i", "-", "-c:a", "pcm_s16le", "-f", "wav", str(path)]
    try:
        subprocess.run(cmd, input=audio.clamp(-1, 1).contiguous().numpy().tobytes(),
                       check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        sys.exit(f"ffmpeg failed:\n{e.stderr.decode(errors='ignore')}")


def load_model(name: str, post_filter: bool):
    patch_torchaudio()
    try:
        from df.enhance import init_df
    except ImportError as e:
        sys.exit(f"Could not import DeepFilterNet ({e}).\n"
                 "Install it with: pip install deepfilternet  (see the setup notes)")
    model, df_state, _ = init_df(model_base_dir=name, post_filter=post_filter,
                                 log_level="WARNING", log_file=None)
    return model, df_state


def chunk_bounds(n: int, size: int, min_last: int):
    """Chunk boundaries, folding a very short last piece into the one before."""
    bounds = list(range(0, n, size)) + [n]
    if len(bounds) > 2 and n - bounds[-2] < min_last:
        bounds.pop(-2)
    return list(zip(bounds[:-1], bounds[1:]))


def denoise(model, df_state, audio: torch.Tensor, sr: int, chunk_s: float,
            atten_lim_db):
    """Denoise mono audio already at the model's sample rate.

    Each chunk is processed with CONTEXT_S of extra audio on both sides so the
    model's internal state is warmed up; only the middle part is kept."""
    from df.enhance import enhance

    n = audio.numel()
    ctx = int(CONTEXT_S * sr)
    spans = chunk_bounds(n, int(chunk_s * sr), sr)
    out = []
    for i, (s, e) in enumerate(spans, 1):
        print(f"  chunk {i}/{len(spans)}")
        a, b = max(0, s - ctx), min(n, e + ctx)
        seg = audio[a:b].unsqueeze(0).contiguous()
        res = enhance(model, df_state, seg, atten_lim_db=atten_lim_db)
        res = res.reshape(-1).float().cpu()
        out.append(res[s - a: s - a + (e - s)])
    return torch.cat(out)


def main():
    parser = argparse.ArgumentParser(description="DeepFilterNet speech denoising",
                                     allow_abbrev=False)
    parser.add_argument("input", help="input audio file")
    parser.add_argument("-o", "--output", help="output wav file")
    parser.add_argument("--mix", type=float, default=1.0,
                        help="0.0-1.0, amount of denoised audio (default 1.0)")
    parser.add_argument("--atten-lim", type=float, default=None,
                        help="max noise reduction in dB, e.g. 20. Lower = keeps more "
                             "noise but sounds more natural (default: no limit)")
    parser.add_argument("--model", default="DeepFilterNet3", choices=PRETRAINED,
                        help="pretrained model (default DeepFilterNet3)")
    parser.add_argument("--pf", action="store_true",
                        help="enable the post-filter (extra noise reduction, can sound "
                             "slightly more processed)")
    parser.add_argument("--cpu", action="store_true",
                        help="run on CPU only (ignore the GPU)")
    parser.add_argument("--chunk", type=float, default=60.0,
                        help="chunk length in seconds (default 60). Lower it if you run "
                             "out of memory on very long files")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"File not found: {src}")
    if not 0.0 <= args.mix <= 1.0:
        sys.exit("--mix must be between 0.0 and 1.0")
    if args.chunk < 2.0:
        sys.exit("--chunk must be at least 2 seconds")
    if args.atten_lim is not None and args.atten_lim < 0:
        sys.exit("--atten-lim must be 0 or more (dB)")

    out = Path(args.output) if args.output else src.with_name(src.stem + "_clean.wav")
    if out.resolve() == src.resolve():
        sys.exit("Output would overwrite the input")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    print("Loading audio...")
    audio, sr = load_audio(src)

    print(f"Loading model ({args.model}, {device})...")
    model, df_state = load_model(args.model, args.pf)
    model_sr = df_state.sr()

    if sr != model_sr:
        audio = torchaudio.functional.resample(audio.view(1, -1), sr, model_sr).view(-1)

    print("Denoising...")
    cleaned = denoise(model, df_state, audio, model_sr, args.chunk, args.atten_lim)

    if args.mix < 1.0:
        n = min(audio.numel(), cleaned.numel())
        cleaned = args.mix * cleaned[:n] + (1.0 - args.mix) * audio[:n]

    save_audio(out, cleaned, model_sr)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
