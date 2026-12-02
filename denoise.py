"""
denoise.py - Step 1: speech restoration with Sidon (sidon-v0.1).

Usage:
    python denoise.py input.wav
    python denoise.py input.mp3 -o clean.wav
    python denoise.py input.wav --mix 0.9

Needs: torch, torchaudio, huggingface_hub, and ffmpeg on PATH.
The model (about 1 GB per device type) is downloaded on first run.

Output is always 48 kHz mono 16-bit wav.

--mix controls how much restored audio is used:
    1.0 = fully restored (default)
    0.9 = 90% restored + 10% original
Sidon re-synthesizes the voice, so mixing can sound phasey or doubled.
Listen before relying on it.

Inference steps follow the Sidon authors' code (MIT):
https://github.com/sarulab-speech/Sidon
"""

import argparse
import subprocess
import sys
from pathlib import Path

import torch
import torchaudio
from huggingface_hub import hf_hub_download

MODEL_REPO = "sarulab-speech/sidon-v0.1"
MODEL_REVISION = "b3b02d8bbd55fdbc410e6e46e76ef95ace4fbf52"
MODEL_SR = 16_000        # Sidon's input rate
OUTPUT_SR = 48_000       # Sidon's output rate
TAIL_PAD = 24_000        # 1.5 s of silence appended at 16 kHz
EDGE_PAD = 160           # padding on both sides of each chunk
DECODER_TRIM = 960       # output samples dropped from each decoded chunk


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


def save_audio(path: Path, audio: torch.Tensor):
    """Write mono 48 kHz 16-bit wav."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(OUTPUT_SR),
           "-ac", "1", "-i", "-", "-c:a", "pcm_s16le", "-f", "wav", str(path)]
    try:
        subprocess.run(cmd, input=audio.clamp(-1, 1).numpy().tobytes(),
                       check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        sys.exit(f"ffmpeg failed:\n{e.stderr.decode(errors='ignore')}")


def load_models(device: str):
    models = []
    for part in ("feature_extractor", "decoder"):
        path = hf_hub_download(MODEL_REPO, f"{part}_{device}.pt",
                               revision=MODEL_REVISION)
        models.append(torch.jit.load(path, map_location=device).to(device).eval())
    return models


def features(chunk: torch.Tensor) -> torch.Tensor:
    """80-bin filterbank, normalised per bin, frames stacked in pairs."""
    feat = torchaudio.compliance.kaldi.fbank(
        chunk.unsqueeze(0), sample_frequency=MODEL_SR, num_mel_bins=80,
        frame_length=25, frame_shift=10, dither=0.0,
        preemphasis_coefficient=0.97, remove_dc_offset=True,
        window_type="povey", use_energy=False,
        energy_floor=1.192092955078125e-07)
    feat = (feat - feat.mean(0, keepdim=True)) / torch.sqrt(feat.var(0, keepdim=True) + 1e-5)
    if feat.shape[0] % 2:
        feat = torch.nn.functional.pad(feat, (0, 0, 0, 1))
    return feat.reshape(1, -1, 160)


def split_chunks(wav: torch.Tensor, size: int):
    """Split into chunks, folding a very short last piece into the one before."""
    chunks = list(wav.split(size))
    if len(chunks) > 1 and chunks[-1].numel() < MODEL_SR:
        last = chunks.pop()
        chunks[-1] = torch.cat([chunks[-1], last])
    return chunks


def restore(models, audio: torch.Tensor, sr: int, device: str, chunk_s: float):
    """Restore mono audio. `audio` must already be peak-normalised."""
    feature_extractor, decoder = models
    target = int(OUTPUT_SR / sr * audio.numel())

    wav = torchaudio.functional.highpass_biquad(audio.view(1, -1), sr, 50)
    wav = torchaudio.functional.resample(wav, sr, MODEL_SR)
    wav = torch.nn.functional.pad(wav, (0, TAIL_PAD)).view(-1)

    chunks = split_chunks(wav, int(chunk_s * MODEL_SR))
    out, cache = [], None
    with torch.inference_mode():
        for i, chunk in enumerate(chunks, 1):
            print(f"  chunk {i}/{len(chunks)}")
            feat = features(torch.nn.functional.pad(chunk, (EDGE_PAD, EDGE_PAD)))
            hidden = feature_extractor(feat.to(device))["last_hidden_state"]
            # The previous chunk's last frame gives the decoder some context.
            if cache is not None:
                hidden = torch.cat([cache, hidden], dim=1)
            res = decoder(hidden.transpose(1, 2)).reshape(-1)[:-DECODER_TRIM]
            out.append(res.float().cpu())
            cache = hidden[:, -1:]

    return torch.cat(out)[:target]


def main():
    parser = argparse.ArgumentParser(description="Sidon speech restoration")
    parser.add_argument("input", help="input audio file")
    parser.add_argument("-o", "--output", help="output wav file")
    parser.add_argument("--mix", type=float, default=1.0,
                        help="0.0-1.0, amount of restored audio (default 1.0)")
    parser.add_argument("--cpu", action="store_true",
                        help="run on CPU only (ignore the GPU)")
    parser.add_argument("--chunk", type=float, default=20.0,
                        help="chunk length in seconds (default 20). Lower it if you run out of GPU memory")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"File not found: {src}")
    if not 0.0 <= args.mix <= 1.0:
        sys.exit("--mix must be between 0.0 and 1.0")
    if args.chunk < 1.0:
        sys.exit("--chunk must be at least 1 second")

    out = Path(args.output) if args.output else src.with_name(src.stem + "_clean.wav")
    if out.resolve() == src.resolve():
        sys.exit("Output would overwrite the input")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    print("Loading audio...")
    audio, sr = load_audio(src)
    peak = audio.abs().max()
    if peak > 0:
        audio = 0.9 * (audio / peak)

    print(f"Loading model ({device})...")
    models = load_models(device)

    print("Restoring...")
    restored = restore(models, audio, sr, device, args.chunk)

    if args.mix < 1.0:
        dry = torchaudio.functional.resample(audio, sr, OUTPUT_SR)
        n = min(dry.numel(), restored.numel())
        restored = args.mix * restored[:n] + (1.0 - args.mix) * dry[:n]

    save_audio(out, restored)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
