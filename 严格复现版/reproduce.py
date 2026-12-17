"""Reproduce the core audio-only experiment in Yang et al. (2025)."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile

RATE = 44100
SAMPLES = 20 * RATE
BITS = 2560
Q = 251
X = np.array([1, 5, 9])
TABLE5 = {1000: 0.01, 100: 2.34, 10: 5.37}


def watermark():
    value = 0.83
    bits = []
    for _ in range(BITS):
        bits.append(value >= 0.65)
        value = 3.5793656 * value * (1 - value)
    return np.array(bits, dtype=np.uint8)


def encode(bits):
    padded = np.pad(bits, (0, -len(bits) % 24))
    coefficients = np.packbits(padded).reshape(3, -1).T.astype(int)
    if np.any(coefficients >= Q):
        raise ValueError("q=251 cannot represent watermark bytes 251 through 255")
    shares = coefficients @ np.array([X**2, X, np.ones(3, dtype=int)]) % Q
    return np.unpackbits(shares[:, 0].astype(np.uint8)), shares[:, 1:]


def decode(bits, auxiliary):
    first_share = np.packbits(bits).astype(int)
    shares = np.column_stack((first_share, auxiliary))
    coefficients = np.zeros(shares.shape, dtype=int)
    for i, x in enumerate(X):
        y, z = X[np.arange(3) != i]
        inverse = pow(int((x - y) * (x - z)), -1, Q)
        basis = np.array([1, -(y + z), y * z]) * inverse
        coefficients += shares[:, i, None] * basis
    recovered = np.unpackbits((coefficients % Q).T.astype(np.uint8).ravel())
    return recovered[:BITS], int(np.count_nonzero(first_share >= Q))


def embed(audio, bits, alpha, snr_parameter):
    frame_length = len(audio) // (4 * len(bits)) * 4
    if frame_length < 4:
        raise ValueError("Audio is too short for the encoded watermark")
    output = audio.copy()
    halves = output[:frame_length * len(bits)].reshape(len(bits), 2, -1)
    approximation = (halves[:, :, ::2] + halves[:, :, 1::2]) / np.sqrt(2)
    singular = np.linalg.norm(approximation, axis=-1)
    front, back = singular.T
    ratio = 1 + (2 * bits.astype(float) - 1) / alpha
    modify = np.where(bits == 1, front < ratio * back, front > ratio * back)
    new_back = (back + front * (1 - 10 ** (-snr_parameter / 20))) / (1 + ratio)
    target = np.column_stack((ratio * new_back, new_back))
    amended = approximation.copy()
    active = modify[:, None] & (singular > 0)
    scale = np.divide(target, singular, out=np.ones_like(target), where=active)
    amended *= scale[:, :, None]
    empty = modify[:, None] & (singular == 0)
    amended[:, :, 0][empty] = target[empty]
    delta = (amended - approximation) / np.sqrt(2)
    halves[:, :, ::2] += delta
    halves[:, :, 1::2] += delta
    return output, frame_length


def extract(audio, frame_length, count, original_samples):
    # Scale frame edges by the received duration. No deletion positions are supplied.
    edges = np.rint(np.arange(2 * count + 1) * (frame_length / 2)
                    * len(audio) / original_samples).astype(int)
    norms = np.empty(2 * count)
    for i, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        half = audio[start:end]
        if half.size % 2:
            half = np.pad(half, (0, 1), mode="edge")
        norms[i] = np.linalg.norm(half[::2] + half[1::2])
    return (norms[::2] >= norms[1::2]).astype(np.uint8)


def extract_paper(audio, count):
    # Section 2.4: compute a uniform frame size on the received signal.
    frame_length = len(audio) // (4 * count) * 4
    if frame_length < 4:
        raise ValueError("Received audio is too short for the encoded watermark")
    halves = audio[:frame_length * count].reshape(count, 2, -1)
    norms = np.linalg.norm(halves[:, :, ::2] + halves[:, :, 1::2], axis=-1)
    return (norms[:, 0] >= norms[:, 1]).astype(np.uint8)


def jitter(audio, interval, rng):
    starts = np.arange(len(audio) // interval) * interval
    removed = starts + rng.integers(interval, size=len(starts))
    keep = np.ones(len(audio), dtype=bool)
    keep[removed] = False
    return audio[keep]


def pcm16(signal):
    return np.rint(signal * 32768).clip(-32768, 32767).astype(np.int16)


def demo_audio():
    time = np.arange(SAMPLES) / RATE
    envelope = 0.55 + 0.35 * np.sin(2 * np.pi * 2.1 * time) ** 2
    notes = 220 * np.exp2(np.take([0, 3, 7, 10], (time * 2).astype(int) % 4) / 12)
    phase = 2 * np.pi * np.cumsum(notes) / RATE
    return pcm16(envelope * (0.45 * np.sin(phase) + 0.15 * np.sin(2 * phase)))


def measure(audio, frame_length, source, coded, auxiliary, original_samples, alignment):
    if alignment == "paper":
        extracted = extract_paper(audio, len(coded))
    else:
        extracted = extract(audio, frame_length, len(coded), original_samples)
    restored, invalid = decode(extracted, auxiliary)
    return (100 * np.mean(extracted != coded),
            100 * np.mean(restored != source), invalid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="*", type=Path, help="20 s, mono, PCM16, 44.1 kHz")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--alpha", type=float, default=4)
    parser.add_argument("--snr-parameter", type=float, default=20)
    parser.add_argument("--alignment", choices=("paper", "scaled"), default="paper",
                        help="paper: uniform received-length frames; scaled: legacy comparison")
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    if not np.isfinite(args.alpha) or args.alpha <= 1:
        parser.error("--alpha must be finite and greater than 1")
    if not np.isfinite(args.snr_parameter) or args.snr_parameter < 0:
        parser.error("--snr-parameter must be finite and nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    source = watermark()
    coded, auxiliary = encode(source)
    recovered, invalid = decode(coded, auxiliary)
    if invalid or not np.array_equal(source, recovered):
        raise RuntimeError("Shamir round-trip failed")
    rows = []
    for index, path in enumerate(args.wav or [None], 1):
        name = f"{index:02d}_{path.stem}" if path else "synthetic"
        rate, pcm = wavfile.read(path) if path else (RATE, demo_audio())
        if rate != RATE or pcm.shape != (SAMPLES,) or pcm.dtype != np.int16:
            parser.error(f"{path}: expected 20 s mono PCM16 WAV at 44.1 kHz")
        audio = pcm.astype(float) / 32768
        marked, frame_length = embed(audio, coded, args.alpha, args.snr_parameter)
        destination = args.out / f"{name}_watermarked.wav"
        wavfile.write(destination, RATE, pcm16(marked))
        _, saved = wavfile.read(destination)
        received = saved.astype(float) / 32768
        residual_energy = np.sum((audio - received) ** 2)
        snr = 10 * np.log10(np.sum(audio**2) / residual_energy) if residual_energy else np.inf
        if path is None:
            wavfile.write(args.out / "synthetic_original.wav", RATE, pcm)
        for interval in (0, 1000, 100, 10):
            for trial in range(1, (10 if interval else 1) + 1):
                sample = jitter(received, interval, rng) if interval else received
                coded_ber, payload_ber, invalid_shares = measure(
                    sample, frame_length, source, coded, auxiliary, len(audio), args.alignment)
                rows.append(dict(audio=name, jitter_interval=interval, trial=trial,
                                 alignment=args.alignment, coded_ber_percent=coded_ber, payload_ber_percent=payload_ber,
                                 invalid_share_bytes=invalid_shares, embedding_snr_db=snr,
                                 payload_bps=BITS / 20, embedded_bps=len(coded) / 20,
                                 table5_ber_percent=TABLE5.get(interval, "")))
        print(f"{name}: frame={frame_length}, embedding SNR={snr:.3f} dB")
        for interval in (0, 1000, 100, 10):
            ber = [row["payload_ber_percent"] for row in rows
                   if row["audio"] == name and row["jitter_interval"] == interval]
            print(f"  jitter={interval:4}: mean payload BER={np.mean(ber):.4f}%")
    with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
