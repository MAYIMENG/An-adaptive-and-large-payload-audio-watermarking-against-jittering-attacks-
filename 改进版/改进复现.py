"""改进复现：Yang et al. (2025) 音频水印的删样实验.

与原实现「复现资料/reproduce.py」相比，本脚本改动了三处：

1. 嵌入端把宿主裁剪到 L*M 个样本（L 为 4 的倍数，M 为水印位数），
   使整段接收信号都落在水印帧网格内，不再遗留未嵌入的尾部样本。
2. 提取端不再把帧长向下取整到 4 的倍数，而是用 N_recv/M 的非整数帧长
   逐边界取整（fractional 网格）。这样删样造成的均匀时间压缩可以被
   N_recv 直接补偿，接收端不需要知道删点位置。
3. 两半全零的帧注入约 -60 dB 的常系数（原实现不改动这类帧，全零段的
   bit=0 会固定恢复成 1）；只有一半为零的帧沿用原实现的处理。

此外对论文表 2 的其余攻击（裁剪、幅度、重量化、噪声、回声、MP3）
做同口径补测，并给出 SNR 口径诊断、alpha 与容量扫描。

用法示例：
    python 改进复现.py --mode all
"""
from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

RATE = 44100
SAMPLES = 20 * RATE
BITS = 2560
ALPHA = 4.0
SNR_PARAM = 20.0
GENRES = ("Electronic", "Folk", "Funk", "Jazz", "Pop", "Rock")


# ---------------------------------------------------------------- 水印与帧网格
def chaotic_bits(count: int = BITS) -> np.ndarray:
    """论文式 (10)(11)：d1=0.83，delta=3.5793656，阈值 0.65。"""
    out = np.empty(count, dtype=np.uint8)
    value = 0.83
    for i in range(count):
        out[i] = value >= 0.65
        value = 3.5793656 * value * (1.0 - value)
    return out


def frame_length(n: int, count: int) -> int:
    """论文 §2.2 第 3 步：floor(N/M) 向下对齐到 4 的倍数。"""
    return n // (4 * count) * 4


# ---------------------------------------------------------------- 嵌入
def embed(x: np.ndarray, bits: np.ndarray, alpha: float = ALPHA,
          snr_db: float = SNR_PARAM, crop: bool = True):
    """把人造水印逐位嵌入帧的 DWT 近似系数奇异值比值。

    返回 (含水印信号, 诊断信息)。crop=True 时输出长度恰为 L*M。
    """
    count = len(bits)
    length = frame_length(len(x), count)
    used = length * count
    y = x[:used].copy() if crop else x.copy()
    halves = y[:used].reshape(count, 2, length // 2)
    approximation = (halves[:, :, ::2] + halves[:, :, 1::2]) / np.sqrt(2.0)
    lam = np.linalg.norm(approximation, axis=-1)
    front, back = lam[:, 0], lam[:, 1]

    ratio = 1.0 + (2.0 * bits.astype(float) - 1.0) / alpha          # 式 (13)
    factor = 1.0 - 10.0 ** (-snr_db / 20.0)                          # 1-10^(-SNR/20)
    need = np.where(bits == 1, front < ratio * back, front > ratio * back)
    new_back = (back + factor * front) / (1.0 + ratio)               # 式 (14)(15)
    target = np.column_stack((ratio * new_back, new_back))

    amended = approximation.copy()
    live = need[:, None] & (lam > 0)
    scale = np.divide(target, lam, out=np.ones_like(target), where=live)
    amended *= scale[:, :, None]

    # 只有一半为零的帧无法靠缩放另一半完成比值搬移，直接把目标幅度写进零半的
    # 第一个近似系数（其余系数本来就是 0）。原实现用 amended[:, :, 0][empty]
    # 做同样的事，这里写成显式索引，行为一致。
    zero_half = need[:, None] & (lam == 0)
    if np.any(zero_half):
        rows, cols = np.nonzero(zero_half)
        amended[rows, cols, 0] = target[rows, cols]

    # 两半全零的帧没有可判决的比值（0>=0 会被判成 1）。原实现不改动这类帧，
    # 于是全零段里的 bit=0 全部恢复成 1；这里注入约 -60 dB 的常系数。
    both_zero = np.all(lam == 0, axis=1)
    if np.any(both_zero):
        eps = 1e-3
        amended[both_zero, 0, 0] = ratio[both_zero] * eps
        amended[both_zero, 1, 0] = eps

    delta = (amended - approximation) / np.sqrt(2.0)
    halves[:, :, ::2] += delta
    halves[:, :, 1::2] += delta

    info = dict(frame_length=length, used_samples=used, lam=lam,
                lam_new=np.linalg.norm(amended, axis=-1),
                modified=need, empty=both_zero)
    return y, info


# ---------------------------------------------------------------- 提取
def _half_norms(y: np.ndarray, edges: np.ndarray, count: int) -> np.ndarray:
    norms = np.empty((count, 2))
    for i in range(count):
        for h in range(2):
            seg = y[edges[2 * i + h]:edges[2 * i + h + 1]]
            if seg.size < 2:
                norms[i, h] = 0.0
                continue
            if seg.size % 2:
                seg = np.pad(seg, (0, 1), mode="edge")
            norms[i, h] = np.linalg.norm(seg[::2] + seg[1::2])
    return norms


def extract_frac(y: np.ndarray, count: int, scale: float = 1.0):
    """按接收长度均分帧，边界取整，不强求帧长为 4 的倍数（改进版）。"""
    n = len(y)
    edges = np.rint(np.arange(2 * count + 1, dtype=np.float64)
                    * n / (2 * count) * scale).astype(np.int64)
    edges = np.clip(edges, 0, n)
    norms = _half_norms(y, edges, count)
    return (norms[:, 0] >= norms[:, 1]).astype(np.uint8), norms


def extract_paper(y: np.ndarray, count: int):
    """论文 §2.4 的字面实现：帧长 = floor(N_recv/(4M))*4，从头切分。"""
    length = frame_length(len(y), count)
    halves = y[:length * count].reshape(count, 2, length // 2)
    norms = np.linalg.norm((halves[:, :, ::2] + halves[:, :, 1::2]) / np.sqrt(2.0), axis=-1)
    return (norms[:, 0] >= norms[:, 1]).astype(np.uint8), norms


def extract_fixed(y: np.ndarray, count: int, length: int):
    """帧长固定为嵌入端的 L（忽略删样导致的整体缩短）。"""
    need = length * count
    if len(y) < need:
        y = np.pad(y, (0, need - len(y)), mode="edge")
    halves = y[:need].reshape(count, 2, length // 2)
    norms = np.linalg.norm((halves[:, :, ::2] + halves[:, :, 1::2]) / np.sqrt(2.0), axis=-1)
    return (norms[:, 0] >= norms[:, 1]).astype(np.uint8), norms


def extract_scaled(y: np.ndarray, count: int, length: int, original: int):
    """按已知原始长度把帧边界整体缩放（历史对照，需要 N_orig 先验）。"""
    edges = np.rint(np.arange(2 * count + 1, dtype=np.float64) * (length / 2.0)
                    * len(y) / original).astype(np.int64)
    edges = np.clip(edges, 0, len(y))
    norms = _half_norms(y, edges, count)
    return (norms[:, 0] >= norms[:, 1]).astype(np.uint8), norms


# ---------------------------------------------------------------- 攻击
def jitter(y: np.ndarray, interval: int, rng: np.random.Generator) -> np.ndarray:
    """每 interval 个样本随机删 1 个（论文的 X jittering）。"""
    if not interval:
        return y
    starts = np.arange(len(y) // interval) * interval
    removed = starts + rng.integers(interval, size=len(starts))
    keep = np.ones(len(y), dtype=bool)
    keep[removed] = False
    return y[keep]


def cropping(y: np.ndarray, interval: int, rng: np.random.Generator) -> np.ndarray:
    """每 interval 个样本随机把 1 个采样点置零（论文的 X cropping）。"""
    if not interval:
        return y
    out = y.copy()
    starts = np.arange(len(y) // interval) * interval
    out[starts + rng.integers(interval, size=len(starts))] = 0.0
    return out


def amplitude(y: np.ndarray, percent: float) -> np.ndarray:
    return np.clip(y * percent / 100.0, -1.0, 1.0)


def requantize(y: np.ndarray, bits: int = 8) -> np.ndarray:
    levels = 2 ** (bits - 1)
    return np.clip(np.rint(y * levels) / levels, -1.0, 1.0)


def awgn(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = np.mean(y ** 2)
    sigma = np.sqrt(power / 10 ** (snr_db / 10.0))
    return np.clip(y + sigma * rng.standard_normal(len(y)), -1.0, 1.0)


def echo(y: np.ndarray, delay: float = 0.1, feedback: float = 0.16,
         level: float = 0.17) -> np.ndarray:
    """0.1 s 延迟、16% 反馈、17% 回声电平的简化实现（原表用 Audition）。"""
    shift = int(round(delay * RATE))
    out = y.copy()
    tap = y.copy()
    gain = level
    for _ in range(4):
        tap = np.concatenate((np.zeros(shift), tap[:-shift]))
        out += gain * tap
        gain *= feedback
    return np.clip(out, -1.0, 1.0)


def mp3(y: np.ndarray, level: float = 0.5):
    """用 libsndfile 的 MP3 编码器模拟 64k MP3 压缩（level=0.5 约 62 kbps）。"""
    import soundfile as sf
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "x.mp3"
        sf.write(path, y.astype(np.float32), RATE, format="MP3", compression_level=level)
        data, rate = sf.read(path, dtype="float64")
    if rate != RATE:
        raise RuntimeError("unexpected MP3 sample rate")
    return np.clip(data, -1.0, 1.0)


# ---------------------------------------------------------------- 工具
def aac(y: np.ndarray, bitrate: str = "96k") -> np.ndarray:
    """用 ffmpeg 的 AAC 编码器模拟 96k AAC 压缩。"""
    import subprocess

    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "in.wav"
        wavfile.write(source, RATE, pcm16(y))
        target = Path(folder) / "c.m4a"
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(source),
                        "-c:a", "aac", "-b:a", bitrate, str(target)], check=True)
        decoded = Path(folder) / "d.wav"
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(target),
                        "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(decoded)],
                       check=True)
        _, pcm = wavfile.read(decoded)
    return np.clip(pcm.astype(float) / 32768, -1.0, 1.0)


def pcm16(signal: np.ndarray) -> np.ndarray:
    return np.rint(signal * 32768).clip(-32768, 32767).astype(np.int16)


def signal_snr(x: np.ndarray, y: np.ndarray) -> float:
    noise = np.sum((x - y) ** 2)
    return float(10 * np.log10(np.sum(x ** 2) / noise)) if noise > 0 else float("inf")


def ber(bits: np.ndarray, others: np.ndarray) -> float:
    return float(100 * np.mean(bits != others))


def load(path: Path):
    rate, pcm = wavfile.read(path)
    if rate != RATE:
        raise RuntimeError(f"{path}: expected 44.1 kHz")
    return pcm.astype(float) / 32768


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(root: Path, genre: str, crop: bool = True):
    """读入一首曲目并按 L*M 裁剪（可选），返回 (原信号, 水印, 帧长, 诊断)。"""
    x = load(root / "六类音乐复现" / "输入WAV" / f"{genre}.wav")
    bits = chaotic_bits()
    length = frame_length(len(x), len(bits))
    x = x[:length * len(bits)] if crop else x
    marked, info = embed(x, bits, ALPHA, SNR_PARAM, crop=crop)
    return x, bits, length, marked, info


def embed_and_roundtrip(root: Path, genre: str, bits: np.ndarray, alpha: float,
                        snr_db: float, out: Path):
    """嵌入 → 写 16 bit WAV → 读回，返回 (读取后的信号, 原信号, 帧长, info, 实测 SNR)。"""
    x = load(root / "六类音乐复现" / "输入WAV" / f"{genre}.wav")
    length = frame_length(len(x), len(bits))
    x = x[:length * len(bits)]
    marked, info = embed(x, bits, alpha, snr_db, crop=True)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / f"{genre}_watermarked.wav"
    wavfile.write(destination, RATE, pcm16(marked))
    _, pcm = wavfile.read(destination)
    y = pcm.astype(float) / 32768
    return y, x, length, info, signal_snr(x, y)


# ---------------------------------------------------------------- 主实验
def run_main(root: Path, out: Path, trials: int = 10):
    rows = []
    for genre in GENRES:
        y, x, length, info, measured = embed_and_roundtrip(
            root, genre, chaotic_bits(), ALPHA, SNR_PARAM, out / "wav")
        bits = chaotic_bits()

        def record(attack, param, trial, signal):
            got, _ = extract_frac(signal, len(bits))
            rows.append(dict(genre=genre, attack=attack, param=param, trial=trial,
                             ber_percent=ber(bits, got), snr_db=round(measured, 4),
                             received_samples=len(signal), frame_length=length,
                             modified_frames=int(info["modified"].sum())))

        record("none", 0, 1, y)
        for interval in (1000, 100, 10):
            for trial in range(1, trials + 1):
                rng = np.random.default_rng(2025 + trial)
                record("jitter", interval, trial, jitter(y, interval, rng))
        for interval in (1000, 100, 10):
            for trial in range(1, trials + 1):
                rng = np.random.default_rng(1000 + trial)
                record("crop", interval, trial, cropping(y, interval, rng))
        for percent in (80, 120, 300):
            record("amplitude", percent, 1, amplitude(y, percent))
        record("requantize", 8, 1, requantize(y, 8))
        for snr in (30, 20):
            for trial in range(1, trials + 1):
                rng = np.random.default_rng(3000 + trial)
                record("awgn", snr, trial, awgn(y, snr, rng))
        record("echo", "0.1s/16%/17%", 1, echo(y))
        record("mp3", "64k", 1, mp3(y, 0.5))
        record("aac", "96k", 1, aac(y))
        print(f"{genre}: SNR={measured:.2f} dB, 帧长={length}, 修改帧={int(info['modified'].sum())}")
    write_csv(out / "main_results.csv", rows)
    return rows


def run_framing(root: Path, out: Path, trials: int = 5):
    """消融：嵌入是否整段覆盖 × 四种提取网格。"""
    rows = []
    for genre in GENRES:
        bits = chaotic_bits()
        for crop in (True, False):
            x = load(root / "六类音乐复现" / "输入WAV" / f"{genre}.wav")
            length = frame_length(len(x), len(bits))
            x = x[:length * len(bits)] if crop else x
            marked, _ = embed(x, bits, ALPHA, SNR_PARAM, crop=crop)
            y = pcm16(marked).astype(float) / 32768
            original = len(x)
            extractors = {
                "paper": lambda z: extract_paper(z, len(bits))[0],
                "fixed": lambda z: extract_fixed(z, len(bits), length)[0],
                "frac": lambda z: extract_frac(z, len(bits))[0],
                "scaled": lambda z: extract_scaled(z, len(bits), length, original)[0],
            }
            for interval in (0, 1000, 100, 10):
                for trial in range(1, (trials if interval else 1) + 1):
                    rng = np.random.default_rng(2025 + trial)
                    z = jitter(y, interval, rng) if interval else y
                    for name, func in extractors.items():
                        rows.append(dict(genre=genre, cover="crop" if crop else "tail",
                                         extractor=name, interval=interval, trial=trial,
                                         ber_percent=ber(bits, func(z)),
                                         received_samples=len(z)))
        print(f"{genre}: 分帧消融完成")
    write_csv(out / "framing_ablation.csv", rows)
    return rows


def run_scale_error(root: Path, out: Path, trials: int = 5):
    """残余时间尺度误差 delta 对 BER 的影响（解释原文中间量级的 BER）。"""
    deltas = (0.0, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3)
    rows = []
    for genre in GENRES:
        bits = chaotic_bits()
        y, _, length, _, _ = embed_and_roundtrip(root, genre, bits, ALPHA, SNR_PARAM,
                                                 out / "wav_scale")
        for interval in (1000, 100, 10):
            for delta in deltas:
                for trial in range(1, trials + 1):
                    rng = np.random.default_rng(2025 + trial)
                    z = jitter(y, interval, rng)
                    got, _ = extract_frac(z, len(bits), scale=1.0 + delta)
                    rows.append(dict(genre=genre, interval=interval, delta=delta,
                                     trial=trial, ber_percent=ber(bits, got)))
        print(f"{genre}: 尺度误差扫描完成")
    write_csv(out / "scale_error.csv", rows)
    return rows


def run_snr(root: Path, out: Path):
    """SNR 诊断：实测波形 SNR、论文式 (22) 估计、理论最优（无判决余量）上限。"""
    rows = []
    for genre in GENRES:
        bits = chaotic_bits()
        y, x, length, info, measured = embed_and_roundtrip(root, genre, bits, ALPHA,
                                                           SNR_PARAM, out / "wav_snr")
        lam, lam_new = info["lam"], info["lam_new"]
        eq22 = 10 * np.log10(np.sum((lam[:, 0] + lam[:, 1]) ** 2)
                             / np.sum((lam_new[:, 0] + lam_new[:, 1]
                                       - lam[:, 0] - lam[:, 1]) ** 2))
        # 维持 1 bit/帧时，把比值改到正确一侧所需的最小误差能量
        wrong = np.where(bits == 1, lam[:, 0] < lam[:, 1], lam[:, 0] > lam[:, 1])
        gap = np.abs(lam[:, 0] - lam[:, 1])
        ideal_cost = np.where(wrong, gap ** 2 / 2.0, 0.0)
        ideal = 10 * np.log10(np.sum(lam ** 2) / np.sum(ideal_cost))
        rows.append(dict(genre=genre, frame_length=length,
                         measured_snr_db=round(measured, 4),
                         eq22_snr_db=round(float(eq22), 4),
                         ideal_snr_db=round(float(ideal), 4),
                         modified_frames=int(info["modified"].sum()),
                         wrong_side_frames=int(wrong.sum())))
        print(f"{genre}: 实测 {measured:.2f} dB, 式(22) {eq22:.2f} dB, 理论上限 {ideal:.2f} dB")
    write_csv(out / "snr_diagnosis.csv", rows)
    return rows


def run_alpha(root: Path, out: Path, trials: int = 5):
    """alpha 扫描：SNR 与删样 BER 的折中（论文 Fig. 6 的同口径重做）。"""
    alphas = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0)
    rows = []
    bits = chaotic_bits()
    for genre in GENRES:
        x = load(root / "六类音乐复现" / "输入WAV" / f"{genre}.wav")
        length = frame_length(len(x), len(bits))
        x = x[:length * len(bits)]
        for alpha in alphas:
            marked, info = embed(x, bits, alpha, SNR_PARAM, crop=True)
            y = pcm16(marked).astype(float) / 32768
            measured = signal_snr(x, y)
            levels = [0] + [interval for interval in (1000, 100, 10)]
            for interval in levels:
                scores = []
                for trial in range(1, (trials if interval else 1) + 1):
                    rng = np.random.default_rng(2025 + trial)
                    z = jitter(y, interval, rng) if interval else y
                    got, _ = extract_frac(z, len(bits))
                    scores.append(ber(bits, got))
                rows.append(dict(genre=genre, alpha=alpha, interval=interval,
                                 snr_db=round(measured, 4), ber_percent=float(np.mean(scores))))
        print(f"{genre}: alpha 扫描完成")
    write_csv(out / "alpha_sweep.csv", rows)
    return rows


def run_capacity(root: Path, out: Path, trials: int = 5):
    """容量扫描：不同嵌入位数下的实测 SNR 与 1000/100/10 删样 BER。"""
    counts = (2560, 1280, 640, 320, 160)
    rows = []
    for count in counts:
        bits = chaotic_bits(count)
        for genre in GENRES:
            x = load(root / "六类音乐复现" / "输入WAV" / f"{genre}.wav")
            length = frame_length(len(x), count)
            x = x[:length * count]
            marked, _ = embed(x, bits, ALPHA, SNR_PARAM, crop=True)
            y = pcm16(marked).astype(float) / 32768
            measured = signal_snr(x, y)
            for interval in (0, 1000, 100, 10):
                scores = []
                for trial in range(1, (trials if interval else 1) + 1):
                    rng = np.random.default_rng(2025 + trial)
                    z = jitter(y, interval, rng) if interval else y
                    got, _ = extract_frac(z, len(bits))
                    scores.append(ber(bits, got))
                rows.append(dict(genre=genre, bits=count, bps=count / 20.0,
                                 frame_length=length, interval=interval,
                                 snr_db=round(measured, 4), ber_percent=float(np.mean(scores))))
        print(f"M={count}: 容量扫描完成")
    write_csv(out / "capacity_sweep.csv", rows)
    return rows


def _shamir_core():
    """复用「复现资料/reproduce.py」里的 Shamir 编码/解码实现。"""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "复现资料" / "reproduce.py"
    spec = importlib.util.spec_from_file_location("reproduce_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_shamir(root: Path, out: Path, trials: int = 5):
    """完整 Shamir 流程：嵌入 1 份份额（856 bit），恢复 2560 bit 原文。"""
    core = _shamir_core()
    source = chaotic_bits()
    coded, auxiliary = core.encode(source)
    rows = []
    for genre in GENRES:
        y, x, length, info, measured = embed_and_roundtrip(
            root, genre, coded, ALPHA, SNR_PARAM, out / "wav_shamir")
        for interval in (0, 1000, 100, 10):
            for trial in range(1, (trials if interval else 1) + 1):
                rng = np.random.default_rng(2025 + trial)
                z = jitter(y, interval, rng) if interval else y
                got, _ = extract_frac(z, len(coded))
                recovered, invalid = core.decode(got, auxiliary)
                rows.append(dict(genre=genre, interval=interval, trial=trial,
                                 coded_bits=len(coded), coded_ber_percent=ber(coded, got),
                                 payload_ber_percent=ber(source, recovered),
                                 invalid_share_bytes=invalid,
                                 snr_db=round(measured, 4),
                                 embedded_bps=len(coded) / 20.0,
                                 payload_bps=len(source) / 20.0))
        print(f"{genre}: Shamir 流程完成（嵌入 {len(coded)} bit）")
    write_csv(out / "shamir_results.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="all",
                        choices=("all", "main", "framing", "scale", "snr", "alpha",
                                "capacity", "shamir"))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.out
    if args.mode in ("all", "main"):
        run_main(root, out, args.trials)
    if args.mode in ("all", "framing"):
        run_framing(root, out)
    if args.mode in ("all", "scale"):
        run_scale_error(root, out)
    if args.mode in ("all", "snr"):
        run_snr(root, out)
    if args.mode in ("all", "alpha"):
        run_alpha(root, out)
    if args.mode in ("all", "capacity"):
        run_capacity(root, out)
    if args.mode in ("all", "shamir"):
        run_shamir(root, out)


if __name__ == "__main__":
    main()



