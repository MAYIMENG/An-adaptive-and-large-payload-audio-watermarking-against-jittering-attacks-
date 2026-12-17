"""根据改进复现产生的 CSV 画图（图 1-5）。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent


def mean_table(path, keys, value):
    frame = pd.read_csv(path)
    return frame.groupby(keys)[value].mean().reset_index()


def fig_framing():
    frame = mean_table(HERE / "framing_ablation.csv",
                       ["cover", "extractor", "interval"], "ber_percent")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    styles = {"frac": ("o-", "非整数帧长（改进）", 3.0),
              "scaled": ("s--", "已知原始长度缩放", 1.4),
              "fixed": ("^-.", "固定帧长 L", 1.4),
              "paper": ("d:", "论文式 floor(N/4M)", 1.4)}
    for ax, cover, title in zip(axes, ("crop", "tail"),
                                ("整段覆盖（裁剪到 L×M）", "保留尾部（原实现）")):
        part = frame[frame["cover"] == cover]
        for name, (style, label, width) in styles.items():
            if cover == "crop" and name == "scaled":
                continue
            series = part[part["extractor"] == name].sort_values("interval")
            ax.plot(np.arange(len(series)), series["ber_percent"].values,
                    style, label=label, markersize=6, linewidth=width)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(["无攻击", "1/1000", "1/100", "1/10"])
        ax.set_xlabel("删样强度")
        ax.set_ylim(-2, 56)
        ax.grid(alpha=0.3)
        ax.set_title(title)
    axes[0].annotate("BER≈0", xy=(3, 1), xytext=(2.0, 9), fontsize=10,
                     arrowprops=dict(arrowstyle="->", color="tab:blue"), color="tab:blue")
    axes[1].annotate("尾部 1,360 点未嵌入，\nN_recv/M 不再与帧网格成比例", xy=(0, 50),
                     xytext=(0.15, 30), fontsize=9,
                     arrowprops=dict(arrowstyle="->", color="tab:blue"), color="tab:blue")
    axes[0].set_ylabel("BER (%)")
    axes[0].legend(fontsize=8, loc="center left")
    fig.suptitle("图 1  分帧方式对删样 BER 的影响（六首均值）")
    fig.tight_layout()
    fig.savefig(HERE / "图1_分帧消融.png", dpi=150)
    plt.close(fig)


def fig_alpha():
    frame = mean_table(HERE / "alpha_sweep.csv", ["alpha", "interval"], "ber_percent")
    snr = pd.read_csv(HERE / "alpha_sweep.csv").groupby("alpha")["snr_db"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.plot(snr["alpha"], snr["snr_db"], "o-", color="#1f77b4", label="实测波形 SNR")
    ax.axhline(20, color="gray", linestyle="--", linewidth=1, label="论文声称的 20 dB")
    ax.set_xlabel("α（稳健参数，1±1/α 为判决余量）")
    ax.set_ylabel("SNR (dB)")
    ax.set_xscale("log")
    ax.set_xticks([2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_ylim(9, 21)
    ax2 = ax.twinx()
    colors = {1000: "#2ca02c", 100: "#ff7f0e", 10: "#d62728"}
    for interval in (1000, 100, 10):
        part = frame[frame["interval"] == interval].sort_values("alpha")
        ax2.plot(part["alpha"], part["ber_percent"], "s--", color=colors[interval],
                 label=f"删样 1/{interval} 的 BER", markersize=4)
    ax2.set_ylabel("BER (%)")
    ax2.set_ylim(-0.5, 12)
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8, loc="center left")
    ax.set_title("图 2  α 对 SNR 与删样 BER 的影响（六首均值）")
    fig.tight_layout()
    fig.savefig(HERE / "图2_alpha扫描.png", dpi=150)
    plt.close(fig)


def fig_capacity():
    frame = mean_table(HERE / "capacity_sweep.csv",
                       ["bits", "bps", "interval"], "ber_percent")
    snr = pd.read_csv(HERE / "capacity_sweep.csv").groupby(["bits", "bps"])["snr_db"].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ax.plot(snr["bps"], snr["snr_db"], "o-", color="#1f77b4", label="实测波形 SNR")
    ax.axhline(20, color="gray", linestyle="--", linewidth=1, label="20 dB")
    ax.set_xscale("log")
    ax.set_xlabel("容量（bps，20 s 内的水印位数 ÷ 20）")
    ax.set_ylabel("SNR (dB)")
    ax.set_ylim(12.5, 20.5)
    ax.set_xticks(snr["bps"].values)
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_title("容量与 SNR：不随容量改善")
    ax2 = axes[1]
    colors = {1000: "#2ca02c", 100: "#ff7f0e", 10: "#d62728"}
    for interval in (1000, 100, 10):
        part = frame[frame["interval"] == interval].sort_values("bps")
        ax2.plot(part["bps"], part["ber_percent"], "s--", color=colors[interval],
                 label=f"删样 1/{interval}", markersize=4)
    ax2.set_xscale("log")
    ax2.set_xlabel("容量（bps）")
    ax2.set_ylabel("BER (%)")
    ax2.set_ylim(0, 0.05)
    ax2.set_xticks(snr["bps"].values)
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.3)
    ax2.set_title("容量与删样 BER：均 < 0.03%")
    fig.suptitle("图 3  容量扫描（六首均值）")
    fig.tight_layout()
    fig.savefig(HERE / "图3_容量扫描.png", dpi=150)
    plt.close(fig)


def fig_scale():
    frame = pd.read_csv(HERE / "scale_error.csv")
    table = frame.groupby(["interval", "delta"])["ber_percent"].mean().reset_index()
    mean = table.groupby("delta")["ber_percent"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.axhspan(1.61, 12.76, color="#d62728", alpha=0.12,
               label="原文表 2 的 1/100 与 1/10 档区间")
    ax.plot(mean["delta"] * 1e6, mean["ber_percent"], "o-", color="#1f77b4",
            label="三档删样的均值（三条曲线重合）")
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("残余时间尺度误差 δ（ppm，1 ppm = 0.0001%）")
    ax.set_ylabel("BER (%)")
    ax.set_ylim(-2, 60)
    ax.set_xticks([0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("图 4  残余时间尺度误差与 BER（六首均值）")
    fig.tight_layout()
    fig.savefig(HERE / "图4_尺度误差.png", dpi=150)
    plt.close(fig)


def fig_snr():
    frame = pd.read_csv(HERE / "snr_diagnosis.csv")
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    x = np.arange(len(frame))
    width = 0.27
    ax.bar(x - width, frame["measured_snr_db"], width, label="实测波形 SNR", color="#1f77b4")
    ax.bar(x, frame["eq22_snr_db"], width, label="式 (22) 的估计口径", color="#ff7f0e")
    ax.bar(x + width, frame["ideal_snr_db"], width, label="无判决余量时的理论上限", color="#2ca02c")
    ax.axhline(20, color="gray", linestyle="--", linewidth=1, label="论文声称的 20 dB")
    ax.set_xticks(x)
    ax.set_xticklabels(frame["genre"])
    ax.set_ylabel("SNR (dB)")
    ax.set_ylim(0, 30)
    ax.legend(fontsize=8)
    ax.set_title("图 5  三种 SNR 口径的对比（α=4，2560 bit）")
    fig.tight_layout()
    fig.savefig(HERE / "图5_SNR口径.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_framing()
    fig_alpha()
    fig_capacity()
    fig_scale()
    fig_snr()
    print("figures written")
