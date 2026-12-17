# 抗删样音频水印的复现与改进

本项目是「语音识别与合成」课程作业，复现 Yang 等人的论文 *An adaptive and large payload audio watermarking against jittering attacks*（*Computers and Electrical Engineering*, 124, 110321, 2025）。项目将水印逐位嵌入音频，模拟随机删样，再比较原文复现和改进方案的水印恢复效果。[论文出版页](https://doi.org/10.1016/j.compeleceng.2025.110321)

## 仓库结构

GitHub 仓库按以下目录组织严格复现代码、改进代码和输入音频。

```text
仓库根目录/
├── README.md
├── 严格复现版/
│   ├── reproduce.py
│   └── run_table2.py
├── 改进版/
│   ├── 改进复现.py
│   └── 画图.py
└── 输入WAV/
    ├── Electronic.wav
    ├── Folk.wav
    ├── Funk.wav
    ├── Jazz.wav
    ├── Pop.wav
    └── Rock.wav
```

| 文件 | 用途 |
|---|---|
| `reproduce.py` | 提供 Logistic 水印生成、Shamir 编解码、Haar–SVD 嵌入、随机删样和提取函数。直接执行可运行合成音频示例。 |
| `run_table2.py` | 调用基础实现，对六首音乐各直接嵌入 2560 位，复现表 2 中的无攻击与三档删样实验。 |
| `改进复现.py` | 运行改进方案和分帧消融，同时支持尺度误差、SNR、嵌入强度、容量和 Shamir 对照实验。 |
| `画图.py` | 读取改进实验生成的 CSV，绘制分帧、尺度误差、SNR、嵌入强度及容量分析图。 |

## 环境与运行

实验使用 Python 3.12 和 CPU。下载或克隆仓库后，在仓库根目录打开终端并安装依赖。后续命令使用同一个 Python。

```powershell
python -m pip install numpy scipy pandas matplotlib "soundfile>=0.13,<1" imageio-ffmpeg
```

### 准备本地运行目录

原脚本会从 `复现资料/` 和 `六类音乐复现/输入WAV/` 查找依赖。仓库使用上面的展示目录，可以在 PowerShell 中执行以下命令，生成符合脚本路径要求的本地运行副本。后续命令都在进入的 `.运行副本` 目录中执行。

```powershell
$runDir = ".运行副本"
New-Item -ItemType Directory -Force -Path "$runDir/复现资料", "$runDir/改进复现", "$runDir/六类音乐复现/输入WAV" | Out-Null
Copy-Item -LiteralPath "严格复现版/reproduce.py", "严格复现版/run_table2.py" -Destination "$runDir/复现资料"
Copy-Item -LiteralPath "改进版/改进复现.py", "改进版/画图.py" -Destination "$runDir/改进复现"
Copy-Item -Path "输入WAV/*.wav" -Destination "$runDir/六类音乐复现/输入WAV"
Set-Location -LiteralPath $runDir
```

### 1. 运行基础示例和六曲目复现

```powershell
python "复现资料/reproduce.py" --out "运行结果/合成示例"
python "复现资料/run_table2.py" --out "运行结果/表2"
```

第一条命令用合成音频演示 Shamir 流程。2560 位水印编码后，仅把其中一份 856 位的份额写入音频，再将提取的份额与另外两份辅助数据合并恢复。第二条命令直接写入 2560 位，每帧携带 1 位，20 秒音频的载荷为 128 bit/s。表 2 脚本对每首曲目运行 1 次无攻击测试，三档删样各重复 10 次，最终写出 6 份含水印 WAV 和 186 条 `metrics.csv` 记录。

### 2. 运行改进实验并绘图

```powershell
python "改进复现/改进复现.py" --mode all --out "改进复现"
python "改进复现/画图.py"
```

`画图.py` 从自身所在目录读取 CSV，因此上面的 `--out` 指向 `改进复现/`。请先完成全部实验，再执行画图。只想先跑改进方案的主实验时，可使用 `--mode main`。全套运行会生成下列数据，其中五份分析 CSV 用于绘图。

| 输出 | 内容 |
|---|---|
| `main_results.csv` | 六曲目的无攻击、删样及其他音频处理结果 |
| `framing_ablation.csv` | 比较音频尾部处理和提取端分帧方式 |
| `scale_error.csv` | 分帧尺度估计偏差对 BER 的影响 |
| `snr_diagnosis.csv` | 不同 SNR 计算口径的对照 |
| `alpha_sweep.csv` | 嵌入强度参数对 BER 和 SNR 的影响 |
| `capacity_sweep.csv` | 不同载荷下的 BER 和 SNR |
| `shamir_results.csv` | Shamir 份额嵌入及原始水印恢复结果 |

## 方法与改进

基础方法对每一帧的前后半段分别做 Haar 小波变换，取低频近似系数的奇异值来比较两半强度。按目标比特调整两半强度比，然后将修改后的系数变换回音频。提取时重新切帧并比较前后半帧，前半强度大于等于后半时判为 1，否则判为 0。

随机删样缩短了音频。严格复现按接收长度计算一个对齐到 4 的倍数的固定帧长，再从头重复切分。实际帧间距可能带小数，每帧的取整差会沿着音频累积，造成提取位置与嵌入位置错开。以每 1000 点删 1 点为例，嵌入帧长为 344 点，删样后的平均间距约为 343.656 点，接收端仍按 344 点切帧。

改进方案在发送端裁掉未嵌入水印的尾部样本，在接收端保留非整数的平均帧长，单独对各半帧边界取整，减少随帧序号累积的偏移。代码也处理了两半均为零的静音帧。

## 六曲目删样结果

BER 是提取序列中错误比特所占的比例。下表为课程实验记录，三档删样分别取六首曲目各 10 次的平均值。两个版本均直接嵌入 2560 位水印，并使用相同的曲目与删样间隔。

| 测试条件 | 严格复现 BER | 改进版 BER |
|---|---:|---:|
| 无攻击 | 0.0000% | 0.0000% |
| 每 1000 点删 1 点 | 45.7031% | 0.0117% |
| 每 100 点删 1 点 | 47.8685% | 0.0052% |
| 每 10 点删 1 点 | 50.8750% | 0.0104% |

无攻击条件下，两种方案均逐位恢复了六首曲目的水印。改进后，三档删样的误码率都降到约 0.01% 的量级。严格复现的实测嵌入 SNR 约为 12.19–14.06 dB，分帧改进主要改善的是删样后的水印恢复。实验采用替代曲目，结果对应本项目的音频和实验设置。

## 实验音频与许可

仓库内的 WAV 由 Kevin MacLeod 的器乐曲截取 00:10 至 00:30，并转换为 44.1 kHz、16 位、单声道 PCM WAV。原曲使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。

| 输入 | 原曲 |
|---|---|
| Electronic.wav | [Brain Dance](https://incompetech.com/music/royalty-free/index.html?isrc=USUAN2300006) |
| Folk.wav | [Folk Round](https://incompetech.com/music/royalty-free/index.html?isrc=USUAN1100357) |
| Funk.wav | [Funky Boxstep](https://incompetech.com/music/royalty-free/index.html?isrc=USUAN2100011) |
| Jazz.wav | [Vibing Over Venus](https://incompetech.com/music/royalty-free/index.html?isrc=USUAN2300005) |
| Pop.wav | [Life of Riley](https://incompetech.com/music/royalty-free/index.html?isrc=USUAN1400054) |
| Rock.wav | [Boogie Party](https://incompetech.com/music/royalty-free/index.html?isrc=USUAN2200002) |
