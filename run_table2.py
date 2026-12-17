import argparse, importlib.util, csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile
parser = argparse.ArgumentParser(description="Rerun the six-track, 2560-bit direct-embedding experiment.")
p = Path(__file__).resolve().parents[1]
root = p / "六类音乐复现"
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
spec=importlib.util.spec_from_file_location("repro",p/"复现资料"/"reproduce.py")
r=importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
bits=r.watermark()
out = args.out
out.mkdir(parents=True, exist_ok=True)
rng=np.random.default_rng(2025)
rows=[]
for genre in ("Electronic","Folk","Funk","Jazz","Pop","Rock"):
    rate, x=wavfile.read(root/"输入WAV"/(genre+".wav"))
    x=x.astype(float)/32768
    marked,frame=r.embed(x,bits,4,20)
    dst=out/(genre+"_watermarked.wav")
    wavfile.write(dst,rate,r.pcm16(marked))
    _, pcm=wavfile.read(dst)
    y=pcm.astype(float)/32768
    snr=10*np.log10(np.sum(x*x)/np.sum((x-y)**2))
    means=[]
    for level in (0,1000,100,10):
        scores=[]
        for trial in range(1,11 if level else 2):
            z=r.jitter(y,level,rng) if level else y
            ber=100*np.mean(r.extract_paper(z,len(bits))!=bits)
            scores.append(ber)
            rows.append((genre,level,trial,len(z)//(4*len(bits))*4,ber,snr))
        means.append(np.mean(scores))
    print(genre,frame,round(snr,2),[round(v,3) for v in means])
assert len(rows)==186
with (out/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(("genre","interval","trial","received_frame_length","ber_percent","snr_db")); w.writerows(rows)

