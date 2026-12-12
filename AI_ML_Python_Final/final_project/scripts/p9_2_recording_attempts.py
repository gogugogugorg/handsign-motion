"""
p9_2_recording_attempts.py
최종 시험 녹화의 모든 시도(지운 것 포함)를 집계하고, 두 손 미검출로 지운 시도를 실패로 넣은 정확도를 계산한다.
두 손이 한 프레임도 검출되지 않으면 파이프라인은 항상 none 을 출력하므로, 모델을 돌리지 않아도 오답으로 확정된다.

    python scripts/p9_2_recording_attempts.py
입력: data/experiments/final_test_recording_log.txt, final_results.csv   출력: data/experiments/recording_attempts.csv
"""
import csv
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "experiments"
log = (OUT / "final_test_recording_log.txt").read_text(encoding="utf-8", errors="replace").splitlines()
deleted = {m[1] for x in log if (m := re.match(r"\[deleted\] (\S+)\.npz", x))}
rows = []
for x in log:
    m = re.match(r"\[saved\] ((\w+?)_\S+)\.npz.*L (\d+)%\s+R (\d+)%\s+both (\d+)%", x)
    if m and m[2] != "none":
        rows.append(dict(clip=m[1], sign=m[2], left=int(m[3]), right=int(m[4]), both=int(m[5]), kept=m[1] not in deleted))
with open(OUT / "recording_attempts.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

kept = [r for r in rows if r["kept"]]
gone = [r for r in rows if not r["kept"]]
zero = [r for r in gone if r["both"] == 0]
part = [r for r in gone if r["both"] > 0]
print(f"attempts {len(rows)} | kept {len(kept)} | deleted {len(gone)}: both-hands 0% {len(zero)}, >0% {len(part)}")
print("deleted >0%:", ", ".join(f"{r['clip']} {r['both']}%" for r in part))
early = lambda r: r["clip"][-15:] < "20261212_235800"
allzero = [r for r in rows if r["both"] == 0]
print(f"all 0% attempts {len(allzero)} (kept {sum(r['kept'] for r in allzero)}), before 23:58: {sum(early(r) for r in allzero)}"
      f" | attempts before 23:58: {sum(early(r) for r in rows)}")
for r in csv.DictReader(open(OUT / "final_results.csv", encoding="utf-8")):
    print(f"{r['model']:4s} kept {float(r['acc']):.3f} -> with {len(zero)} zero-detection deletions as failures "
          f"{float(r['acc']) * len(kept) / (len(kept) + len(zero)):.3f} (n={len(kept) + len(zero)})")
