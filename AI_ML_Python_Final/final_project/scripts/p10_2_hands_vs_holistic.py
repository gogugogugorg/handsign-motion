"""
p10_2_hands_vs_holistic.py
손 미검출의 원인 확인: Holistic(몸 → 손)과 Hands(손만)를 같은 최종 시험 영상에서 비교한다. 사후 분석이며 최종 점수에는 반영하지 않음.

    python scripts/p10_2_hands_vs_holistic.py   →  data/experiments/hands_vs_holistic.csv
"""
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KP, VID = ROOT / "data" / "handsign_final_test", ROOT / "data" / "handsign_final_test_videos"
rows = []
for npz in sorted(p for p in KP.glob("*/*.npz") if not p.parent.name.startswith("_")):
    rec = np.load(npz, allow_pickle=True)["hand_mask"].all(1).mean()
    hol = mp.solutions.holistic.Holistic(model_complexity=1, refine_face_landmarks=False)
    han = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1)
    cap, n, a, pose, b = cv2.VideoCapture(str(VID / npz.parent.name / f"{npz.stem}.mp4")), 0, 0, 0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        r, h = hol.process(rgb), han.process(rgb)
        n += 1
        pose += r.pose_landmarks is not None
        a += r.left_hand_landmarks is not None and r.right_hand_landmarks is not None
        b += h.multi_hand_landmarks is not None and len(h.multi_hand_landmarks) == 2
    hol.close(); han.close()
    rows.append(dict(clip=npz.stem, sign=npz.parent.name, recorded=f"{rec:.2f}", holistic=f"{a / n:.2f}",
                     holistic_pose=f"{pose / n:.2f}", hands_only=f"{b / n:.2f}"))
with open(ROOT / "data" / "experiments" / "hands_vs_holistic.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
m = lambda q, k: np.mean([float(r[k]) for r in q])
for name, q in (("failed (recorded < 30%)", [r for r in rows if float(r["recorded"]) < .3]),
                ("ok", [r for r in rows if float(r["recorded"]) >= .3])):
    print(f"{name:24s} n={len(q):2d}  Holistic {m(q, 'holistic'):.2f} (pose {m(q, 'holistic_pose'):.2f})  Hands only {m(q, 'hands_only'):.2f}")
print("failed clips:", [(r["clip"], r["holistic"], r["hands_only"]) for r in rows if float(r["recorded"]) < .3])
for s in sorted({r["sign"] for r in rows}):
    q = [r for r in rows if r["sign"] == s]
    print(f"  {s:7s} Holistic {m(q, 'holistic'):.2f}  Hands {m(q, 'hands_only'):.2f}", end="")
print()
