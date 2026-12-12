"""
p10_distance_check.py
최종 시험 녹화에서 손 미검출이 카메라 거리 때문인지 확인하는 사후 분석 (최종 점수에는 반영하지 않음).
녹화 영상에 여백을 붙여(scale < 1, 멀리 찍은 효과) 또는 가운데를 확대해(scale > 1, 가까이 찍은 효과) 다시 추출한다.

    python scripts/p10_distance_check.py      →  data/experiments/distance_check.csv
"""
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KP, VID = ROOT / "data" / "handsign_final_test", ROOT / "data" / "handsign_final_test_videos"
SCALES = [0.5, 0.7, 1.0, 1.3, 1.6]


def rescale(f, s):
    h, w = f.shape[:2]
    if s < 1:
        small = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        out = np.full_like(f, 127)
        y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
        out[y:y + small.shape[0], x:x + small.shape[1]] = small
        return out
    ch, cw = int(h / s), int(w / s)
    y, x = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(f[y:y + ch, x:x + cw], (w, h))


def detect(frames, s):
    m = mp.solutions.holistic.Holistic(model_complexity=1, refine_face_landmarks=False)
    both = pose = 0
    for f in frames:
        r = m.process(cv2.cvtColor(rescale(f, s), cv2.COLOR_BGR2RGB))
        both += r.left_hand_landmarks is not None and r.right_hand_landmarks is not None
        pose += r.pose_landmarks is not None
    m.close()
    return both / len(frames), pose / len(frames)


rows = []
for npz in sorted(KP.glob("*/*.npz")):
    if npz.parent.name.startswith("_"):
        continue
    rec = np.load(npz, allow_pickle=True)["hand_mask"].all(1).mean()
    fail = rec < 0.3
    # 실패 클립 전부 + 인마다 정상 클립 1개
    if not fail and any(r["sign"] == npz.parent.name and r["group"] == "ok" for r in rows):
        continue
    cap, frames = cv2.VideoCapture(str(VID / npz.parent.name / f"{npz.stem}.mp4")), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    for s in SCALES:
        b, p = detect(frames[::2], s)
        rows.append(dict(clip=npz.stem, sign=npz.parent.name, group="fail" if fail else "ok", recorded=f"{rec:.2f}",
                         scale=s, both_hands=f"{b:.2f}", pose=f"{p:.2f}"))
with open(ROOT / "data" / "experiments" / "distance_check.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for g in ("fail", "ok"):
    n = len({r["clip"] for r in rows if r["group"] == g})
    for s in SCALES:
        q = [r for r in rows if r["group"] == g and r["scale"] == s]
        print(f"{g:4s} n={n:2d} scale {s}: both hands {np.mean([float(r['both_hands']) for r in q]):.2f}  pose {np.mean([float(r['pose']) for r in q]):.2f}")
for c in sorted({r["clip"] for r in rows if r["group"] == "fail"}):
    print(c, [(r["scale"], r["both_hands"], r["pose"]) for r in rows if r["clip"] == c])
