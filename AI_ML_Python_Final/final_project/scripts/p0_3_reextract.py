"""
p0_3_reextract.py
녹화 영상(mp4)에서 키포인트를 다시 추출한다. 저조도 보정(--enhance)의 효과 비교용.

    python scripts/p0_3_reextract.py --src data/handsign_test --out data/handsign_test_re              # 대조군
    python scripts/p0_3_reextract.py --src data/handsign_test --out data/handsign_test_enh --enhance   # 보정

영상은 <src>_videos/<인>/<클립>.mp4 에서 읽고, 시간 정보는 원래 npz 의 것을 그대로 쓴다.
"""
import argparse
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from p0_record_hand_signs import hand_to_array, pose_to_array, to_long_format  # noqa: E402
from utils.lowlight import enhance_if_dark  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--enhance", action="store_true")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    videos = src.parent / (src.name + "_videos")
    before, after = [], []
    for npz in sorted(p for p in src.glob("*/*.npz") if not p.parent.name.startswith("_")):
        vid = videos / npz.parent.name / f"{npz.stem}.mp4"
        if not vid.exists():
            print("no video:", npz.stem)
            continue
        d = np.load(npz, allow_pickle=True)
        # 클립마다 새로 시작해야 앞 클립의 추적 상태가 넘어오지 않는다
        holistic = mp.solutions.holistic.Holistic(model_complexity=1, refine_face_landmarks=False)
        cap = cv2.VideoCapture(str(vid))
        H, M, P, W = [], [], [], []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            r = holistic.process(cv2.cvtColor(enhance_if_dark(f) if args.enhance else f, cv2.COLOR_BGR2RGB))
            (l, lo), (rr, ro) = hand_to_array(r.left_hand_landmarks), hand_to_array(r.right_hand_landmarks)
            H.append(np.concatenate([l, rr]))
            M.append([lo, ro])
            P.append(pose_to_array(r.pose_landmarks))
            W.append(pose_to_array(r.pose_world_landmarks))
        cap.release()
        holistic.close()
        n = min(len(H), len(d["timestamps"]))
        H, M, P, W = np.array(H[:n], np.float32), np.array(M[:n], bool), np.array(P[:n], np.float32), np.array(W[:n], np.float32)
        (out / npz.parent.name).mkdir(parents=True, exist_ok=True)
        np.savez(out / npz.parent.name / npz.name, data=to_long_format(H, M, P), hands=H, hand_mask=M, pose=P,
                 pose_world=W, timestamps=d["timestamps"][:n], fps=d["fps"], img_size=d["img_size"], label=str(d["label"]))
        if npz.parent.name != "none":
            before.append(d["hand_mask"].all(1).mean())
            after.append(M.all(1).mean())
    print(f"{args.out}: {len(after)} sign clips | both-hands detection {np.mean(before):.3f} (recorded) -> {np.mean(after):.3f}"
          f" | clips with no detection {sum(b == 0 for b in before)} -> {sum(a == 0 for a in after)}")


if __name__ == "__main__":
    main()
