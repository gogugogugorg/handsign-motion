"""
p11_demo_video.py
최종 시험 녹화(학습 · 검증에 쓰지 않은 영상) 위에 E9 모델의 프레임별 예측과 확신도를 그려 데모 MP4 를 만든다.
영상 원본이 필요하므로 저장소만으로는 실행되지 않는다 (영상은 저장소에 올리지 않음). 웹캠 데모는 p5_handsign_realtime.py.

    python scripts/p11_demo_video.py      →  data/output/demo_final.mp4, data/output/demo_frames/*.png
"""
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import p8_experiments as E

SIGNS = ["rat", "ox", "tiger", "hare", "dragon", "snake", "horse", "ram", "monkey", "bird", "dog", "boar", "none"]
KR = dict(zip(SIGNS, ["쥐", "소", "호랑이", "토끼", "용", "뱀", "말", "양", "원숭이", "닭", "개", "돼지", "none"]))
EN = {s: s.capitalize() if s != "none" else "none" for s in SIGNS}
FPS, W, H, PANEL = 15, 960, 720, 320
F = lambda n: ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", n)
BG, WHITE, GREY = (24, 28, 36), (255, 255, 255), (150, 158, 170)
GREEN, RED, AMBER = (0, 170, 130), (225, 70, 60), (240, 170, 40)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
         (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def load_net():
    ck = torch.load(E.ROOT / "checkpoints" / "final_E9.pth")
    cfg = E.EXPERIMENTS[ck["config"]]
    net = E.ActionMLP(input_size=ck["state_dict"]["network.1.weight"].shape[1], num_classes=len(ck["labels"]))
    if cfg.get("dropout"):
        net = E.with_dropout(net, cfg["dropout"])
    net.load_state_dict(ck["state_dict"])
    return net.eval(), ck["labels"], cfg


def frame_probs(net, labels, cfg, clip):
    """프레임별 확률. 두 손이 유효하지 않으면 None (파이프라인 출력은 none)"""
    ok = clip["mask"].all(1)
    out = [None] * len(ok)
    if ok.any():
        for i, p in zip(np.where(ok)[0], E.probs(net, clip, cfg)):
            out[i] = p
    return out


def card(title, lines, secs):
    im = Image.new("RGB", (W + PANEL, H), BG)
    d = ImageDraw.Draw(im)
    d.text(((W + PANEL) // 2, 170), title, font=F(46), fill=WHITE, anchor="mm")
    for i, t in enumerate(lines):
        d.text(((W + PANEL) // 2, 290 + i * 62), t, font=F(30), fill=GREY, anchor="mm")
    return [cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)] * int(secs * FPS)


def render(net, labels, cfg, clip):
    lab, stem = clip["label"], clip["stem"]
    raw = np.load(E.DATA / "handsign_final_test" / lab / f"{stem}.npz", allow_pickle=True)
    cap, vids = cv2.VideoCapture(str(E.DATA / "handsign_final_test_videos" / lab / f"{stem}.mp4")), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        vids.append(f)
    P = frame_probs(net, labels, cfg, clip)
    ts = raw["timestamps"] - raw["timestamps"][0]
    n = min(len(vids), len(P))
    frames = []
    for t in np.arange(0, ts[n - 1], 1 / FPS):
        i = int(np.searchsorted(ts[:n], t, side="right") - 1)
        img = cv2.resize(vids[i], (W, H))
        for s, col in ((0, (255, 170, 40)), (1, (40, 170, 255))):
            if raw["hand_mask"][i, s]:
                q = (raw["hands"][i, s * 21:(s + 1) * 21, :2] * [W, H]).astype(int)
                for a, b in BONES:
                    cv2.line(img, tuple(map(int, q[a])), tuple(map(int, q[b])), col, 2, cv2.LINE_AA)
        img = cv2.flip(img, 1)
        p = P[i]
        pred, conf = ("none", None) if p is None else (labels[int(p.argmax())], float(p.max()))
        good = pred == lab
        im = Image.new("RGB", (W + PANEL, H), BG)
        im.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(im)
        col = GREEN if good else RED
        d.rectangle([0, H - 92, W, H], fill=col)
        msg = f"예측  {KR[pred]} ({EN[pred]})" if pred != "none" else "예측  none"
        d.text((24, H - 46), msg + ("   손 미검출" if p is None else f"   {conf:.0%}"), font=F(42), fill=WHITE, anchor="lm")
        d.text((W - 24, H - 46), "정답" if good else "오답", font=F(38), fill=WHITE, anchor="rm")
        x = W + 24
        d.text((x, 34), "실제 동작", font=F(20), fill=GREY)
        d.text((x, 62), f"{KR[lab]} ({EN[lab]})" if lab != "none" else "none", font=F(34), fill=WHITE)
        d.text((x, 138), "클래스별 확신도", font=F(20), fill=GREY)
        for k, s in enumerate(SIGNS):
            y, v = 176 + k * 40, 0.0 if p is None else float(p[labels.index(s)])
            d.text((x, y), KR[s], font=F(20), fill=WHITE if s in (pred, lab) else GREY)
            d.rectangle([x + 78, y + 8, x + 218, y + 22], fill=(52, 58, 70))
            if v > 0.005:
                d.rectangle([x + 78, y + 8, x + 78 + int(140 * v), y + 22], fill=(col if s == pred else AMBER))
            d.text((x + 226, y + 2), f"{v:.0%}", font=F(16), fill=GREY)
        frames.append(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
    return frames


def main():
    net, labels, cfg = load_net()
    test = E.load_dir(E.DATA / "handsign_final_test")
    info = []
    for c in test:
        P = frame_probs(net, labels, cfg, c)
        valid = [p for p in P if p is not None]
        pred = "none" if not valid else labels[int(np.mean(valid, 0).argmax())]
        acc = np.mean([("none" if p is None else labels[int(p.argmax())]) == c["label"] for p in P])
        info.append((c, pred, acc))
    wrong = [(c, p) for c, p, _ in info if p != c["label"]]
    print("clip-level errors:", [(c["stem"], p) for c, p in wrong])
    # 성공 장면: 클래스마다 프레임 정확도가 가장 높은 클립 / 실패 장면: 틀린 클립 전부
    show = []
    for s in SIGNS:
        ok = [(c, a) for c, p, a in info if c["label"] == s and p == s]
        ok = [(c, a) for c, a in ok if c["mask"].all(1).any()] or ok
        show.append(max(ok, key=lambda v: v[1])[0])
    out = E.DATA / "output" / "demo_final.mp4"
    shots = E.DATA / "output" / "demo_frames"
    shots.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W + PANEL, H))
    total = 0
    parts = [card("웹캠 손 인(印) 인식", ["쥐 · 소 · 호랑이 · 토끼 · 용 · 뱀 · 말", "양 · 원숭이 · 닭 · 개 · 돼지 · none", "학습에 쓰지 않은 영상"], 4)]
    for c in show:
        parts.append(render(net, labels, cfg, c))
        cv2.imencode(".png", parts[-1][len(parts[-1]) // 2])[1].tofile(str(shots / f"ok_{c['label']}.png"))
    parts.append(card("실패 장면", [], 2))
    for c, p in wrong:
        parts.append(render(net, labels, cfg, c))
        cv2.imencode(".png", parts[-1][len(parts[-1]) // 2])[1].tofile(str(shots / f"fail_{c['stem']}.png"))
    for fr in parts:
        for f in fr:
            vw.write(f)
        total += len(fr)
    vw.release()
    # 브라우저 / E-class 에서 재생되도록 H.264 로 변환
    h264 = out.with_name("demo_final_h264.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(out), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(h264)], check=True)
    h264.replace(out)
    print(f"saved {out}  {total / FPS:.1f}s  {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
