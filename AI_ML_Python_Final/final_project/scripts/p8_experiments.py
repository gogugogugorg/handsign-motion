"""
p8_experiments.py
제공 베이스라인 ActionMLP 에서 출발해 한 번에 한 가지씩 바꾸는 실험 (E0 → E1 → ...).

실행 (final_project 폴더에서):
    python scripts/p8_experiments.py                 # 전체
    python scripts/p8_experiments.py --only E3 E4    # 일부만

데이터 역할:
    train / val : data/handsign_keypoints  (클립 이름 해시로 고정 분할, p2 와 동일)
    dev         : data/handsign_test       (실패 진단과 실험 비교에 사용 → 최종 성능으로 보고하지 않음)
    최종 시험    : data/handsign_final_test (이 스크립트는 읽지 않음)

지표 (시드 5개 평균 ± 표준편차):
    clip acc : 인 12종 클립. 프레임(윈도우) 확률 평균의 argmax 가 정답인 비율
    none FP  : 두 손이 유효한 none 프레임 중 확신도 0.8 이상으로 인이라고 한 비율 (val none + heldout none)
출력: data/experiments/results.csv, per_sign.csv, confusion_<실험>.png
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import p1_3_handsign_post_processing as pp  # noqa: E402
from p2_handsign_dataset import stable_hash  # noqa: E402
from p3_handsign_train import plot_confusion  # noqa: E402
from p3_train_mlp import ActionMLP  # noqa: E402  (제공 베이스라인)

DATA = ROOT / "data"
OUT = DATA / "experiments"
WINDOW, STRIDE = 30, 15          # 베이스라인 설정
NONE_RULE_DIST = 0.30            # none 라벨 규칙 임계값 (정규화 손 좌표 RMS, 1 = 손 크기)
EPOCHS, BATCH, LR = 30, 16, 1e-3  # 베이스라인 설정

# 실험 정의: 앞 실험에서 한 가지씩만 바뀐다
EXPERIMENTS = {
    "E0": dict(desc="baseline: body pose, 30-frame window", inp="pose", unit="window"),
    "E1": dict(desc="input -> raw hand keypoints", inp="hand_raw", unit="window"),
    "E2": dict(desc="+ post-processing & normalization", inp="hand_norm", unit="window"),
    "E3": dict(desc="window -> single frame", inp="hand_norm", unit="frame"),
    "E4": dict(desc="+ mirror augmentation", inp="hand_norm", unit="frame", mirror=True),
    # E5: none 으로 빠지는 실패의 해법 비교 (모두 E4 에서 한 가지만 변경)
    "E5a": dict(desc="E4 + class-weighted loss", inp="hand_norm", unit="frame", mirror=True, weighted=True),
    "E5b": dict(desc="E4, no none class (conf. reject)", inp="hand_norm", unit="frame", mirror=True, none="drop"),
    "E5c": dict(desc="E4 + none relabel rule", inp="hand_norm", unit="frame", mirror=True, none="rule"),
    # E6: 접촉으로 구분되는 인(닭 · 소 · 양 · 호랑이)의 혼동 → 두 손의 관계를 특징으로
    "E6a": dict(desc="E4 + inter-hand tip distances", inp="hand_norm", unit="frame", mirror=True, feat=("tips",)),
    "E6b": dict(desc="E4 + tip dist. + finger extension", inp="hand_norm", unit="frame", mirror=True, feat=("tips", "ext")),
    "E6c": dict(desc="E6a + yaw/pitch augmentation", inp="hand_norm", unit="frame", mirror=True, feat=("tips",), yaw=20.0),
    # E7: 학습 정확도 100% 인데 dev 는 낮고 틀릴 때도 확신 → 과적합 완화
    "E7a": dict(desc="E6c + coordinate noise/scale/roll", inp="hand_norm", unit="frame", mirror=True, feat=("tips",), yaw=20.0, jitter=True),
    "E7b": dict(desc="E7a + dropout 0.3", inp="hand_norm", unit="frame", mirror=True, feat=("tips",), yaw=20.0, jitter=True, dropout=0.3),
}


# ------------------------------------------------------------
# data
# ------------------------------------------------------------
def load_dir(d):
    args = pp.parse_args([])
    out = []
    for p in sorted(d.glob("*/*.npz")):
        if p.parent.name.startswith("_"):
            continue
        clip = pp.load_clip(p)
        res = pp.process_clip(clip, args)
        raw = np.load(p, allow_pickle=True)
        pose = raw["pose_world"][:, :, :3].astype(np.float32)
        pose[..., 1] *= -1                                   # p1_create_raw_keypoints 와 같은 좌표계
        out.append(dict(
            stem=p.stem, label=clip["label"], det=res["mask_raw"].all(1).mean(),
            pose=pose, pose_ok=np.abs(pose).sum((1, 2)) > 0,
            hand_raw=raw["hands"].astype(np.float32),        # 이미지 좌표, 미검출 = 0
            hand_norm=res["norm"].reshape(-1, 42, 3).astype(np.float32),
            mask=res["mask_clean"],
        ))
    return out


def split_train_val(clips, min_det=0.5, val_ratio=0.2):
    """p2_handsign_dataset 과 같은 규칙: 검출률 필터 + 클립 이름 해시 분할"""
    train, val = [], []
    for lab in sorted({c["label"] for c in clips}):
        cs = [c for c in clips if c["label"] == lab
              and (c["mask"].any() if lab == "none" else c["det"] >= min_det)]
        h = np.array([stable_hash(c["stem"]) for c in cs])
        v = set(np.where(h < val_ratio)[0].tolist()) or {int(h.argmin())}
        val += [c for i, c in enumerate(cs) if i in v]
        train += [c for i, c in enumerate(cs) if i not in v]
    return train, val


def samples(clip, cfg, training=False):
    """클립 → 모델 입력 (N, T, D). window 는 (N,30,D), frame 은 (N,1,D)"""
    x = clip[cfg["inp"]]
    if cfg["unit"] == "window":
        if cfg["inp"] == "pose":
            x = x[clip["pose_ok"]]
        x = x.reshape(len(x), x.shape[1] * x.shape[2])
        w = [x[t:t + WINDOW] for t in range(0, len(x) - WINDOW + 1, STRIDE)]
        return np.array(w, np.float32).reshape(-1, WINDOW, x.shape[1])
    # 프레임 단위: 인은 두 손이 모두 유효한 프레임만, none 학습은 한 손만 있어도 사용
    keep = clip["mask"].any(1) if (training and clip["label"] == "none") else clip["mask"].all(1)
    return x[keep].reshape(-1, 1, x.shape[1] * x.shape[2])


def mirror(x):
    """거울 반전: 왼손 <-> 오른손 교체 + x 부호 반전. x (N,T,126)"""
    h = x.reshape(*x.shape[:2], 42, 3)
    h = np.concatenate([h[:, :, 21:], h[:, :, :21]], axis=2) * np.array([-1, 1, 1], np.float32)
    return h.reshape(x.shape)


TIPS, MCPS = [4, 8, 12, 16, 20], [2, 5, 9, 13, 17]


def add_features(x, feat):
    """좌표 (N,1,126) 뒤에 관계 특징을 붙인다. 거울 반전/회전 이후의 좌표에서 계산해야 일관된다."""
    if not feat:
        return x
    h = x.reshape(len(x), 2, 21, 3)
    both = (np.abs(h).sum((2, 3)) > 0).all(1)
    parts = [x[:, 0]]
    if "tips" in feat:                                       # 왼손 손끝 5 x 오른손 손끝 5 거리
        d = np.linalg.norm(h[:, 0, TIPS][:, :, None] - h[:, 1, TIPS][:, None], axis=-1).reshape(len(x), -1)
        parts.append(d * both[:, None])
    if "ext" in feat:                                        # 손가락 펴짐: 손목~손끝 / 손목~손가락 뿌리
        tip = np.linalg.norm(h[:, :, TIPS] - h[:, :, :1], axis=-1)
        mcp = np.linalg.norm(h[:, :, MCPS] - h[:, :, :1], axis=-1)
        parts.append(np.clip(tip / np.maximum(mcp, 1e-3), 0, 5).reshape(len(x), -1) * (mcp.min(2) > 0).repeat(5, 1))
    return np.concatenate(parts, 1).astype(np.float32)[:, None]


def rotate_yaw_pitch(x, rng, deg):
    """정규화 손 좌표의 무작위 3D 회전 (좌우 / 상하로 몸을 돌린 시점 변화 흉내)"""
    a, b = np.radians(rng.uniform(-deg, deg, (2, len(x), 1)))
    h = x.reshape(len(x), 42, 3)
    X, Y, Z = h[..., 0], h[..., 1], h[..., 2]
    X, Z = X * np.cos(a) + Z * np.sin(a), -X * np.sin(a) + Z * np.cos(a)
    Y, Z = Y * np.cos(b) - Z * np.sin(b), Y * np.sin(b) + Z * np.cos(b)
    return np.stack([X, Y, Z], -1).reshape(x.shape).astype(np.float32)


def perturb(x, rng):
    """화면 평면 회전 ±15도, 크기 ±10%, 좌표 노이즈 0.02 (미검출 손의 0 은 유지)"""
    h = x.reshape(len(x), 42, 3).copy()
    empty = np.abs(h).sum(2) == 0
    a = np.radians(rng.uniform(-15, 15, (len(h), 1)))
    X, Y = h[..., 0].copy(), h[..., 1].copy()
    h[..., 0], h[..., 1] = X * np.cos(a) - Y * np.sin(a), X * np.sin(a) + Y * np.cos(a)
    h = h * rng.uniform(0.9, 1.1, (len(h), 1, 1)) + rng.normal(0, 0.02, h.shape)
    h[empty] = 0
    return h.reshape(x.shape).astype(np.float32)


def with_dropout(net, p):
    """베이스라인 구조는 그대로 두고 ReLU 뒤에 Dropout 만 추가"""
    layers = []
    for m in net.network:
        layers.append(m)
        if isinstance(m, nn.ReLU):
            layers.append(nn.Dropout(p))
    net.network = nn.Sequential(*layers)
    return net


def ambiguous_none(train, thr=NONE_RULE_DIST):
    """
    none 라벨 규칙: 학습 인 프레임(거울 반전 포함)과의 최근접 거리 중앙값이 thr 미만인 none 클립은
    '인과 구분되지 않는 손 모양'으로 보고 학습에서 제외한다. 학습 데이터만 사용.
    """
    hands = lambda c: c["hand_norm"][c["mask"].all(1)].reshape(-1, 126)
    S = np.concatenate([hands(c) for c in train if c["label"] != "none"])
    S = np.concatenate([S, mirror(S[:, None])[:, 0]])
    out = set()
    for c in train:
        x = hands(c)
        if c["label"] == "none" and len(x) >= 3:
            d = np.array([np.sqrt(((S - v) ** 2).mean(1)).min() for v in x])
            if np.median(d) < thr:
                out.add(c["stem"])
    return out


def stack(clips, labels, cfg):
    xs = [samples(c, cfg, training=True) for c in clips]
    y = np.concatenate([np.full(len(x), labels.index(c["label"])) for x, c in zip(xs, clips)])
    return np.concatenate(xs), y


# ------------------------------------------------------------
# train / eval
# ------------------------------------------------------------
def train(cfg, trn, val, labels, seed):
    if cfg.get("none") == "drop":
        trn, val = ([c for c in cs if c["label"] != "none"] for cs in (trn, val))
    elif cfg.get("none") == "rule":
        bad = ambiguous_none(trn)
        trn = [c for c in trn if c["stem"] not in bad]
        if seed == 0:
            print(f"    none rule excludes {len(bad)}: {sorted(bad)}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, y = stack(trn, labels, cfg)
    Xv, yv = stack(val, labels, cfg)
    feat = cfg.get("feat")
    Xv, yv = torch.from_numpy(add_features(Xv, feat)), torch.from_numpy(yv)
    y = torch.from_numpy(y).long()
    dim = add_features(X[:2], feat).shape[2]
    net = ActionMLP(input_size=X.shape[1] * dim, num_classes=len(labels))
    if cfg.get("dropout"):
        net = with_dropout(net, cfg["dropout"])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    w = None
    if cfg.get("weighted"):
        n = torch.bincount(y, minlength=len(labels)).float()
        w = n.sum() / (len(labels) * n.clamp(min=1))
    ce = nn.CrossEntropyLoss(weight=w)
    best = (-1.0, None)
    Xm = mirror(X) if cfg.get("mirror") else None
    for _ in range(EPOCHS):
        Xe = X
        if Xm is not None:                                   # 매 epoch 절반을 거울 반전
            Xe = np.where((rng.random(len(X)) < 0.5)[:, None, None], Xm, X)
        if cfg.get("yaw"):
            Xe = rotate_yaw_pitch(Xe, rng, cfg["yaw"])
        if cfg.get("jitter"):
            Xe = perturb(Xe, rng)
        Xe = torch.from_numpy(add_features(Xe, feat))
        net.train()
        perm = rng.permutation(len(y))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            ce(net(Xe[b]), y[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = (net(Xv).argmax(1) == yv).float().mean().item()
        if acc > best[0]:
            best = (acc, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    net.eval()
    with torch.no_grad():                                    # 과적합 확인용: 증강 없는 학습 데이터 정확도
        net.train_acc = (net(torch.from_numpy(add_features(X, feat))).argmax(1) == y).float().mean().item()
    return net.eval()


def probs(net, clip, cfg):
    x = samples(clip, cfg)
    if len(x) == 0:
        return None
    with torch.no_grad():
        return torch.softmax(net(torch.from_numpy(add_features(x, cfg.get("feat")))), 1).numpy()


def eval_signs(net, clips, labels, cfg):
    """인 클립의 (정답, 예측) 목록. 유효 입력이 없으면 none 으로 예측한 것으로 본다."""
    out = []
    for c in clips:
        if c["label"] == "none":
            continue
        p = probs(net, c, cfg)
        pred = labels.index("none") if p is None else int(p.mean(0).argmax())
        out.append((labels.index(c["label"]), pred))
    return np.array(out)


def eval_none_fp(net, clips, labels, cfg, conf=0.8):
    n = k = 0
    for c in clips:
        if c["label"] != "none":
            continue
        p = probs(net, c, cfg)
        if p is not None:
            k += int(((p.argmax(1) != labels.index("none")) & (p.max(1) >= conf)).sum())
            n += len(p)
    return k / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--dev", default=str(DATA / "handsign_test"), help="dev 폴더 (저조도 보정본 비교용)")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)

    trn, val = split_train_val(load_dir(DATA / "handsign_keypoints"))
    dev = load_dir(Path(args.dev))
    heldout = load_dir(DATA / "handsign_heldout")
    labels = sorted({c["label"] for c in trn})
    signs = [s for s in labels if s != "none"]
    n_sign = lambda cs: sum(c["label"] != "none" for c in cs)
    print(f"clips: train {len(trn)} | val {len(val)} ({n_sign(val)} signs) | dev {len(dev)} ({n_sign(dev)} signs) "
          f"| seeds {args.seeds}\n")

    rows, per_sign = [], []
    for name in args.only or EXPERIMENTS:
        cfg = EXPERIMENTS[name]
        V, D, FP, TR, cm = [], [], [], [], np.zeros((len(labels), len(labels)), int)
        for seed in range(args.seeds):
            net = train(cfg, trn, val, labels, seed)
            v, d = eval_signs(net, val, labels, cfg), eval_signs(net, dev, labels, cfg)
            V.append((v[:, 0] == v[:, 1]).mean())
            D.append((d[:, 0] == d[:, 1]).mean())
            TR.append(net.train_acc)
            np.add.at(cm, (d[:, 0], d[:, 1]), 1)
            FP.append(eval_none_fp(net, val + heldout, labels, cfg))
        shape = add_features(samples(trn[0], cfg, training=True), cfg.get("feat")).shape[1:]
        recall = {s: cm[labels.index(s), labels.index(s)] / cm[labels.index(s)].sum() for s in signs}
        fp_n = FP[0][1]
        rows.append(dict(exp=name, change=cfg["desc"], input=f"{shape[0]}x{shape[1]}",
                         train_acc=f"{np.mean(TR):.3f}", val_clip=f"{np.mean(V):.3f}", val_sd=f"{np.std(V):.3f}",
                         dev_clip=f"{np.mean(D):.3f}", dev_sd=f"{np.std(D):.3f}",
                         none_fp=f"{np.mean([f[0] for f in FP]):.3f}", none_samples=fp_n))
        per_sign.append(dict(exp=name, **{s: f"{recall[s]:.2f}" for s in signs}))
        print(f"{name} {cfg['desc']:40s} in {shape[0]}x{shape[1]:<4d} train {np.mean(TR):.3f}  val {np.mean(V):.3f}±{np.std(V):.3f}  "
              f"dev {np.mean(D):.3f}±{np.std(D):.3f}  none FP {np.mean([f[0] for f in FP]):.3f} (n={fp_n})")
        print("   ", "  ".join(f"{s} {recall[s]:.2f}" for s in signs), flush=True)
        pairs = [(cm[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j]
        print("    top confusions:", ", ".join(f"{a}->{b} {n}" for n, a, b in sorted(pairs, reverse=True)[:5] if n), "\n")
        plot_confusion(cm, labels, f"{name}: {cfg['desc']} (dev clips x {args.seeds} seeds)", OUT / f"confusion_{name}.png")

    if not args.only:
        for fn, data in (("results.csv", rows), ("per_sign.csv", per_sign)):
            with open(OUT / fn, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
        print("saved", OUT)


if __name__ == "__main__":
    main()
