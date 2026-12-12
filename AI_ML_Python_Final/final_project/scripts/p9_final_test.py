"""
p9_final_test.py
최종 시험 세트(data/handsign_final_test) 채점. 모델 선택이 끝난 뒤 한 번만 실행한다.

    python scripts/p9_final_test.py

채점 전에 정한 네 모델:
    E0  제공 베이스라인
    E4  거울 반전까지
    E7b dev 로 고른 최종 구조 (dev 데이터는 학습에 쓰지 않음)
    E9  E7b 와 같은 설정 + dev 세션을 학습에 추가 (세션 다양성 가설)
지표: 인 클립 정확도(시드 5개). 'mirrored' 는 시험 세트를 좌우 반전한 사본 (손 역할이 바뀐 경우의 대용).
출력: data/experiments/final_results.csv, final_per_sign.csv, final_predictions.csv, confusion_final_<모델>.png,
      checkpoints/final_E7b.pth, final_E9.pth
"""
import csv

import numpy as np
import torch

import p8_experiments as E

MODELS = {"E0": ("E0", False), "E4": ("E4", False), "E7b": ("E7b", False), "E9": ("E7b", True)}
SEEDS = 5


def flip_clip(c):
    x = c["hand_norm"]
    return dict(c, hand_norm=E.mirror(x.reshape(len(x), 1, 126)).reshape(x.shape), mask=c["mask"][:, ::-1])


def main():
    torch.set_num_threads(4)
    trn, val = E.split_train_val(E.load_dir(E.DATA / "handsign_keypoints"))
    # dev 도 학습 데이터와 같은 검출률 기준으로 거른다
    dev = [c for c in E.load_dir(E.DATA / "handsign_test") if (c["mask"].any() if c["label"] == "none" else c["det"] >= 0.5)]
    test = E.load_dir(E.DATA / "handsign_final_test")
    labels = sorted({c["label"] for c in trn})
    signs = [s for s in labels if s != "none"]
    sign_clips = [c for c in test if c["label"] != "none"]
    usable = np.array([c["mask"].all(1).any() for c in sign_clips])
    print(f"final test: {len(sign_clips)} sign clips ({(~usable).sum()} without any two-hand frame), "
          f"{len(test) - len(sign_clips)} none | dev clips added in E9: {len(dev)}\n")

    rows, per, preds = [], [], []
    for name, (exp, add_dev) in MODELS.items():
        cfg = E.EXPERIMENTS[exp]
        A, U, F, N, cm = [], [], [], [], np.zeros((len(labels),) * 2, int)
        for seed in range(SEEDS):
            net = E.train(cfg, trn + dev if add_dev else trn, val, labels, seed)
            r = E.eval_signs(net, test, labels, cfg)
            ok = r[:, 0] == r[:, 1]
            A.append(ok.mean())
            U.append(ok[usable].mean())
            if cfg["inp"] == "hand_norm":
                f = E.eval_signs(net, [flip_clip(c) for c in test], labels, cfg)
                F.append((f[:, 0] == f[:, 1]).mean())
            N.append(E.eval_none_fp(net, test, labels, cfg))
            np.add.at(cm, (r[:, 0], r[:, 1]), 1)
            for c, (y, p) in zip(sign_clips, r):
                q = E.probs(net, c, cfg)
                preds.append(dict(model=name, seed=seed, clip=c["stem"], true=labels[y], pred=labels[p],
                                  prob="" if q is None else f"{q.mean(0)[p]:.3f}"))
            if seed == 0 and name in ("E7b", "E9"):
                torch.save({"state_dict": net.state_dict(), "labels": labels, "config": exp},
                           E.ROOT / "checkpoints" / f"final_{name}.pth")
        rec = {s: cm[labels.index(s), labels.index(s)] / cm[labels.index(s)].sum() for s in signs}
        rows.append(dict(model=name, config=exp, dev_in_training=add_dev, acc=f"{np.mean(A):.3f}", sd=f"{np.std(A):.3f}",
                         acc_detected=f"{np.mean(U):.3f}", acc_mirrored=f"{np.mean(F):.3f}" if F else "",
                         none_fp=f"{np.mean([n[0] for n in N]):.3f}", none_samples=N[0][1]))
        per.append(dict(model=name, **{s: f"{rec[s]:.2f}" for s in signs}))
        print(rows[-1])
        print("   ", "  ".join(f"{s} {rec[s]:.2f}" for s in signs))
        pairs = sorted(((cm[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j), reverse=True)
        print("    top confusions:", ", ".join(f"{a}->{b} {n}" for n, a, b in pairs[:5] if n), "\n", flush=True)
        E.plot_confusion(cm, labels, f"Final test, {name} (48 sign clips x {SEEDS} seeds)", E.OUT / f"confusion_final_{name}.png")
    for fn, data in (("final_results.csv", rows), ("final_per_sign.csv", per), ("final_predictions.csv", preds)):
        with open(E.OUT / fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    main()
