# 웹캠 손 인(印) 실시간 인식

AI/ML 기말 프로젝트 · 12지 인 + none, 13클래스

웹캠으로 12지 인(쥐 · 소 · 호랑이 · … · 돼지)을 맺으면 MediaPipe Holistic 으로 손 42점 + 전신 33점을 추출하고,
후처리한 뒤 MLP 로 인을 분류한다. 정해진 순서로 인을 맺으면 술법 이펙트(화둔 · 치도리)가 실시간으로 나타난다.

## 결과 요약

인 클립 정확도 (%), seed 5개 평균 ± 표준편차. 개발 시험 = 진단과 모델 선택에 쓴 별도 저조도 세션(38클립),
최종 시험 = 날짜 · 장소 · 옷이 다른 세션(48클립, 모델을 정한 뒤 한 번만 채점).

| 모델 | 개발 시험 | 최종 시험 |
|---|---|---|
| E0 제공 베이스라인 (전신 33점, 30프레임) | 11.1 ± 1.1 | 13.8 ± 2.1 |
| E4 손 42점 + 후처리 · 정규화 + 1프레임 + 거울 반전 | 70.5 ± 4.2 | 80.4 ± 1.0 |
| E7b + 손끝 거리, 회전 · 노이즈 증강, dropout | 74.7 ± 4.9 | 84.2 ± 1.7 |
| **E9 = E7b + 개발 시험 세션을 학습에 추가 (최종)** | – | **92.1 ± 1.6** |

- 두 손이 한 번도 검출되지 않아 지운 녹화 시도 16회를 오답으로 포함하면 E9 는 **69.1%**. 남은 오류는 대부분 손 검출 단계의 문제.
- 모든 데이터의 촬영자는 1명이다. 다른 사람에 대한 성능은 측정하지 못했다.
- 전체 실험표: `data/experiments/results.csv`, 최종 시험: `final_results.csv`, 혼동 행렬: `confusion_*.png`

후처리: 두 손 유효 프레임이 가장 낮은 인 65 → 84%, 떨림 평균 −59%. 제공된 발 기준 높이 보정은 상반신 촬영에 맞지 않아 제외 (손목 떨림 +528%).

## 폴더 구조

```
AI_ML_UnityProject/
├── requirements.txt
├── AI_ML_Python_Final/final_project/
│   ├── environment.yml                      # conda 용 (requirements.txt 대신 사용 가능)
│   ├── scripts/
│   │   ├── p0_record_hand_signs.py          # 웹캠 녹화 (인 이름별 클립)
│   │   ├── p0_2_extract_from_video.py       # 녹화 영상 → 키포인트 (세션 영상에서 none 추출)
│   │   ├── p1_3_handsign_post_processing.py # 손 전용 후처리 + 전후 비교 그래프
│   │   ├── p1_4_provided_postprocess_pose.py# 제공된 높이 보정을 전신 3D 에 적용
│   │   ├── p2_handsign_dataset.py           # 프레임 단위 데이터셋 (클립 이름 해시로 train/val 고정)
│   │   ├── p3_handsign_train.py             # MLP 학습 (증강 + hand dropout)
│   │   ├── p5_handsign_realtime.py          # 실시간 인식 + 술법 이펙트
│   │   ├── p6_handsign_evaluate.py          # 시험 세트로 여러 모델 채점
│   │   ├── p7_export_unity_hands.py         # Unity 시각화용 CSV
│   │   ├── p8_experiments.py                # 실험 E0~E7b (베이스라인 비교)
│   │   ├── p9_final_test.py                 # 최종 모델 학습 + 최종 시험 채점
│   │   ├── p9_2_recording_attempts.py       # 최종 시험 녹화 시도 기록 분석
│   │   ├── p0_3_reextract.py, p10_*.py      # 저조도 보정 · 검출기 비교 (영상 필요, 결과 CSV 만 제공)
│   │   ├── p11_demo_video.py                # 데모 영상 생성 (영상 필요)
│   │   └── p1_create_raw_keypoints.py, p1_2_post_processing.py, p2_create_dataset.py,
│   │       p3_train_mlp.py, p4_predict.py, ex2_mnist.py   # 수업 제공 참고 코드 (수정 없음)
│   ├── utils/handsign_features.py           # 특징 계산 (학습 · 실시간 공용)
│   ├── checkpoints/final_E9.pth             # 최종 모델 (final_E7b: 비교용, handsign_mlp*: 이전 버전)
│   ├── data/
│   │   ├── handsign_keypoints/<인>/*.npz     # 녹화 원본 키포인트 (학습용)
│   │   ├── handsign_test/<인>/*.npz          # 개발 시험 (저조도 세션)
│   │   ├── handsign_final_test/<인>/*.npz    # 최종 시험
│   │   ├── experiments/                      # 실험 결과 CSV, 혼동 행렬
│   │   ├── handsign_heldout/none/*.npz       # 시험용 none
│   │   └── */_report/                        # 그래프 · 리포트 CSV
└── HandSignViewer/                           # Unity 6 시각화 프로젝트 (원본 vs 후처리 손 재생)
```

## 설치

Python 3.10, GPU 불필요.

```bash
pip install -r requirements.txt
cd AI_ML_Python_Final/final_project
```

## 실행 순서

모든 명령은 `AI_ML_Python_Final/final_project` 폴더에서 실행. 키포인트와 라벨(폴더명)이 저장소에 있어 **1번부터 바로** 실행할 수 있다.

| 단계 | 명령 | 결과 |
|---|---|---|
| 1. 후처리 | `python scripts/p1_3_handsign_post_processing.py` | `data/handsign_processed/` + 검출률 · 떨림 그래프 |
| 2. 실험 E0~E7b | `python scripts/p8_experiments.py` (일부만: `--only E0 E4`) | `data/experiments/results.csv`, `per_sign.csv` |
| 3. **최종 학습 + 채점** | `python scripts/p9_final_test.py` | `checkpoints/final_E9.pth`, `data/experiments/final_*.csv` |
| 4. **실시간 데모** | `python scripts/p5_handsign_realtime.py` | 웹캠 창 (R 초기화, S 스켈레톤, Q 종료) |

저장된 모델로 데모만 볼 때는 4번만 실행하면 된다. 두 손과 상반신이 화면에 들어오도록 카메라에서 조금 떨어진다.

직접 녹화할 때: `python scripts/p0_record_hand_signs.py` (A/D 인 선택, SPACE 녹화).
이전 버전 모델의 학습과 채점은 `p2_handsign_dataset.py` → `p3_handsign_train.py` → `p6_handsign_evaluate.py`, Unity 용 CSV 는 `p7_export_unity_hands.py`.

### 실시간 술법

| 술법 | 인 순서 |
|---|---|
| 화둔 · 호화구의 술 | 뱀 → 양 → 원숭이 → 돼지 → 말 → 호랑이 |
| 치도리 | 소 → 토끼 → 원숭이 |

인을 0.3초 이상 (확률 0.8 이상) 유지하면 확정, 다음 인은 5초 안에. 옵션: `--conf`, `--hold`, `--timeout`, `--complexity 0`, `--record out.mp4`.

## 후처리 파이프라인 (손 전용)

1. **비율 보정** — x, z × W/H
2. **튐 제거** — 앞뒤 프레임 대비 손 크기 0.5배 이상 이탈하면 결측 처리
3. **선형 보간** — 0.75초 이하 결측 구간
4. **조건부 팔 기반 추정** — 전신 손목이 손 크기 0.5배 이상 움직였을 때만 그만큼 이동 (실험상 정지 상태에선 '직전 값 유지'가 더 정확)
5. **One-Euro 필터** — 과거 프레임만 사용 → 실시간에도 같은 처리
6. **정규화** — 손목 중점 = 원점, 손 크기 = 1

## Unity 시각화 (HandSignViewer)

Unity Hub 에서 `HandSignViewer` 폴더를 추가 → `Assets/Scenes/HandSignViewer.unity` 열고 Play.
왼쪽 = 원본(주황, 검출 안 된 손은 안 그림), 오른쪽 = 후처리(청록, 채운 손은 노랑). ← / → 클립, Space 정지.
자세한 내용은 [HandSignViewer/README.md](HandSignViewer/README.md).

## 저장소에 포함하지 않은 것

- **영상 전부** (얼굴 포함): 녹화 mp4, 실시간 세션 녹화본
- 수업 제공 Unity 프로젝트 (`AI_ML_Unity_Final`, 수정 없음)
- 다시 만들 수 있는 중간 결과: `data/handsign_processed/<인>/`, `data/handsign_dataset/*.npz`
- 보고서(PPT)와 그 생성 스크립트 · 캡처 (별도 제출)

## 한계

- 촬영자 1명, 인별 최종 시험 4클립 (1클립 ≈ 2%p). none 은 최종 시험에서 손이 잡힌 클립이 1개뿐이라 오인식률 근거가 약하다
- 너무 가까이 찍으면 Holistic 이 몸을 찾지 못해 손도 놓친다
- 한 손이 두 번 검출되면 양을 호랑이로 판정한다
- 아주 어두우면(화면 밝기 14/255) 두 손 검출 1%, 밝기 보정도 효과 없음
