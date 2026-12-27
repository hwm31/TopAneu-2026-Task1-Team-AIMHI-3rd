#!/usr/bin/env python3
"""Stage 1 — nnU-Net 3-class 검출 (5-fold 앙상블 + 미러링 TTA) -> 후보 성분.

## 3-class 인 이유 — vessel 을 빼면 무너진다

    0 background / 1 vessel / 2 aneurysm

전경비가 vessel 0.371% vs aneurysm 0.0071% = **52:1** 이라 vessel 이 인코더에게
혈관 구조를 먼저 가르치는 scaffolding 이다. 2-class(binary)로 바꾼 arm 은
val 병변 recall 이 0.9024 -> 0.2439 로 무너졌다. **vessel 채널을 빼지 마라.**

그리고 Stage 2 의 `dves` 좌표 원점이 **예측 혈관 무게중심**이라, vessel 예측이
없으면 좌표계 자체를 못 만든다. 좌표가 Stage 2 성능의 대부분이다.

## 미러링 TTA 를 켜는 이유

라벨 공간(52 위치)에 좌우 개념이 **없다** — 좌/우가 별도 클래스라 미러링이
클래스를 바꾸지 않는다. `01_stage1/predict_ensemble.sh` 와 같은 설정이다.

## 후보는 확률이 아니라 라벨 맵에서 뽑는다

`make_stage2_crops.py:202` 가 `pred == ANEURYSM` 의 연결성분을 후보로 쓴다.
학습·검증에 쓴 `index.csv` 가 그렇게 만들어졌으므로 컨테이너도 같아야 한다.
확률 임계를 따로 두는 경로(`extract_candidates.py`)는 여기서 쓰지 않는다 —
Stage 1 확률 임계 완화는 이미 무효로 판정됐다(미검출 병변 p_max 중앙값 0.0004).
"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from config import (ANEURYSM, CONNECTIVITY, MIRROR_AXES, NNUNET_CHECKPOINT,
                    NNUNET_DATASET, NNUNET_FOLDS, NNUNET_TRAINER, STAGE1_DIR,
                    USE_MIRRORING, VESSEL)


# ★ 2026-09-01 — nnU-Net 안내문 3줄 억제.
#   `nnunetv2/paths.py` 가 import 시점에 nnUNet_raw / nnUNet_preprocessed / nnUNet_results
#   환경변수를 보고 없으면 print 한다. **학습·전처리 워크플로용 변수**라 우리 추론에는 필요 없다
#   (우리는 `initialize_from_trained_model_folder` 에 경로를 직접 준다).
#   경고 자체는 무해하지만 GC 로그를 어지럽혀 진짜 문제를 가린다 → 존재하는 디렉토리로 채운다.
#   ⚠️ 이 변수들은 **경로 해석에만** 쓰이고 우리가 부르는 API 는 절대경로를 받으므로 동작이 안 바뀐다.
import os as _os
for _v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
    _os.environ.setdefault(_v, "/tmp")


def build_predictor(device="cuda", folds=None):
    """nnU-Net v2 predictor. 가중치는 /opt/ml/model/stage1_nnunet 에서 읽는다. folds: 시간 감시가 줄인 폴드(None=설정값)."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    p = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=USE_MIRRORING,
        perform_everything_on_device=True,
        device=torch.device(device),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    p.initialize_from_trained_model_folder(
        str(STAGE1_DIR / NNUNET_DATASET / NNUNET_TRAINER),
        use_folds=tuple(folds) if folds else tuple(NNUNET_FOLDS),
        checkpoint_name=NNUNET_CHECKPOINT,
    )

    # 미러링 축 제한 — **initialize 뒤에 덮어야 한다.** plans 에서 (0,1,2) 로
    # 채워지므로 그 전에 지정해도 덮어써진다.
    if USE_MIRRORING and p.allowed_mirroring_axes:
        keep = tuple(a for a in sorted(p.allowed_mirroring_axes) if a in MIRROR_AXES)   # ★ 2026-09-13: 명시 축과 교집합 (종전: 개수로 잘라 x 축 누락)
        if not keep:
            raise SystemExit(f"[stage1] 미러링 축 {MIRROR_AXES} 가 체크포인트 허용 축 {p.allowed_mirroring_axes} 와 겹치지 않는다")
        if len(keep) != len(p.allowed_mirroring_axes):
            print(f"  [stage1] 미러링 축 {p.allowed_mirroring_axes} -> {keep}  "
                  f"forward {2**len(p.allowed_mirroring_axes)}배 -> {2**len(keep)}배",
                  flush=True)
        p.allowed_mirroring_axes = keep
    return p


def predict_labels(predictor, norm_image):
    """정규화된 sitk 이미지 -> 라벨 맵 (z,y,x) uint8.

    nnU-Net 은 (c, z, y, x) float32 와 spacing 을 받는다. spacing 은 nnU-Net
    규약(z, y, x)이라 sitk 의 (x, y, z) 를 **뒤집어야 한다** — 안 뒤집으면
    비등방 입력에서 조용히 틀린 격자로 리샘플된다. 우리는 0.4 등방이라 값은
    같지만, 규약을 지켜 두지 않으면 나중에 등방이 아닌 데이터에서 터진다.
    """
    arr = sitk.GetArrayFromImage(norm_image).astype(np.float32)[None]
    sp = list(norm_image.GetSpacing())[::-1]

    seg = predictor.predict_single_npy_array(
        arr, {"spacing": sp}, None, None, False
    )
    return np.asarray(seg).astype(np.uint8)


def extract_candidates(labels):
    """라벨 맵 -> (후보 성분 리스트, 예측 혈관 마스크, dves 원점).

    dves 원점은 **예측** 혈관의 무게중심이다. GT 가 아니라서 test 에서도 만들 수
    있다. 혈관 예측이 비면 볼륨 중심으로 떨어뜨린다 —
    `make_stage2_crops.py:207-210` 과 같은 대비책이다.
    """
    pred_vessel = (labels == VESSEL).astype(np.uint8)
    cand_all = labels == ANEURYSM

    lab, n = ndimage.label(cand_all, structure=CONNECTIVITY)

    if pred_vessel.any():
        ves_c = np.array(ndimage.center_of_mass(pred_vessel))
    else:
        ves_c = np.array(labels.shape, dtype=float) / 2.0

    if n == 0:
        return [], pred_vessel, ves_c

    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    out = []
    for c in range(1, n + 1):
        comp = lab == c
        cz, cy, cx = ndimage.center_of_mass(comp)
        out.append({
            "candidate_id": c,
            "mask": comp,
            "center": (float(cz), float(cy), float(cx)),
            "voxels": int(sizes[c]),
        })
    return out, pred_vessel, ves_c
