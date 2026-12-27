#!/usr/bin/env python3
"""Stage 0 — 0.4mm isotropic 리샘플 + 모달리티별 robust z.

**`00_preprocessing/prepare_dataset_3class_robustz.py` 와 정의가 한 글자도 달라지면
안 된다.** Stage 1 이 그 분포로 학습됐고 `channel_names = noNorm` 이라 nnU-Net 이
정규화를 다시 해주지 않는다. 여기가 틀리면 조용히 성능만 떨어진다.

## 왜 평균/표준편차가 아니라 중앙값/IQR 인가

`ZScoreNormalization` 은 CTA 에서 뼈에 끌려 모달리티 대역비가 272배로 실패했다.
robust z 로 바꾼 뒤 MRA 포화율 78.88% -> 0%, 대역비 3.07배 -> 1.10배.

## 모달리티 판정은 소켓이 알려준다

GC 는 `head-ct-angiography` / `head-mr-angiography` 소켓으로 모달리티를 준다.
`detect_modality` 는 그 소켓이 없을 때(로컬 테스트)의 대비책이다 — 학습 때 쓰던
휴리스틱과 같은 정의다.
"""

import numpy as np
import SimpleITK as sitk

from config import (CTA_DETECT_HU, CTA_FOREGROUND_HU, MRA_FOREGROUND_FRACTION,
                    TARGET_SPACING)


def detect_modality(image):
    """소켓이 없을 때의 대비책. prepare_dataset_3class_robustz.py:92 와 동일."""
    f = sitk.StatisticsImageFilter()
    f.Execute(image)
    return "CTA" if f.GetMinimum() < CTA_DETECT_HU else "MRA"


def foreground_mask(arr, modality):
    """(z,y,x) bool. 영상만 사용. **모달리티마다 정의가 다르다.**"""
    if modality == "CTA":
        return arr > CTA_FOREGROUND_HU
    high = float(np.percentile(arr, 99.5))
    return arr > max(1.0, MRA_FOREGROUND_FRACTION * high)


def robust_z(arr, modality):
    """(x - median_fg) / IQR_fg. 통계는 foreground 에서만 낸다."""
    fg = foreground_mask(arr, modality)
    f = arr[fg]
    if f.size == 0:
        # 전경이 비면 통계를 못 낸다. 학습 데이터에선 안 일어났지만 컨테이너는
        # 어떤 입력이 와도 죽으면 안 되므로 항등 변환으로 떨어뜨린다.
        return arr.astype(np.float32), 0.0, 1.0
    med = float(np.median(f))
    iqr = float(np.percentile(f, 75) - np.percentile(f, 25))
    iqr = iqr if iqr > 1e-6 else 1.0
    return ((arr - med) / iqr).astype(np.float32), med, iqr


def resample(image, is_mask, spacing=TARGET_SPACING):
    """origin/direction 을 보존한 채 spacing 만 바꾼다.

    origin·direction 을 그대로 두는 것이 중요하다 — Task 2 로 되돌릴 때
    이 변환의 역이 필요하고, 여기서 격자를 재정의하면 역변환이 깨진다.
    """
    old_sp = image.GetSpacing()
    old_sz = image.GetSize()
    new_sz = [int(round(old_sz[i] * old_sp[i] / spacing[i])) for i in range(3)]

    r = sitk.ResampleImageFilter()
    r.SetOutputSpacing(spacing)
    r.SetSize(new_sz)
    r.SetOutputDirection(image.GetDirection())
    r.SetOutputOrigin(image.GetOrigin())
    r.SetTransform(sitk.Transform())
    r.SetDefaultPixelValue(0)
    r.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkBSpline)
    return r.Execute(image)


def preprocess(image, modality=None):
    """원본 sitk 이미지 -> (정규화된 sitk 이미지, arr(z,y,x), 통계).

    순서가 중요하다: **리샘플 먼저, robust z 나중.** 학습 때가 그 순서였다
    (`prepare_dataset_3class_robustz.py:211` 리샘플 -> `:215` robust z).
    바꾸면 전경 마스크가 보간 전후로 달라져 통계가 미세하게 어긋난다.
    """
    if modality is None:
        modality = detect_modality(image)

    img_r = resample(image, is_mask=False)
    arr = sitk.GetArrayFromImage(img_r)
    norm, med, iqr = robust_z(arr, modality)

    out = sitk.GetImageFromArray(norm)
    out.CopyInformation(img_r)
    return out, norm, {"modality": modality, "median_fg": med, "iqr_fg": iqr}
