"""★ 추론에 필요한 patch 유틸만 발췌 — 학습 의존(preprocess_dataset·data) 제거.
   원본: common/stage3_candidates.py (verify_sync.sh 로 드리프트 확인)
   ⚠️ tile_centers·_crop·PATCH 는 **학습과 반드시 같아야** 한다. 바꾸면 조용히 틀린다."""
import numpy as np
from scipy import ndimage

PATCH = (64, 64, 64)
MIN_ANEUR_VOX = 10   # recenter mode: patch is POSITIVE iff it contains >= this many aneurysm voxels

def _crop(vol, center_zyx, patch):
    """Center-crop `patch` around center (zyx), zero-padding out-of-bounds."""
    out = np.zeros(patch, dtype=vol.dtype)
    src, dst = [], []
    for a in range(3):
        c = int(round(center_zyx[a])); lo = c - patch[a] // 2; hi = lo + patch[a]
        lo_c, hi_c = max(0, lo), min(vol.shape[a], hi)
        if lo_c >= hi_c:
            return out
        src.append(slice(lo_c, hi_c)); dst.append(slice(lo_c - lo, lo_c - lo + (hi_c - lo_c)))
    out[tuple(dst)] = vol[tuple(src)]
    return out


MIN_ANEUR_VOX = 10   # recenter mode: patch is POSITIVE iff it contains >= this many aneurysm voxels
                     # (containment-based label -> no empty positives, unlike location-based).

def tile_centers(terr, patch):
    """Patch centres covering a territory. Single centroid if it fits the patch; otherwise TILE along
    the longest (relative to patch) axis with 50% overlap, tracking the territory's local centroid in
    the other two axes so the box follows the (curved) vessel. Fixes the 10% clip where a long trunk's
    centroid sat >30mm from the aneurysm at its end."""
    idx = np.argwhere(terr)
    if len(idx) == 0:
        return []
    lo, hi = idx.min(0), idx.max(0) + 1
    over = (hi - lo) / np.array(patch)
    # ★ 2026-09-22 — 무게중심을 볼륨 전체(center_of_mass) 대신 territory 복셀 좌표로 구한다(T4 시간).
    #   좌표가 정수라 합은 int64 로 정확하고, scipy 도 정수값 float64 합(2^53 미만 → 정확) ÷ 개수라
    #   **비트 단위로 같은 값**이다. 타일마다 볼륨 크기 배열을 새로 만들던 것도 없앴다.
    if (over <= 1).all():
        return [idx.sum(0) / len(idx)]
    ax = int(np.argmax(over)); p = patch[ax]; stride = max(1, p // 2)
    centers, pos = [], int(lo[ax])
    while True:
        c0, c1 = pos, min(pos + p, int(hi[ax]))
        sel = idx[(idx[:, ax] >= c0) & (idx[:, ax] < c1)]
        if len(sel) > 0:
            ctr = sel.sum(0) / len(sel); ctr[ax] = pos + p / 2.0
            centers.append(ctr)
        if c1 >= int(hi[ax]):
            break
        pos += stride
    return centers
