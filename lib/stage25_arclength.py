"""P4: centerline 호길이(geodesic arc-length) 기반 COARSE 위치 세분할.

문제: 50개 위치 중 10개는 "같은 혈관의 서로 다른 구간"이라 혈관 라벨만으로는 나뉘지 않아
      **부모혈관 전체로 근사(COARSE)** 되어 있다. 이것이 오배정의 주 원인
      (C6-nonOA↔C7-nonBranch, A1↔A2, A3↔distal-ACA).

해부학적 경계는 **분지점**이다:
  ICA C6 | C7          <- Pcom 기시부           (C7 = Pcom 기시 ~ ICA terminus)
  ACA A1 | A2          <- Acom 접합             (A1 = ICA terminus ~ Acom)
  A3 | distal ACA      <- 신뢰할 랜드마크 없음 → 근위단 기준 호길이 50% (약한 규칙, 플래그)

방법: 부모혈관 **내부만 이동하는** geodesic 거리장(MCP_Geometric)을 기준단(terminus 쪽)에서 계산하고,
      분지점 접촉부에서의 값을 임계로 삼아 두 구간으로 자른다. 직선거리가 아닌 호길이라야
      "Acom 은 두 A1 사이의 짧은 다리" 같은 구조에서 올바르다(S25.geodesic_from 의 주석과 동일 논리).

반환: {loc_id: bool mask} — 만들 수 있는 COARSE 위치만. 랜드마크 부재 시 그 쌍은 생략(기존 동작 유지).
"""
import os as _os, sys as _sys                    # 계층화 후 import 경로 보정
_R = _os.path.dirname(_os.path.abspath(__file__))   # ★ 자립
_sys.path.insert(0, _R)
import numpy as np
from scipy import ndimage
import stage25_locations as S25

# 부모혈관 -> (근위 구간 loc, 원위 구간 loc, 경계 랜드마크 혈관, 기준단(원위) 혈관)
# 라벨: S25 상수 사용. 기준단에서의 geodesic 거리 <= 랜드마크 값  =>  원위 구간.
SPLITS = [
    # ICA C6-nonOA(26/27) | C7-nonBranch(32/33), 경계 = Pcom 기시, 원위단 = ICA terminus(M1/A1A2)
    # Pcom 이 없거나(형성부전 흔함) 라벨에 안 잡히면 AChA 기시부로 대체 — AChA 는 Pcom 바로 원위에서 분지.
    dict(parent=S25.R_ICA67, prox=26, dist=32, landmark=[S25.R_PCOM], landmark_alt=[S25.R_ACHA],
         distal_end=[S25.R_M1, S25.R_A1A2], weak=False),
    dict(parent=S25.L_ICA67, prox=27, dist=33, landmark=[S25.L_PCOM], landmark_alt=[S25.L_ACHA],
         distal_end=[S25.L_M1, S25.L_A1A2], weak=False),
    # ACA A1(37/38) | A2(39/40), 경계 = Acom, 근위단 = ICA terminus  (여기선 '원위단' 자리에 ICA 를 넣고
    # 부호를 뒤집어 쓰기보다, 기준단을 ICA 로 두고 landmark 이하 = A1(근위) 로 처리)
    dict(parent=S25.R_A1A2, prox=39, dist=37, landmark=[S25.ACOM], distal_end=[S25.R_ICA67], weak=False),
    dict(parent=S25.L_A1A2, prox=40, dist=38, landmark=[S25.ACOM], distal_end=[S25.L_ICA67], weak=False),
    # A3(41/42) | distal ACA(43/44): 랜드마크 없음 -> 근위(A1A2 접촉)에서 호길이 50%
    dict(parent=S25.R_A3, prox=41, dist=43, landmark=None, distal_end=[S25.R_A1A2], weak=True),
    dict(parent=S25.L_A3, prox=42, dist=44, landmark=None, distal_end=[S25.L_A1A2], weak=True),
]


def _contact(mask_a, ves, labels, sp, band_mm=2.0):
    """mask_a 중 labels 혈관에 band_mm 이내로 붙어 있는 부분(=분지 접촉부)."""
    B = np.isin(ves, labels)
    if not B.any():
        return None
    d = ndimage.distance_transform_edt(~B, sampling=sp)
    seed = mask_a & (d <= band_mm)
    return seed if seed.any() else None


def _geodesic(parent, seed, sp):
    """parent 내부만 이동하는 seed 로부터의 호길이. 미도달은 inf."""
    from skimage.graph import MCP_Geometric
    starts = np.argwhere(seed & parent)
    if len(starts) == 0:
        return None
    costs = np.where(parent, 1.0, np.inf)
    d, _ = MCP_Geometric(costs, sampling=sp).find_costs(starts)
    return np.asarray(d)


def build(ves, spacing_xyz, band_mm=2.0):
    """COARSE 위치의 세분할 마스크 {loc_id: bool ndarray} + 진단 dict 반환."""
    spz = tuple(np.asarray(spacing_xyz)[::-1])        # 배열 축 (z,y,x)
    out, info = {}, []
    for s in SPLITS:
        parent = ves == s["parent"]
        if parent.sum() < 20:
            continue
        end = _contact(parent, ves, s["distal_end"], spz, band_mm)
        if end is None:
            continue
        d = _geodesic(parent, end, spz)
        if d is None:
            continue
        finite = np.isfinite(d) & parent
        if finite.sum() < 20:
            continue
        if s["landmark"] is not None:
            lm = _contact(parent, ves, s["landmark"], spz, band_mm)
            used_alt = False
            if lm is None and s.get("landmark_alt"):
                lm = _contact(parent, ves, s["landmark_alt"], spz, band_mm)
                used_alt = lm is not None
            if lm is None:                       # 1차·대체 랜드마크 모두 없음 -> 세분할 포기(기존 COARSE 유지)
                info.append(dict(parent=int(s["parent"]), split=False, reason="landmark 없음"))
                continue
            vals = d[lm & finite]
            if not len(vals) or not np.isfinite(vals).any():
                info.append(dict(parent=int(s["parent"]), split=False, reason="랜드마크 미도달"))
                continue
            thr = float(np.median(vals[np.isfinite(vals)]))
        else:                                     # 약한 규칙: 호길이 50%
            thr = float(np.percentile(d[finite], 50))
        near = finite & (d <= thr)                # 기준단(distal_end) 쪽 구간
        far = finite & (d > thr)
        if near.sum() < 10 or far.sum() < 10:
            info.append(dict(parent=int(s["parent"]), split=False, reason="한쪽 구간이 너무 작음"))
            continue
        out[s["dist"]] = near                     # dist = 기준단 쪽 loc
        out[s["prox"]] = far
        info.append(dict(parent=int(s["parent"]), split=True, weak=s["weak"],
                         alt_landmark=bool(locals().get("used_alt", False)), thr_mm=thr,
                         near_vox=int(near.sum()), far_vox=int(far.sum()),
                         arc_mm=float(np.nanmax(np.where(finite, d, np.nan)))))
    return out, info


def dist_to_sub(comp, submask, spz):
    """동맥류 성분에서 세분할 구간까지 최소 거리(mm)."""
    idx = np.argwhere(submask)
    if len(idx) == 0:
        return 1e9
    ac = np.asarray(ndimage.center_of_mass(comp))
    return float(np.min(np.linalg.norm((idx - ac) * np.asarray(spz), axis=1)))
