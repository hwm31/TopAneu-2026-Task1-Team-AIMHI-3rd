"""★ §M-65 — **territory 규칙 zero-base 재작성 (v3)**.

왜 (§M-59 · §M-61):
  현행 v2 규칙은 «부풀린 A ∩ 부풀린 B» 식이라 세 가지 고질이 있다.
    ① **빈다.** 분지 혈관이 없으면 교집합이 비고 → 그 위치는 후보가 **하나도 안 생긴다**.
       실측: 47/48 M1 early bifurcation 이 **80% 케이스에서 후보 0**.
       relax 폴백은 «혈관 통째» 라서 이번엔 **여러 위치가 같은 마스크**가 된다.
    ② **축퇴.** 37≡39(A1≡A2) · 41≡43(A3≡distal) 이 **100% 케이스에서 바이트 동일**.
       규칙이 글자 그대로 같기 때문이다(`trunk[A1A2]` 두 번).
    ③ **빗나간다.** ① 적중률(동맥류가 자기 구역 안) 전체 **51%**,
       C7-terminus 는 **0%**(0/2, 0/2), Acom 44%.

v3 의 설계 원칙 (넷)
  1. **절대 비지 않는다.** 부모 혈관만 있으면 반드시 비지 않는 마스크를 낸다.
     폴백 사슬: 정확한 분지 규칙 → 호길이 밴드(데이터로 보정) → 부모 구간 → 부모 혈관.
  2. **형제끼리 분할한다.** 한 부모 안의 형제 위치들은 부모를 **나눠 갖는다**(겹쳐도 부분만).
     같은 마스크가 두 번 나오지 않는다 = 축퇴가 원리적으로 사라진다.
  3. **분지 구역은 «측지 공» 이다.** `dilate(A) ∩ dilate(B)` 대신
     «부모 혈관 위에서, 분지로부터 나무를 따라 r mm 이내» 로 정의한다.
     교집합 렌즈가 아니라 **띠**라서 얇아지거나 비지 않는다.
  4. **호길이는 해부학적 앵커에서 잰다.** 예: ICA-C6-C7 의 0 = ICA-C1-C5 쪽 끝.
     분지가 없어 위치를 모르면 **분지가 있는 케이스에서 잰 중앙 호길이 분율**을 쓴다
     (dev 에서만 보정 — `calibrate_territory_v3.py`).

⚠️ 이 모듈은 **기본으로 쓰이지 않는다.** `eval_territory_v3.py` 로 v2 와 붙여서
   ① 적중률이 실제로 오를 때만 채택한다. 지금까지 «좋아 보이는» 규칙 변경이
   두 번 기각됐다(§M-61 ACA 분할 · M1 폴백).
"""
import os
import json
import numpy as np
from scipy import ndimage

import config as C
from stage25_locations import geodesic_from

# ─────────────────────────────── 혈관 라벨 (vessel_mapping.json)
BA = 1
R_P1P2, L_P1P2 = 2, 3
R_ICA67, L_ICA67 = 4, 6
R_M1, L_M1 = 5, 7
R_PCOM, L_PCOM = 8, 9
ACOM = 10
R_A1A2, L_A1A2 = 11, 12
R_A3, L_A3 = 13, 14
TH_A2, TH_A3 = 15, 16
R_M2, L_M2 = 17, 19
R_M3, L_M3 = 18, 20
R_P3P4, L_P3P4 = 21, 22
R_VA, L_VA = 23, 24
R_SCA, L_SCA = 25, 26
R_AICA, L_AICA = 27, 28
R_PICA, L_PICA = 29, 30
R_ACHA, L_ACHA = 31, 32
R_OA, L_OA = 33, 34
R_ICA15, L_ICA15 = 35, 36

# ─────────────────────────────── 기본 반경 (mm)
#   분지 기시부 동맥류는 임상적으로 기시부 ~5mm 안에 있다. eval 하네스가 쓸어서 확인한다.
R_JUNC = 5.0          # 분지 기시부 구역
R_TERM = 6.0          # 종말 분기(ICA terminus · BA tip) — 꼭짓점이라 조금 넓게
R_ACOM = 6.0          # Acom complex — A1/A2 기시부를 함께 포함하는 것이 관례
M1_EARLY_MM = 12.0    # M1 조기분기 기준 (S25-(w) 에서 dev 74건으로 확정, acc 0.905)

# ─────────────────────────────── 보정값 (분지가 없을 때 쓰는 호길이 분율)
#   calibrate_territory_v3.py 가 dev 에서 측정해 덮어쓴다. 아래는 해부학 문헌 기반 초기값.
DEFAULT_CAL = {
    "oa_frac": 0.20,      # ICA-C6-C7 호길이 중 OA 기시부 위치 (근위쪽)
    "pcom_frac": 0.55,    # Pcom 기시부 = C6/C7 경계
    "acha_frac": 0.72,    # AChA 기시부 (Pcom 보다 원위)
    "acom_frac": 0.32,    # A1A2 호길이 중 Acom 부착 위치 = A1/A2 경계
    "a3_frac": 0.50,      # A3 / distal-ACA 경계
    "aica_frac": 0.35,    # BA 호길이 중 AICA 기시부
    "sca_frac": 0.85,     # BA 호길이 중 SCA 기시부 (BA tip 바로 아래)
    "pica_frac": 0.70,    # VA 호길이 중 PICA 기시부
}
_CAL_PATH = os.path.join(C.WORK_DIR, "results", "stage25", "terr_v3_calib.json")


def load_cal(path=None):
    p = path or _CAL_PATH
    cal = dict(DEFAULT_CAL)
    if os.path.exists(p):
        try:
            cal.update({k: float(v) for k, v in json.load(open(p)).get("frac", {}).items()})
        except Exception:
            pass
    return cal


# ─────────────────────────────── 원시 연산
def _samp(spacing_xyz):
    return tuple(np.asarray(spacing_xyz, float)[::-1])       # 배열은 (z,y,x)


def _arc(ves, tree, samp, vessel, prox):
    """혈관 `vessel` 위의 호길이 (근위 앵커 `prox` 로부터 나무를 따라).

    반환 (g, m, lo, hi) — g=거리장 · m=혈관마스크 · lo/hi=혈관 안 거리 최소·최대.
    앵커가 없으면 혈관 자체의 «가장 먼 두 점» 중 하나를 기준으로 쓴다(방향은 임의).
    """
    m = np.isin(ves, vessel if isinstance(vessel, (list, tuple)) else [vessel])
    if not m.any():
        return None, m, 0.0, 0.0
    seed = np.isin(ves, prox) if prox else np.zeros_like(m)
    g = geodesic_from(seed, tree, samp) if seed.any() else None
    if g is None:
        st = np.zeros_like(m); st[tuple(np.argwhere(m)[0])] = True
        g0 = geodesic_from(st, m, samp)
        if g0 is None:
            return None, m, 0.0, 0.0
        gv = np.where(np.isfinite(g0) & m, g0, -1.0)
        far = np.unravel_index(int(np.argmax(gv)), gv.shape)
        st2 = np.zeros_like(m); st2[far] = True
        g = geodesic_from(st2, m, samp)
        if g is None:
            return None, m, 0.0, 0.0
    v = g[m]; v = v[np.isfinite(v)]
    if v.size == 0:
        return None, m, 0.0, 0.0
    return g, m, float(v.min()), float(v.max())


def _band(g, m, lo, hi, f0, f1):
    """혈관 안에서 호길이 분율 [f0, f1] 구간."""
    if g is None:
        return np.zeros_like(m)
    a = lo + (hi - lo) * float(f0)
    b = lo + (hi - lo) * float(f1)
    return m & np.isfinite(g) & (g >= a) & (g <= b)


# ★ 2026-09-22 — 분지 띠·Voronoi 는 분지에서 최대 max(R_TERM, R_JUNC)=6 mm 안의 거리만 쓴다.
#   측지 탐색을 _GEO_CAP 에서 멈춰도 결과가 **바이트 단위로 같다**(test83 83례 전수 대조). 최중량 례 geodesic 187 s 중 대부분이 여기.
_GEO_CAP = 7.0


def _cap_roi(parent_m, samp):
    """부모 혈관 bbox 를 _GEO_CAP mm(+1 복셀) 만큼 넓힌 (lo, hi). 상한 이하 경로는 이 안에 있다."""
    idx = np.argwhere(parent_m)
    pad = np.ceil(_GEO_CAP / np.asarray(samp, float)).astype(int) + 1
    return idx.min(0) - pad, idx.max(0) + 1 + pad


def _junc(ves, tree, samp, parent_m, branch, r_mm):
    """부모 혈관 위에서 **분지로부터 나무를 따라 r mm 이내** 인 띠. 분지가 없으면 None."""
    br = np.isin(ves, branch if isinstance(branch, (list, tuple)) else [branch])
    if not br.any() or not parent_m.any():
        return None
    _cap = float(r_mm) <= _GEO_CAP
    g = geodesic_from(br, tree, samp, max_cost=(_GEO_CAP if _cap else None),
                      roi=(_cap_roi(parent_m, samp) if _cap else None))
    if g is None:
        return None
    z = parent_m & np.isfinite(g) & (g <= float(r_mm))
    return z if z.sum() >= 5 else None


def _junc_field(ves, tree, samp, parent_m, branch, cc=None):
    """부모 혈관 복셀마다 **분지까지의 측지거리(mm)**. 분지가 없으면 None.

    `_junc` 은 이 거리장을 `<= r_mm` 으로 잘라 «띠» 를 만든다. Voronoi 모드는
    자르지 않고 **형제끼리 argmin 으로 겨루게** 하려고 원장을 그대로 쓴다.
    """
    br = np.isin(ves, branch if isinstance(branch, (list, tuple)) else [branch])
    if not br.any() or not parent_m.any():
        return None
    # ★ 2026-09-22 — cc(나무의 26-연결 성분 라벨)를 주면 _GEO_CAP 에서 멈춘다. Voronoi 는 dmin ≤ 6 mm 만 쓰므로
    #   값은 같고, «부모에 닿을 수 있는가»(옛 반환 None 여부)는 성분 라벨로 정확히 판정한다.
    g = geodesic_from(br, tree, samp, max_cost=(_GEO_CAP if cc is not None else None),
                      roi=(_cap_roi(parent_m, samp) if cc is not None else None))
    if g is None:
        return None
    d = np.full(parent_m.shape, np.inf, np.float32)
    ok = parent_m & np.isfinite(g)
    d[ok] = g[ok]
    if np.isfinite(d).any():
        return d
    if cc is not None:
        _cs = np.unique(cc[br & tree]); _cs = _cs[_cs > 0]
        if _cs.size and np.isin(cc[parent_m & tree], _cs).any():
            return d          # 옛 코드라면 «상한 밖 유한값» — Voronoi 에선 이긴 적 없는 살아 있는 형제
    return None


def _voronoi_split(parent_m, fields, r_max):
    """부모 혈관을 **가장 가까운 분지**에 배정한다 (혈관 위 1D Voronoi).

    ★ 왜 — 현행은 우선순위 «감산» 이다:
          zt(terminus, 6mm) 를 먼저 떼고 → zac = zac & ~zt → zpc = zpc & ~zt & ~zac
       ICA C7 에서 AChA 기시부와 terminus 사이가 해부학적으로 ~5mm 라
       6mm 공이 AChA 를 통째로 삼킨다. B-11 실측이 정확히 그 방향이다:
          L30·L31(AChA) → L34·L35(terminus)  23/24 · 15/16   도달률 0.000
          L28·L29(Pcom) → L34·L35            7/12 · 14/16    도달률 0.000
       Voronoi 는 «누가 먼저냐» 가 아니라 «누가 더 가까우냐» 로 가르므로
       형제가 서로를 삼키지 못한다. 비지 않고 겹치지 않는다(v3 설계원칙 2번의 원래 의도).

    fields: [(loc, 거리장 또는 None), ...]  · r_max: 이 거리를 넘으면 아무에게도 안 준다
    """
    live = [(l, d) for l, d in fields if d is not None]
    if not live:
        return {}
    st = np.stack([d for _, d in live])                 # (K, ...) mm
    best = np.argmin(st, axis=0)
    dmin = np.take_along_axis(st, best[None], 0)[0]
    keep = parent_m & np.isfinite(dmin) & (dmin <= float(r_max))
    return {l: (keep & (best == k)) for k, (l, _) in enumerate(live)}


def _junc_or_band(ves, tree, samp, parent_m, branch, r_mm, g, lo, hi, frac, half_mm):
    """분지 기시부 구역 — 분지가 있으면 측지 띠, 없으면 **보정 호길이 분율** 근처 띠.

    ★ 이것이 v2 와의 가장 큰 차이다. v2 는 분지가 없으면 «혈관 통째» 로 폴백해
      여러 위치가 같은 마스크를 받았다(Pcom 존재율 53% · AChA 61~68%).
    """
    z = _junc(ves, tree, samp, parent_m, branch, r_mm)
    if z is not None:
        return z, True
    if g is None or hi <= lo:
        return parent_m.copy(), False
    c = lo + (hi - lo) * float(frac)
    z = parent_m & np.isfinite(g) & (np.abs(g - c) <= float(half_mm))
    if z.sum() < 5:                      # 그래도 얇으면 분율 밴드로
        w = max(0.06, half_mm / max(hi - lo, 1e-3))
        z = _band(g, parent_m, lo, hi, max(0.0, frac - w), min(1.0, frac + w))
    return (z if z.sum() >= 5 else parent_m.copy()), False


def _grow(mask, mm, spacing_xyz):
    if not mm or not mask.any():
        return mask
    it = max(1, int(round(float(mm) / float(np.min(spacing_xyz)))))
    return ndimage.binary_dilation(mask, iterations=it)


# ─────────────────────────────── 본체
# ★ 해부 «가족» — territories_v3 를 부분만 돌릴 때 쓴다 (§M-129 추론 시간).
#   territory 는 전부 자기 부모 혈관 마스크의 **부분집합**이다. 따라서 어떤 가족의
#   혈관이 모두 후보에서 GATE_MM 밖이면 그 가족 territory 도 전부 밖이다 —
#   **건너뛰어도 게이트 결과가 정확히 같다.**
FAMILY_VESSELS = {
    "post": {BA, R_P1P2, L_P1P2, R_P3P4, L_P3P4, R_VA, L_VA,
             R_SCA, L_SCA, R_AICA, L_AICA, R_PICA, L_PICA},
    "ica":  {R_ICA67, L_ICA67, R_ICA15, L_ICA15, R_OA, L_OA,
             R_PCOM, L_PCOM, R_ACHA, L_ACHA},
    "aca":  {ACOM, R_A1A2, L_A1A2, R_A3, L_A3},
    "mca":  {R_M1, L_M1, R_M2, L_M2, R_M3, L_M3},
}


def territories_v3(ves, spacing_xyz, cal=None, r_junc=R_JUNC, r_term=R_TERM,
                   m1_mm=M1_EARLY_MM, grow_mm=0.0, sibling=None, sink=None, fams=None):
    # sibling: None|"subtract"(구 동작) | "voronoi"(★2026-09-02 채택 기본, 축 T · T2-a)
    #   환경변수 TOPANEU_SIBLING 로 바꿀 수 있다.
    #   제출 컨테이너와 rr_geom 이 이 함수를 공유하므로 **두 사본을 항상 같이** 고칠 것.
    """한 케이스의 **52 위치 territory 를 한 번에** 만든다 → {loc: bool mask}.

    한 번에 만드는 이유: 호길이(geodesic)는 혈관당 한 번만 계산하면 되는데
    위치별로 부르면 52번 계산한다(v2 의 실측 병목).
    """
    ves = np.asarray(ves)
    # ★ 2026-09-02 채택 — 기본을 **voronoi** 로 바꾼다 (§M-137).
    #   test83 실전: 감산 0.4161 → Voronoi 0.4236 (52-avg +0.0052, CI[-0.0033,+0.0173]).
    #   CI 는 0 을 포함하지만 3전 중 유일하게 양의 방향이고 적중이 54→55 로 늘었다.
    #   되돌리려면 TOPANEU_SIBLING=subtract.
    sibling = sibling or os.environ.get("TOPANEU_SIBLING", "voronoi")
    cal = cal or load_cal()
    # ★★ 2026-09-01 — **혈관 bounding box 로 잘라서 계산한다.**
    #   territory 는 전부 혈관 위에 정의되므로(부모 혈관 마스크의 부분집합) 자르는 것이
    #   **근사가 아니라 항등**이다. 전처리 격자 62.8M 복셀에서 혈관 bbox 는 ~38% 라
    #   거리변환·밴드·팽창 등 모든 배열 연산이 그만큼 싸진다.
    #   (측지거리는 이미 geodesic_from 안에서 자르고 있었지만 나머지가 전체 볼륨이었다.)
    #   ⚠️ grow_mm>0 이면 팽창이 bbox 를 넘을 수 있어 그만큼 여유를 둔다.
    _full = ves.shape
    _idx = np.argwhere(ves > 0)
    if _idx.size:
        _pad = int(np.ceil(float(grow_mm) / max(1e-6, min(np.asarray(spacing_xyz, float))))) + 2
        _lo = np.maximum(_idx.min(0) - _pad, 0)
        _hi = np.minimum(_idx.max(0) + 1 + _pad, np.array(_full))
        _sl = tuple(slice(int(a), int(b)) for a, b in zip(_lo, _hi))
        ves = ves[_sl]
    else:
        _sl = tuple(slice(0, n) for n in _full)
    tree = ves > 0
    samp = _samp(spacing_xyz)
    T = {}

    def put(loc, m):
        """★ `sink` 를 주면 마스크를 **쌓지 않고 흘려보낸다** (§M-126 CPU RAM).

        전처리 격자 62.8M 복셀에서 bool 마스크 하나가 0.06 GiB, 48개면 2.8 GiB 다.
        게이트는 위치별 «최소 거리» 하나만 필요하므로 마스크를 붙들 이유가 없다.
        기본(sink=None)은 기존과 완전히 같다 — 딕셔너리로 모아 반환한다.
        """
        if m is None:
            return
        m = np.asarray(m, bool)
        if int(m.sum()) < 1:
            return
        # ★ 자른 좌표계 그대로 담는다 — 아래에서 `T.get(...)` 으로 되읽는 코드가 있다.
        #   원래 크기로 되돌리는 것은 **함수 끝에서 한 번만** 한다.
        T[loc] = m

    _skip_post = fams is not None and "post" not in fams
    if not _skip_post:
        # ══════════════════════ 후방순환 ══════════════════════
        for side, VA, PICA, AICA, SCA, P1, P3, l_vat, l_pict, l_vapic, l_aicat, l_baaic, \
                l_scat, l_basca, l_p1p2, l_p3p4 in (
                ("R", R_VA, R_PICA, R_AICA, R_SCA, R_P1P2, R_P3P4, 1, 3, 5, 9, 11, 13, 15, 18, 20),
                ("L", L_VA, L_PICA, L_AICA, L_SCA, L_P1P2, L_P3P4, 2, 4, 6, 10, 12, 14, 16, 19, 21)):
            gv, mva, lo, hi = _arc(ves, tree, samp, VA, [])          # VA 는 뿌리 — 자기 축
            if mva.any():
                zp, _ = _junc_or_band(ves, tree, samp, mva, PICA, r_junc, gv, lo, hi,
                                      cal["pica_frac"], r_junc)
                put(l_vapic, zp)                                     # 1.3 VA-PICA junction
                put(l_vat, mva & ~zp if (mva & ~zp).sum() >= 5 else mva)   # 1.1 VA trunk
            mp = ves == PICA
            if mp.any():
                zp = T.get(l_vapic)
                put(l_pict, mp & ~_grow(zp, 1.0, spacing_xyz) if zp is not None else mp)  # 1.2
            # P1P2 / P3P4 는 라벨이 곧 구간이다
            put(l_p1p2, ves == P1)
            put(l_p3p4, ves == P3)

        # ── BA 계열: 1.4 trunk · 1.5 VA-BA · 1.7 BA-AICA · 1.9 BA-SCA · 1.10 tip
        gb, mba, blo, bhi = _arc(ves, tree, samp, BA, [R_VA, L_VA])
        if mba.any():
            used = np.zeros_like(mba)
            zvb = _junc(ves, tree, samp, mba, [R_VA, L_VA], r_junc)
            if zvb is None:
                zvb = _band(gb, mba, blo, bhi, 0.0, 0.12)
            put(8, zvb); used |= zvb                                  # 1.5 VA-BA junction
            ztip = _junc(ves, tree, samp, mba, [R_P1P2, L_P1P2], r_term)
            if ztip is None:
                ztip = _band(gb, mba, blo, bhi, 0.92, 1.0)
            put(17, ztip); used |= ztip                               # 1.10 BA tip
            for br, l_j, l_t, frac in ((R_AICA, 11, 9, cal["aica_frac"]),
                                       (L_AICA, 12, 10, cal["aica_frac"]),
                                       (R_SCA, 15, 13, cal["sca_frac"]),
                                       (L_SCA, 16, 14, cal["sca_frac"])):
                z, exact = _junc_or_band(ves, tree, samp, mba, br, r_junc, gb, blo, bhi, frac, r_junc)
                z = z & ~ztip                                         # tip 과 겹치면 tip 이 우선
                put(l_j, z); used |= z
                mb = ves == br
                if mb.any():                                          # 1.6/1.8 분지 trunk
                    put(l_t, mb & ~_grow(z, 1.0, spacing_xyz) if z.any() else mb)
            rest = mba & ~used
            put(7, rest if rest.sum() >= 5 else mba)                  # 1.4 BA trunk

        # ★ 앞 블록의 측지 배열 반납 (float32 0.23 GiB/개) — §M-126 CPU RAM
        gv = None
        mva = None
        gb = None
        mba = None

    _skip_ica = fams is not None and "ica" not in fams
    _cc = None                                   # ★ 나무 26-연결 성분 (Voronoi 도달성 판정용, 필요할 때 한 번)
    if not _skip_ica:
        # ══════════════════════ ICA ══════════════════════
        for side, ICA67, ICA15, OA, PCOM, ACHA, M1, A1A2, \
                l_infra, l_oa, l_c6, l_pcom, l_acha, l_c7, l_term in (
                ("R", R_ICA67, R_ICA15, R_OA, R_PCOM, R_ACHA, R_M1, R_A1A2, 22, 24, 26, 28, 30, 32, 34),
                ("L", L_ICA67, L_ICA15, L_OA, L_PCOM, L_ACHA, L_M1, L_A1A2, 23, 25, 27, 29, 31, 33, 35)):
            put(l_infra, ves == ICA15)                                # 3.1 infraclinoid C1-C5
            gi, mi, ilo, ihi = _arc(ves, tree, samp, ICA67, [ICA15])
            if not mi.any():
                continue
            # 종말부 3.7 — ICA 가 M1/A1 로 갈라지는 꼭짓점
            zt = _junc(ves, tree, samp, mi, [M1, A1A2], r_term)
            if zt is None:
                zt = _band(gi, mi, ilo, ihi, 0.90, 1.0)
            # 분지 기시부 3개
            zoa, _ = _junc_or_band(ves, tree, samp, mi, OA, r_junc, gi, ilo, ihi,
                                   cal["oa_frac"], r_junc)
            zpc, _ = _junc_or_band(ves, tree, samp, mi, PCOM, r_junc, gi, ilo, ihi,
                                   cal["pcom_frac"], r_junc)
            zac, _ = _junc_or_band(ves, tree, samp, mi, ACHA, r_junc, gi, ilo, ihi,
                                   cal["acha_frac"], r_junc)
            if sibling == "voronoi":
                # ★ 축 T · T2-a — 감산 대신 **혈관 위 1D Voronoi** 로 형제를 가른다.
                #   분지가 하나라도 없으면 그 형제는 여기서 빠지고, 아래 폴백이 감산본을 쓴다.
                if _cc is None:
                    _cc = ndimage.label(tree, structure=np.ones((3, 3, 3), bool))[0]
                _fields = [(l_term, _junc_field(ves, tree, samp, mi, [M1, A1A2], cc=_cc)),
                           (l_acha, _junc_field(ves, tree, samp, mi, ACHA, cc=_cc)),
                           (l_pcom, _junc_field(ves, tree, samp, mi, PCOM, cc=_cc)),
                           (l_oa,   _junc_field(ves, tree, samp, mi, OA, cc=_cc))]
                _vor = _voronoi_split(mi, _fields, max(r_term, r_junc))
                if len(_vor) >= 2:
                    zt = _vor.get(l_term, zt) if _vor.get(l_term) is not None else zt
                    for _l, _z in _vor.items():
                        put(_l, _z)
                    # Voronoi 가 못 준 형제(분지 부재)는 감산본 폴백으로 채운다
                    for _l, _z in ((l_acha, zac), (l_pcom, zpc), (l_oa, zoa)):
                        if _l not in _vor:
                            put(_l, _z & ~zt)
                else:
                    zac = zac & ~zt; zpc = zpc & ~zt & ~zac; zoa = zoa & ~zt & ~zac & ~zpc
                    put(l_term, zt); put(l_acha, zac); put(l_pcom, zpc); put(l_oa, zoa)
            else:
                # ★ 우선순위로 **겹침을 제거**한다: terminus > AChA > Pcom > OA
                #   (원위일수록 좁고 특이하다. 겹쳐 두면 형제가 같은 복셀을 갖고 축퇴가 다시 생긴다.)
                zac = zac & ~zt
                zpc = zpc & ~zt & ~zac
                zoa = zoa & ~zt & ~zac & ~zpc
                put(l_term, zt); put(l_acha, zac); put(l_pcom, zpc); put(l_oa, zoa)
            # C6/C7 경계 = Pcom 기시부. 남은 부분을 근위(3.3 C6-nonOA)/원위(3.6 C7-nonBranch)로 나눈다.
            if zpc.any() and gi is not None:
                gp = gi[zpc]; gp = gp[np.isfinite(gp)]
                cut = float(np.median(gp)) if gp.size else (ilo + (ihi - ilo) * cal["pcom_frac"])
            else:
                cut = ilo + (ihi - ilo) * cal["pcom_frac"]
            rest = mi & ~zt & ~zac & ~zpc & ~zoa
            c6 = rest & np.isfinite(gi) & (gi <= cut) if gi is not None else rest
            c7 = rest & ~c6
            put(l_c6, c6 if c6.sum() >= 5 else rest)                  # 3.3 C6-nonOA
            put(l_c7, c7 if c7.sum() >= 5 else rest)                  # 3.6 C7-nonBranch

        # ★ 앞 블록의 측지 배열 반납 (float32 0.23 GiB/개) — §M-126 CPU RAM
        gi = None
        mi = None

    _skip_aca = fams is not None and "aca" not in fams
    if not _skip_aca:
        # ══════════════════════ ACA ══════════════════════
        #  4.1 Acom complex · 4.2 A1 · 4.3 A2 · 4.4 A3 · 4.5 distal
        macom = np.isin(ves, [ACOM, TH_A2])
        zacom = _grow(macom, R_ACOM, spacing_xyz) if macom.any() else None
        acom_terr = macom.copy() if macom.any() else np.zeros_like(tree)
        for side, A1A2, A3, ICA67, l_a1, l_a2, l_a3, l_dist in (
                ("R", R_A1A2, R_A3, R_ICA67, 37, 39, 41, 43),
                ("L", L_A1A2, L_A3, L_ICA67, 38, 40, 42, 44)):
            ga, ma, alo, ahi = _arc(ves, tree, samp, A1A2, [ICA67])
            if ma.any():
                if zacom is not None and (ma & zacom).any() and ga is not None:
                    gv = ga[ma & zacom]; gv = gv[np.isfinite(gv)]
                    cut = float(np.median(gv)) if gv.size else alo + (ahi - alo) * cal["acom_frac"]
                else:
                    cut = alo + (ahi - alo) * cal["acom_frac"]
                a1 = ma & np.isfinite(ga) & (ga <= cut) if ga is not None else ma
                a2 = ma & ~a1
                # ★ 축퇴 방지 — 한쪽이 비면 분율로 강제 분할한다(«둘 다 통짜» 로 절대 안 간다)
                if a1.sum() < 5 or a2.sum() < 5:
                    a1 = _band(ga, ma, alo, ahi, 0.0, cal["acom_frac"])
                    a2 = ma & ~a1
                put(l_a1, a1); put(l_a2, a2)
                if zacom is not None:
                    acom_terr = acom_terr | (ma & zacom)              # Acom complex 는 A1/A2 기시부 포함
            gz, m3, tlo, thi = _arc(ves, tree, samp, A3, [A1A2])
            if m3.any():
                p = _band(gz, m3, tlo, thi, 0.0, cal["a3_frac"])
                d = m3 & ~p
                if p.sum() < 5 or d.sum() < 5:
                    p = _band(gz, m3, tlo, thi, 0.0, 0.5); d = m3 & ~p
                put(l_a3, p)                                          # 4.4 A3
                put(l_dist, d | (ves == TH_A3))                       # 4.5 distal ACA
        put(36, acom_terr)                                            # 4.1 Acom complex

        # ★ 앞 블록의 측지 배열 반납 (float32 0.23 GiB/개) — §M-126 CPU RAM
        ga = None
        ma = None
        gz = None
        m3 = None

    _skip_mca = fams is not None and "mca" not in fams
    if not _skip_mca:
        # ══════════════════════ MCA ══════════════════════
        #  5.1 M1 trunk · 5.2 M1 early bifurcation · 5.3 M1-M2 junction · 5.4 distal M2M3
        for side, M1, M2, M3, ICA67, l_tr, l_early, l_junc, l_dist in (
                ("R", R_M1, R_M2, R_M3, R_ICA67, 45, 47, 49, 51),
                ("L", L_M1, L_M2, L_M3, L_ICA67, 46, 48, 50, 52)):
            gm, mm1, mlo, mhi = _arc(ves, tree, samp, M1, [ICA67])
            zj = _junc(ves, tree, samp, mm1, [M2, M3], r_junc) if mm1.any() else None
            if mm1.any():
                if zj is None:                                        # M2 가 없거나 접합이 얇다
                    zj = _band(gm, mm1, mlo, mhi, 0.80, 1.0)
                # ★ 조기분기 vs 정상 분기 — **접합부의 ICA 종말부로부터의 거리**로 가른다.
                #   (S25-(w): dev 74건, arc 12mm 에서 acc 0.905. 임상 관례와도 일치.)
                if gm is not None:
                    early = zj & np.isfinite(gm) & (gm - mlo <= m1_mm)
                    late = zj & ~early
                else:
                    early = np.zeros_like(zj); late = zj
                # ⚠️ v2 는 한쪽이 비면 그냥 비워 두고 → **후보 0** 이었다(47/48 이 80% 공집합).
                #    v3 는 «비면 근위/원위 밴드» 로 채운다 — 예측할 기회 자체는 항상 준다.
                if early.sum() < 5:
                    early = _band(gm, mm1, mlo, mhi, 0.55, 0.80)
                if late.sum() < 5:
                    late = _band(gm, mm1, mlo, mhi, 0.80, 1.0)
                put(l_early, early); put(l_junc, late)
                rest = mm1 & ~early & ~late
                put(l_tr, rest if rest.sum() >= 5 else mm1)           # 5.1 M1 trunk
            md = np.isin(ves, [M2, M3])
            if md.any():
                z = T.get(l_junc)
                put(l_dist, md & ~_grow(z, 1.0, spacing_xyz) if z is not None else md)

        gm = mm1 = None   # ★ 마지막 블록 측지 배열 반납 (§M-126)
    if grow_mm:
        T = {k: _grow(v, grow_mm, spacing_xyz) for k, v in T.items()}
    # ★ 자른 좌표계 → 원래 크기. sink 를 주면 하나씩 흘려보내고 즉시 버린다(§M-126 RAM).
    _need = (_sl != tuple(slice(0, n) for n in _full))
    if sink is not None:
        _crop_ok = bool(getattr(sink, "crop_ok", False))     # ★ 2026-09-22 잘린 좌표계 그대로 받는 sink (전체 볼륨 복원 생략)
        for _l in list(T):
            _m = T.pop(_l)
            if _crop_ok:
                sink(_l, _m, _sl)
                continue
            if _need:
                _f = np.zeros(_full, bool); _f[_sl] = _m; _m = _f
            sink(_l, _m)
        return {}
    if _need:
        out = {}
        for k in list(T):
            v = T.pop(k)
            f = np.zeros(_full, bool); f[_sl] = v; out[k] = f
        return out
    return T


_MEMO = {}


def territory_v3(loc, ves, spacing_xyz, **kw):
    """v2 의 `territory()` 와 같은 시그니처. 케이스 단위로 캐시한다."""
    key = (id(ves), ves.shape, float(np.asarray(ves).sum()),
           tuple(np.round(spacing_xyz, 5)), tuple(sorted(kw.items())))
    if key not in _MEMO:
        if len(_MEMO) > 3:
            _MEMO.clear()
        _MEMO[key] = territories_v3(ves, spacing_xyz, **kw)
    return _MEMO[key].get(int(loc), np.zeros(np.asarray(ves).shape, bool))
