"""
STAGE-2.5 — anatomical LOCATION territory derivation (rule-based, from the vessel segmentation).

Why a stage: the junction/segment rules must have their own input->output->GT->metric so their error is
MEASURED rather than silently propagated into Stage-3. Later the rules can be distilled into a learned
model behind the same interface.

  input : vessel seg (36 anatomical labels, Stage-2)   [+ skeleton, for sub-segment splitting: TODO]
  output: per-location territory mask (1..50)          -> Stage-3 patches
  GT    : location_masks (aneurysm voxels carry their location class)
  metric: COVERAGE  = does territory(L) contain the GT aneurysm labelled L?
          AMBIGUITY = how many OTHER territories also contain it? (patch-overlap risk)

location(50) decomposes over vessel(36) as: trunk | junction(A,B) | terminus(parent, neighbours).
13 of 50 need true centerline sub-segmentation (A1 vs A2, C6-nonOA vs C7-nonBranch, distal ACA);
those are COARSE here (whole parent vessel) and are flagged -> that is exactly what the metric exposes.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
# m1_arc 가 experiments/stage25/stage25_arclength 를 쓰므로, 어느 스크립트에서 import 되든 경로를 보장한다.
_S25DIR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "experiments", "stage25")
if _S25DIR not in _sys.path:
    _sys.path.append(_S25DIR)
import numpy as np
from scipy import ndimage
import config as C

# 데이터셋 v2(2026-08-01 batch-2)에서 MCA 위치가 재편됐다 — 자세한 내용 EXPERIMENT_LOG 0.1bis.
#   v1(50): 45/46 M1 trunk · 47/48 M1-M2 junction · 49/50 Distal-M2M3
#   v2(52): 45/46 M1 trunk · **47/48 M1 early bifurcation(신설)** · 49/50 M1-M2 junction · 51/52 Distal-M2M3
# 47/48 과 49/50 은 **둘 다 M1∩M2 접합부**라 혈관 라벨만으로는 안 갈린다(= ICA C6/C7 과 같은 종류의 문제).
# → M1 호길이(ICA terminus 쪽 끝에서 잰 geodesic)로 근위/원위를 가른다: `m1_arc_split()`.
_V2 = C.DATASET_VERSION == "v2"

# vessel labels (vessel_mapping.json)
BA, R_P1P2, L_P1P2, R_ICA67, R_M1, L_ICA67, L_M1 = 1, 2, 3, 4, 5, 6, 7
R_PCOM, L_PCOM, ACOM, R_A1A2, L_A1A2, R_A3, L_A3 = 8, 9, 10, 11, 12, 13, 14
R_M2, R_M3, L_M2, L_M3, R_P3P4, L_P3P4 = 17, 18, 19, 20, 21, 22
R_VA, L_VA, R_SCA, L_SCA, R_AICA, L_AICA, R_PICA, L_PICA = 23, 24, 25, 26, 27, 28, 29, 30
R_ACHA, L_ACHA, R_OA, L_OA, R_ICA15, L_ICA15 = 31, 32, 33, 34, 35, 36

# location -> rule.  ("trunk", [vessels]) | ("junction", [A], [B]) | ("terminus", [parent], [neighbours])
# COARSE = needs centerline sub-segmentation, currently approximated by the parent vessel.
RULES = {
    1:  ("trunk", [R_VA]),                 2:  ("trunk", [L_VA]),
    3:  ("trunk", [R_PICA]),               4:  ("trunk", [L_PICA]),
    5:  ("junction", [R_VA], [R_PICA]),    6:  ("junction", [L_VA], [L_PICA]),
    7:  ("trunk", [BA]),
    8:  ("junction", [R_VA, L_VA], [BA]),
    9:  ("trunk", [R_AICA]),               10: ("trunk", [L_AICA]),
    11: ("junction", [BA], [R_AICA]),      12: ("junction", [BA], [L_AICA]),
    13: ("trunk", [R_SCA]),                14: ("trunk", [L_SCA]),
    15: ("junction", [BA], [R_SCA]),       16: ("junction", [BA], [L_SCA]),
    17: ("terminus", [BA], [R_P1P2, L_P1P2]),                       # BA tip
    18: ("trunk", [R_P1P2]),               19: ("trunk", [L_P1P2]),
    20: ("trunk", [R_P3P4]),               21: ("trunk", [L_P3P4]),
    22: ("trunk", [R_ICA15]),              23: ("trunk", [L_ICA15]),
    24: ("junction", [R_ICA67], [R_OA]),   25: ("junction", [L_ICA67], [L_OA]),
    26: ("trunk", [R_ICA67]),              27: ("trunk", [L_ICA67]),      # COARSE C6-nonOA
    28: ("junction", [R_ICA67], [R_PCOM]), 29: ("junction", [L_ICA67], [L_PCOM]),
    30: ("junction", [R_ICA67], [R_ACHA]), 31: ("junction", [L_ICA67], [L_ACHA]),
    32: ("trunk", [R_ICA67]),              33: ("trunk", [L_ICA67]),      # COARSE C7-nonBranch
    34: ("terminus", [R_ICA67], [R_M1, R_A1A2]),
    35: ("terminus", [L_ICA67], [L_M1, L_A1A2]),
    36: ("trunk", [ACOM, 15]),            # + 3rd-A2 (median ACA) -> Acom complex
    #   GT-confirmed: 2/2 aneurysms on vessel-15(3rd-A2) carry location 36.
    #   ★ 2026-08-16 (§VII-38) — **vessel-16(3rd-A3) 제거.** 원래 주석에 "0 GT aneurysms" 라고
    #     적어 두고도 해부학적 근거로 넣어 뒀었다. v2 데이터셋 416례 전수에서도 **접촉률 0.00**
    #     (Acom GT 44건 중 3rd-A3 에 닿는 것 0건). 단일 편집 전수 스캔에서 후보 10개 중
    #     **유일한 양수** Δ52-MCC **+0.0053** (오라클 배정, 389 인스턴스).
    #     ⚠️ 이득은 노이즈 바닥(1/52=0.0192)의 28% 이고 10개 중 최대치를 고른 것이라
    #        선택 편향이 있다. "무해하다" 정도로 읽을 것.
    #     ⚠️⚠️ **기존 territory 사이드카는 이 변경 이전 것이다** — `stage3_terrch_v2_relax_*`
    #        는 위치 36 에 대해 stale 하다. 다음에 사이드카를 재생성할 때 반영된다.
    #        (지금 재생성하지 않는 이유: 이득이 노이즈 안이고 학습 6개가 CPU/GPU 사용 중)
    #   3rd-A2(15) 는 접촉률 0.02 지만 제거해도 Δ 0.0000 이라 그대로 둔다.
    37: ("trunk", [R_A1A2]),               38: ("trunk", [L_A1A2]),       # COARSE A1
    39: ("trunk", [R_A1A2]),               40: ("trunk", [L_A1A2]),       # COARSE A2
    41: ("trunk", [R_A3]),                 42: ("trunk", [L_A3]),
    43: ("trunk", [R_A3]),                 44: ("trunk", [L_A3]),         # COARSE distal ACA
    45: ("trunk", [R_M1]),                 46: ("trunk", [L_M1]),
}
if _V2:                       # ---- v2 MCA: 4 구간 (early bifurcation 신설)
    RULES.update({
        47: ("junction", [R_M1], [R_M2]),  48: ("junction", [L_M1], [L_M2]),   # COARSE M1 early bifurcation (근위)
        49: ("junction", [R_M1], [R_M2]),  50: ("junction", [L_M1], [L_M2]),   # COARSE M1-M2 junction (원위)
        51: ("trunk", [R_M2, R_M3]),       52: ("trunk", [L_M2, L_M3]),
    })
else:                         # ---- v1 MCA: 3 구간 (레거시)
    RULES.update({
        47: ("junction", [R_M1], [R_M2]),  48: ("junction", [L_M1], [L_M2]),   # M1-M2 junction
        49: ("trunk", [R_M2, R_M3]),       50: ("trunk", [L_M2, L_M3]),
    })

COARSE = {26, 27, 32, 33, 37, 38, 39, 40, 43, 44}      # need centerline split (Stage-1 skeleton)
if _V2:
    COARSE |= {47, 48, 49, 50}                          # 같은 M1∩M2 접합부 → M1 호길이로만 갈림
N_LOC = C.N_LOC                                         # 52 (v2) / 50 (v1)

# M1 접합부 근위/원위 쌍 — 호길이 분할 대상 (v2 전용)
#   prox = M1 early bifurcation, dist = M1-M2 junction, 기준단(호길이 0) = ICA terminus 쪽 M1 끝
M1_PAIR = {"R": dict(prox=47, dist=49, m1=R_M1, m2=[R_M2, R_M3], ica=[R_ICA67]),
           "L": dict(prox=48, dist=50, m1=L_M1, m2=[L_M2, L_M3], ica=[L_ICA67])} if _V2 else {}
M1_PAIR_LOCS = {l for s in M1_PAIR.values() for l in (s["prox"], s["dist"])}

# ★ 2026-08-13 (§VII-16) — ICA C6/C7 쌍. 26·32(R) 와 27·33(L) 은 규칙이 글자 그대로 같아
#   (`trunk[ICA67]`) 지금까지 **같은 territory·같은 patch** 를 받았다 → 둘 중 하나는 반드시 틀린다.
#   dev334 손실 귀속(§VII-15)에서 구분불가 쌍이 26.0% 를 먹고, 32 는 GT 중앙점수가 음성과 **동일**(0.066).
#   ANCHOR geodesic(혈관 트리를 따라 근위/원위 앵커 중 가까운 쪽)로 가르면 **파라미터 0개**로
#   R 86.7%(기준선 66.7%) · L 82.4%(76.5%) — `experiments/stage25/trunk_split_measure.py`.
#   ⚠️ **ICA 만 적용한다.** 같은 측정에서 ACA 쌍은 악화됐다(A1/A2 50% vs 기준 66.7% ·
#      A3/distal 42.9% vs 85.7%). v1 로그 N-13 lite 의 "ICA 접촉일 때만 하이브리드" 결론과 일치.
ICA_PAIR = {"R": dict(prox=26, dist=32, vessel=R_ICA67, pa=[R_ICA15], da=[R_M1, R_A1A2]),
            "L": dict(prox=27, dist=33, vessel=L_ICA67, pa=[L_ICA15], da=[L_M1, L_A1A2])}
ICA_PAIR_LOCS = {l for s in ICA_PAIR.values() for l in (s["prox"], s["dist"])}
_ICA_MEMO = {}

# ★ 2026-08-27 §M-61 (처방 3) — **ACA 쌍**. 37/39(A1/A2)·41/43(A3/distal) 은 규칙이 글자 그대로
#   같아(`trunk[A1A2]` · `trunk[A3]`) **100% 의 케이스에서 territory 가 바이트 단위로 동일**하다
#   (§M-59 C 실측 30/30례). 같은 입력에 다른 라벨 = 베이즈 오차. 8개 위치, 채점 분모의 15%.
#   ⚠️ 선례: 위 ICA 주석대로 **ANCHOR geodesic 을 ACA 에 쓰면 악화**했다
#      (A1/A2 50% vs 기준 66.7% · A3/distal 42.9% vs 85.7%). 그 규칙은 "ICA 와 A3 중 어느 쪽이
#      가까운가" 로 **중점 부근**에서 갈랐다 — 해부학적 경계가 아니다.
#   → 여기서는 **Acom 을 앵커로** 쓴다. A1 은 정의상 «ICA 종말부 → Acom», A2 는 «Acom → A3» 다.
#     Acom 부착점에서의 d_ICA 값을 문턱으로 삼는다(파라미터 0개). Acom 존재율 80%.
#     Acom 이 없으면 **분할하지 않는다**(현행과 동일한 통짜 폴백) — 억지로 가르지 않는다.
#   ⚠️ 기본 OFF. `ACA_SPLIT=True` 로 켠다. 켜기 전 dev 로 정확도를 재고 기준선을 넘을 때만 채택.
ACA_SPLIT = False
ACA_PAIR = {"R": dict(prox=37, dist=39, vessel=R_A1A2, pa=[R_ICA67], mid=[ACOM], da=[R_A3]),
            "L": dict(prox=38, dist=40, vessel=L_A1A2, pa=[L_ICA67], mid=[ACOM], da=[L_A3])}
# A3/distal 은 원위 앵커가 없다(가지 끝이다) → 근위 앵커 하나로 **중앙 분할**한다.
ACA3_PAIR = {"R": dict(prox=41, dist=43, vessel=R_A3, pa=[R_A1A2], mid=[], da=[]),
             "L": dict(prox=42, dist=44, vessel=L_A3, pa=[L_A1A2], mid=[], da=[])}
ACA_PAIR_LOCS = ({l for s in ACA_PAIR.values() for l in (s["prox"], s["dist"])} |
                 {l for s in ACA3_PAIR.values() for l in (s["prox"], s["dist"])})
_ACA_MEMO = {}
# 분할 임계 — S25-(w) 에서 **dev(train+val) GT 74건으로 측정해 확정** (test 미사용).
#   근위(47/48) 중앙 arc 8.9mm(frac 0.42) vs 원위(49/50) 16.3mm(0.85) 로 실제 분리됨.
#   arc_mm=12 → acc 0.905 / 균형acc 0.894 (근위 recall 0.88 · 원위 0.91), 기준선(전부 원위) acc 0.784.
#   "M1 이 짧으면 early bifurcation" 가설은 **기각**(양쪽 M1 총길이 중앙 20.3 vs 20.5mm, 균형acc 0.57).
#   임상 관례(ICA terminus 로부터의 절대거리)와도 맞아 절대 mm 를 기본으로 쓴다. frac 0.55 가 거의 동등
#   (acc 0.905 / 균형 0.872) — 스케일 불변이 필요하면 M1_SPLIT_MM=None 으로 두면 FRAC 이 쓰인다.
#   ⚠️ 소수 클래스 dev n=16 → 임계 정밀도는 낮다. 평탄구간 arc 11~13mm / frac 0.55~0.60.
M1_SPLIT_FRAC = 0.55
M1_SPLIT_MM = 12.0            # None 이면 FRAC 사용


# ---------------------------------------------------------------- pick 점수 페널티 (S25-(z), 2026-08-04)
# pick 점수 = −(거리 base) − PICK_PENALTY[형태].  base 는 junction=max(dA,dB) / terminus=d(부모) /
# trunk=d(anchor) 또는 d(혈관).  형태마다 base 의 엄격도가 달라(junction 은 두 혈관 모두 가까워야 성립,
# trunk 는 한 혈관만 가까우면 되므로 거의 0) 페널티로 그 비대칭을 보정한다.
#
# 옛 값 (0, 2, 1, 4) 는 손으로 정한 것이었고 **적합된 적이 없었다**. S25-(z) 에서 dev 304 성분으로 측정:
#   · 페널티를 전부 0 으로 두면 **43.1% → 30.6%** (−12.5%p, McNemar p=0.0002) — 즉 옛 값도 "아무 값"보다는 훨씬 나았다.
#   · 그리드 적합 → (0, 3.5, 5.0, 4.5). in-sample 49.7% / **nested-OOF 47.7%**(현행 대비 +4.6%p, p=0.060).
#   · 가장 큰 변화는 trunk-anchor 1.0 → 5.0. 옛 값이 trunk 에 과한 특혜를 줘서 ICA terminus 같은 정답이
#     C7-nonBranch 에 밀리는 사례가 관측됐다.
# ⚠️ 한계: 4개 상수를 304 성분으로 적합 → p=0.060 으로 유의 문턱 미달, fold 별 최적값도 ±1.5 흔들림.
#   기대 성능은 in-sample 49.7% 가 아니라 **OOF 추정 47.7%** 로 볼 것.
#
# ★★ 2026-08-05 원복 (SA-(v2c), 사용자 지시) — **기본값은 다시 legacy (0, 2, 1, 4)**.
#   S25-(z) 의 적합은 **GT neck 을 쓰는 천장**에서 한 것이고, 배포 입력은 국소화 오차 중앙 9.2mm 인
#   클러스터 중심이다. 같은 검출·같은 클러스터·같은 42례에서 상수만 바꿔 재니 배포 성능이 **반전**:
#       조직자 52-avg MCC  legacy 0.0381  vs  fitted 0.0207
#       Δ(fitted−legacy) = −0.0174 · CI95 [−0.0261, −0.0001] · P(Δ>0)=0.021 → **CI 0 배제** (20/42 케이스 변경)
#   → 배포 canonical 은 legacy. fitted 는 "동맥류 위치를 안다고 가정한 천장 실험" 전용으로만 쓸 것.
#   ⚠️ `models_ranker_v2.pkl` 는 **fitted 기준 특징**으로 학습됐다(pkl 안에 penalty 기록됨).
#      learned pick 을 쓰려면 legacy 로 재학습(`experiments/stage25/train_ranker_v2.py`)해야 한다.
PICK_PENALTY = dict(junction=0.0, terminus=2.0, trunk_anchor=1.0, trunk_plain=4.0)           # ★ 배포 기본
PICK_PENALTY_FITTED = dict(junction=0.0, terminus=3.5, trunk_anchor=5.0, trunk_plain=4.5)    # S25-(z) 천장 적합값
PICK_PENALTY_LEGACY = dict(PICK_PENALTY)                                                     # 별칭(기존 참조 호환)


def _iso_iters(mm, spacing_xyz):
    """approx. dilation iterations for `mm` millimetres (uses the finest in-plane spacing)."""
    return max(1, int(round(mm / min(spacing_xyz))))


# ---------------------------------------------------------------- disjoint partition
# vessel -> trunk/segment locations sitting on it
VESSEL_TRUNKS = {}
for _L, _r in RULES.items():
    if _r[0] == "trunk":
        for _v in _r[1]:
            VESSEL_TRUNKS.setdefault(_v, []).append(_L)

# For vessels hosting TWO segments, each segment is pinned to a proximal/distal anchor vessel.
# (This is a Euclidean approximation of centerline arc-length; upgrade to skeleton-geodesic if the
#  measured accuracy demands it.)  None => "the far remainder" (no vessel is labelled beyond it).
ANCHOR = {
    26: [R_ICA15], 32: [R_M1, R_A1A2],        # R C6-nonOA (proximal) | C7-nonBranch (distal)
    27: [L_ICA15], 33: [L_M1, L_A1A2],
    37: [R_ICA67], 39: [R_A3],                # R A1 (proximal) | A2 (distal)
    38: [L_ICA67], 40: [L_A3],
    41: [R_A1A2],  43: None,                  # R A3 (proximal) | distal-ACA (far remainder)
    42: [L_A1A2],  44: None,
}


def geodesic_from(seed, travel, sampling, max_cost=None, roi=None):
    """Distance from `seed`, travelling ONLY inside `travel` (the vessel tree).

    Euclidean distance is wrong here: the Acom is a short bridge between the two A1s, so an Acom
    voxel is ~0mm from A1 in a straight line but a long way along the tree. Segment boundaries
    (A1|A2 at the Acom, C6|C7 at the Pcom origin) are arc-length facts, not straight-line facts.
    """
    from skimage.graph import MCP_Geometric
    starts = np.argwhere(seed & travel)
    if len(starts) == 0:
        return None
    # ★ 2026-09-01 — **travel 의 bounding box 로 잘라서 계산한다.**
    #   MCP 는 배열 전체를 훑는 Dijkstra 라 비용이 «볼륨 크기» 에 비례하는데,
    #   혈관은 볼륨의 0.22% 뿐이고 bbox 도 37.7% 다(실측). 자르면 그만큼 빨라진다.
    #   **근사가 아니라 정확히 동치다** — costs 가 travel 밖에서 inf 라 경로가 bbox 를
    #   벗어날 수 없고, 바깥은 어차피 inf 로 남는다. (실측: 볼륨당 240s → 아래 참조)
    idx = np.argwhere(travel)
    lo = idx.min(0); hi = idx.max(0) + 1
    if roi is not None:
        # ★ 2026-09-22 roi=(lo,hi) — 호출부가 roi 밖 값을 쓰지 않을 때 계산 영역을 더 자른다.
        #   (max_cost 이하 경로는 끝점에서 유클리드 max_cost 안에 머문다 → 부모 혈관 bbox+max_cost 로 자르면 정확)
        lo = np.maximum(lo, np.asarray(roi[0])); hi = np.minimum(hi, np.asarray(roi[1]))
        if np.any(hi <= lo):
            return np.full(travel.shape, np.inf, dtype=np.float32)
        starts = starts[np.all((starts >= lo) & (starts < hi), axis=1)]
        if len(starts) == 0:
            return np.full(travel.shape, np.inf, dtype=np.float32)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    costs = np.where(travel[sl], 1.0, np.inf)
    # ★ 2026-09-22 max_cost — 호출부가 «max_cost 이하 거리만» 쓸 때 Dijkstra 를 거기서 멈춘다(T4 시간).
    #   max_cost 이하 값은 정확(다익스트라는 오름차순으로 확정), 그 밖은 inf 또는 max_cost 초과의 잠정값 → 호출부 임계에서 동일.
    _mcp = MCP_Geometric(costs, sampling=sampling)
    d_c, _ = (_mcp.find_costs(starts - lo) if max_cost is None
              else _mcp.find_costs(starts - lo, max_cumulative_cost=float(max_cost)))
    # ★ **float32 로 낮춘다.** 전처리 격자 62.8M 복셀에서 float64 는 배열 하나가 0.47 GiB 다.
    #   territories_v3 가 이런 배열을 십수 개 동시에 들고 있어 CPU RAM 피크가 14.25 GiB 였고,
    #   GC sanity check 이 numpy ArrayMemoryError 로 죽었다(2026-09-01).
    #   거리는 mm 단위 수백 이하라 float32(유효 7자리)로 충분하다.
    d = np.full(travel.shape, np.inf, dtype=np.float32)
    d[sl] = np.asarray(d_c, dtype=np.float32)
    return d


def assign_by_neck(comp, vmask, part, sampling, band_mm=2.0):
    """Location of an aneurysm = the partition label where it ARISES from the vessel (its neck),
    not the majority over its dome.

    An aneurysm bulges AWAY from its parent vessel, often over a neighbouring larger one: an Acom
    aneurysm's dome sits next to the A1, an M1-M2 bifurcation aneurysm's dome extends into M2. Dome
    majority therefore reports the neighbour (measured: Acom->A1 13x, M1M2junction->M2M3 15x).
    The neck is the anatomical definition.
    """
    d, ind = ndimage.distance_transform_edt(~vmask, sampling=sampling, return_indices=True)
    dd = np.where(comp, d, np.inf)
    if not np.isfinite(dd).any():
        return 0
    dmin = dd.min()
    contact = comp & (d <= dmin + band_mm)          # the attachment zone, not the whole dome
    zz, yy, xx = ind[0][contact], ind[1][contact], ind[2][contact]
    labs = part[zz, yy, xx]
    labs = labs[labs > 0]
    return int(np.bincount(labs).argmax()) if labs.size else 0


def partition_vessels(ves, spacing_xyz, iso_mm=1.0, junc_mm=3.0, geodesic=True, expand=True):
    """Disjoint 1..50 partition of the vessel tree + Voronoi expansion to all space.

    Computed on a ~iso_mm isotropic grid: the partition is a cm-scale anatomical assignment, so full
    resolution buys nothing and costs ~20x. Returns (part_iso, zoom) where `part_iso` labels EVERY
    voxel (nearest vessel voxel wins) => a location is defined everywhere, ambiguity is 1 by
    construction, and an aneurysm bulging off the lumen still resolves to exactly one location.
    """
    sx, sy, sz = spacing_xyz
    zoom = (sz / iso_mm, sy / iso_mm, sx / iso_mm)           # array axes are (z,y,x)
    v = ndimage.zoom(ves, zoom, order=0) if abs(np.prod(zoom) - 1) > 1e-3 else ves.copy()
    samp = (iso_mm,) * 3
    present = [int(l) for l in np.unique(v) if l > 0]
    edt = {l: ndimage.distance_transform_edt(v != l, sampling=samp) for l in present}
    part = np.zeros(v.shape, np.uint8)
    tree = v > 0                                        # travel mask for geodesic distances

    def _dmin(vs):
        got = [edt[x] for x in vs if x in edt]
        return np.minimum.reduce(got) if got else None

    # 1) landmarks (junction / terminus) first — small, specific, highest priority
    #    v2: M1 접합 쌍(47/49, 48/50)은 규칙이 동일해 그냥 두면 먼저 쓰인 쪽이 다 가져간다 → 호길이로 분할.
    for side in M1_PAIR:
        for L, m in m1_junction_split(v, (iso_mm,) * 3, side, junc_mm).items():
            part[m & (part == 0)] = L
    for L, r in RULES.items():
        if L in M1_PAIR_LOCS:
            continue
        if r[0] == "junction":
            da, db = _dmin(r[1]), _dmin(r[2])
            if da is None or db is None:
                continue
            m = (da <= junc_mm) & (db <= junc_mm)
        elif r[0] == "terminus":
            dn = _dmin(r[2])
            if dn is None:
                continue
            m = np.isin(v, r[1]) & (dn <= junc_mm)
        else:
            continue
        part[m & (part == 0)] = L

    # 2) segments = the rest of each vessel; split multi-segment vessels by nearest anchor
    for vv, locs in VESSEL_TRUNKS.items():
        rem = (v == vv) & (part == 0)
        if not rem.any():
            continue
        locs = sorted(set(locs))
        if len(locs) == 1:
            part[rem] = locs[0]
            continue
        ds, far = [], None
        for L in locs:
            a = ANCHOR.get(L, None)
            if a is None:
                far = L; continue
            if geodesic:                      # distance ALONG the vessel tree (topology-aware)
                d = geodesic_from(np.isin(v, a), tree, samp)
                if d is not None:
                    d = np.where(np.isfinite(d), d, 1e9)
            else:                             # straight-line approximation (fails at the Acom etc.)
                d = _dmin(a)
            ds.append((L, d if d is not None else np.full(v.shape, 1e9)))
        if not ds:
            part[rem] = locs[0]; continue
        if far is not None and len(ds) == 1:                 # near-anchor half vs far remainder
            L, d = ds[0]
            thr = np.median(d[rem])
            part[rem & (d <= thr)] = L
            part[rem & (d > thr)] = far
        else:
            stack = np.stack([d for _, d in ds])
            win = np.argmin(stack, 0)
            for i, (L, _) in enumerate(ds):
                part[rem & (win == i)] = L

    # 3) Voronoi expansion (only for the dome-majority read-out; neck assignment uses `part` as-is)
    part_v = part
    if expand:
        lab = part > 0
        if lab.any():
            _, ind = ndimage.distance_transform_edt(~lab, sampling=samp, return_indices=True)
            part_v = part[tuple(ind)]
    return part_v, zoom, part, tree, samp


def location_at(part, zoom, idx_zyx):
    """Read the partition label at full-resolution voxel indices (N,3) -> labels (N,)."""
    p = np.round(np.asarray(idx_zyx, float) * np.asarray(zoom)).astype(int)
    for a in range(3):
        p[:, a] = np.clip(p[:, a], 0, part.shape[a] - 1)
    return part[p[:, 0], p[:, 1], p[:, 2]]


# ---------------------------------------------------------------- M1 호길이 분할 (v2 신설 클래스)
def m1_arc(ves, spacing_xyz, side):
    """M1 을 따라 잰 호길이장. 반환 (slice, m1_mask, darc, arc_max) — 만들 수 없으면 None.

    기준단(호길이 0) = M1 이 ICA(C6-C7)에 닿는 근위 끝. 즉 darc 가 작을수록 ICA terminus 쪽(근위).
    ICA 접촉을 못 찾으면 M1∩M2 접촉의 반대쪽 끝을 근위로 대용한다(형성 이상/분할 결손 대비).
    """
    from stage25_arclength import _contact, _geodesic
    s = M1_PAIR.get(side)
    if s is None:
        return None
    spz = tuple(np.asarray(spacing_xyz, float)[::-1])
    rel = (ves == s["m1"]) | np.isin(ves, s["m2"]) | np.isin(ves, s["ica"])
    if not rel.any():
        return None
    cc = np.argwhere(rel); mn, mx = cc.min(0), cc.max(0) + 1
    sl = tuple(slice(max(0, mn[i] - 6), mx[i] + 6) for i in range(3))
    vc = ves[sl]; m1 = vc == s["m1"]
    if m1.sum() < 20:
        return None
    seed = _contact(m1, vc, s["ica"], spz)
    if seed is None:                                   # ICA 접촉 결손 → M2 접촉의 '반대쪽'을 근위로
        far = _contact(m1, vc, s["m2"], spz)
        if far is None:
            return None
        d_far = _geodesic(m1, far, spz)
        if d_far is None:
            return None
        fin = np.isfinite(d_far) & m1
        if not fin.any():
            return None
        seed = m1 & (d_far >= np.nanmax(np.where(fin, d_far, np.nan)) - 1e-6)
    d = _geodesic(m1, seed, spz)
    if d is None:
        return None
    fin = np.isfinite(d) & m1
    if fin.sum() < 20:
        return None
    return sl, m1, np.where(fin, d, np.inf), float(np.nanmax(np.where(fin, d, np.nan)))


def m1_split_thr(arc_max):
    """근위/원위 경계 호길이(mm)."""
    return float(M1_SPLIT_MM) if M1_SPLIT_MM is not None else float(M1_SPLIT_FRAC) * arc_max


def m1_arc_of_point(ves, spacing_xyz, side, pt_zyx, max_mm=10.0):
    """임의 점(전체 해상도 인덱스)에서 가장 가까운 M1 복셀의 호길이 → (arc, arc_max, dist_mm).
    M1 이 없거나 max_mm 보다 멀면 (None, None, dist)."""
    got = m1_arc(ves, spacing_xyz, side)
    if got is None:
        return None, None, 1e9
    sl, m1, darc, amax = got
    off = np.array([sl[i].start for i in range(3)], float)
    idx = np.argwhere(np.isfinite(darc) & m1)
    if not len(idx):
        return None, None, 1e9
    spz = np.asarray(spacing_xyz, float)[::-1]
    dmm = np.linalg.norm((idx - (np.asarray(pt_zyx, float) - off)) * spz, axis=1)
    k = int(np.argmin(dmm))
    if dmm[k] > max_mm:
        return None, None, float(dmm[k])
    return float(darc[tuple(idx[k])]), amax, float(dmm[k])


def m1_resolve_point(ves, spacing_xyz, loc, pt_zyx, max_mm=10.0):
    """M1 접합 쌍(47/49, 48/50) 중 하나로 뽑힌 위치를 **호길이로 재판정**한다.
    쌍이 아니거나 호길이를 못 구하면 입력을 그대로 돌려준다(안전 폴백)."""
    if loc not in M1_PAIR_LOCS:
        return loc
    side = "R" if loc in (47, 49) else "L"
    arc, amax, _ = m1_arc_of_point(ves, spacing_xyz, side, pt_zyx, max_mm=max_mm)
    if arc is None:
        return loc
    s = M1_PAIR[side]
    return s["prox"] if arc <= m1_split_thr(amax) else s["dist"]


_M1_MEMO = {}          # (혈관볼륨 해시, side, junc_mm, 임계) -> {loc: mask}. 같은 케이스에서 47/49 가
                       # 각각 territory() 를 부르므로 geodesic 을 두 번 돌지 않도록 최근 4건만 캐시.


def _ves_key(ves):
    import hashlib
    return (ves.shape, hashlib.blake2b(np.ascontiguousarray(ves).view(np.uint8), digest_size=8).hexdigest())


# M1 계열(45~52 중 M1 관련) 배정 — S25-(x), 2026-08-03
#   진단: early bifurcation(47/48) 병변은 M1 근위에 있는데 그 지점엔 혈관분할의 M2 라벨이 아직 없어
#   (dev 중앙 d_M2 = 7.3~7.8mm) pick_v3 의 junction 규칙이 성립하지 못하고 trunk(45/46) 로 샜다
#   (47/48 pick_exact 8%/0%). 반면 49/50 은 M2 에 붙어있다(d_M2 ≈ 0.2mm).
#   → M2 거리로 "접합부인가"를, M1 호길이로 "근위인가"를 각각 판정한다.
M1_FAM_M2_NEAR = 5.0     # d_M2 <= 이 값 → M1-M2 junction (49/50)
M1_FAM_M2_FAR = 11.0     # d_M2 >= 이 값 + 근위 → M1 trunk (45/46);  그 사이 + 근위 → early bif (47/48)


def m1_family_resolve(ves, spacing_xyz, pt_zyx, d_m1, d_m2, side, tau_mm=None, dil=5.0):
    """M1 계열 위치 판정. 반환 loc id(45~50) 또는 0(판정 불가 → 호출부가 pick 결과 유지).

    d_m1 / d_m2 = 병변 중심에서 M1 / (M2·M3) 까지의 최단거리(mm) — 호출부가 이미 계산해 둔 값을 받는다.
    """
    if side not in M1_PAIR or d_m1 > dil:
        return 0
    s = M1_PAIR[side]
    if d_m2 <= M1_FAM_M2_NEAR:
        return s["dist"]                                   # M2 에 붙음 = M1-M2 junction
    arc, amax, dd = m1_arc_of_point(ves, spacing_xyz, side, pt_zyx, max_mm=max(10.0, dil * 2))
    if arc is None:
        return 0
    tau = float(tau_mm) if tau_mm is not None else (M1_SPLIT_MM if M1_SPLIT_MM is not None
                                                    else M1_SPLIT_FRAC * amax)
    if arc > tau:
        return s["dist"]                                   # 원위 = M1-M2 junction
    return {"R": 45, "L": 46}[side] if d_m2 >= M1_FAM_M2_FAR else s["prox"]


def m1_junction_split(ves, spacing_xyz, side, junc_mm=3.0):
    """M1∩M2 접합 territory 를 (근위=early bifurcation, 원위=M1-M2 junction) 두 마스크로 분할.
    반환 {loc_id: bool mask(전체 해상도)} — 만들 수 없으면 {}."""
    s = M1_PAIR.get(side)
    if s is None:
        return {}
    key = (_ves_key(ves), side, float(junc_mm), M1_SPLIT_MM, M1_SPLIT_FRAC, tuple(np.round(spacing_xyz, 5)))
    if key in _M1_MEMO:
        return _M1_MEMO[key]
    got = m1_arc(ves, spacing_xyz, side)
    if got is None:
        _M1_MEMO[key] = {}; return {}
    sl, m1, darc, amax = got
    vc = ves[sl]
    it = _iso_iters(junc_mm, spacing_xyz)
    zone = ndimage.binary_dilation(m1, iterations=it) & ndimage.binary_dilation(np.isin(vc, s["m2"]), iterations=it)
    if not zone.any():
        _M1_MEMO[key] = {}; return {}
    # 접합 영역의 각 복셀 → 가장 가까운 M1 복셀의 호길이로 근위/원위 판정
    fin = np.isfinite(darc) & m1
    _, ind = ndimage.distance_transform_edt(~fin, sampling=tuple(np.asarray(spacing_xyz, float)[::-1]),
                                            return_indices=True)
    arc_at = darc[ind[0], ind[1], ind[2]]
    thr = m1_split_thr(amax)
    out = {}
    for loc, m in ((s["prox"], zone & (arc_at <= thr)), (s["dist"], zone & (arc_at > thr))):
        full = np.zeros(ves.shape, bool)
        full[sl] = m
        out[loc] = full
    if len(_M1_MEMO) > 4:
        _M1_MEMO.clear()
    _M1_MEMO[key] = out
    return out


def aca_trunk_split(ves, spacing_xyz, loc):
    """ACA 통짜 혈관을 근위/원위 두 마스크로 가른다. 반환 {loc_id: mask}, 실패하면 {}.

    A1/A2 : Acom 부착점을 경계로 쓴다. d = ICA 종말부로부터의 geodesic 거리라 할 때
            Acom 이 붙는 자리의 d 값(중앙)을 문턱으로 삼는다 → A1 = d ≤ thr, A2 = 나머지.
            **파라미터가 없다.** Acom 이 없으면 가르지 않는다.
    A3/distal : 원위 앵커가 없으므로 근위 앵커(A1A2)로부터의 거리 **중앙값**으로 가른다
            (`ica_trunk_split` 의 한쪽-앵커 규칙과 동일).
    """
    cfg = None
    for tbl in (ACA_PAIR, ACA3_PAIR):
        for s in tbl.values():
            if loc in (s["prox"], s["dist"]):
                cfg = s; break
        if cfg is not None: break
    if cfg is None:
        return {}
    key = (_ves_key(ves), cfg["prox"], tuple(np.round(spacing_xyz, 5)))
    if key in _ACA_MEMO:
        return _ACA_MEMO[key]
    trunk = np.isin(ves, cfg["vessel"] if isinstance(cfg["vessel"], (list, tuple)) else [cfg["vessel"]])
    tree = ves > 0
    if not trunk.any():
        _ACA_MEMO[key] = {}; return {}
    samp = tuple(np.asarray(spacing_xyz, float)[::-1])
    dp = geodesic_from(np.isin(ves, cfg["pa"]), tree, samp)
    if dp is None:
        _ACA_MEMO[key] = {}; return {}
    thr = None
    if cfg["mid"]:
        mid = np.isin(ves, cfg["mid"])
        if mid.any():
            # Acom 에 **닿는** trunk 복셀들 = 부착 구간. 그 자리의 d_ICA 중앙값이 경계다.
            att = trunk & ndimage.binary_dilation(mid, iterations=2)
            dv = dp[att]; dv = dv[np.isfinite(dv)]
            if dv.size:
                thr = float(np.median(dv))
    if thr is None:
        if cfg["mid"]:
            _ACA_MEMO[key] = {}; return {}      # Acom 이 없으면 **가르지 않는다**
        gv = dp[trunk]; gv = gv[np.isfinite(gv)]
        if gv.size == 0:
            _ACA_MEMO[key] = {}; return {}
        thr = float(np.median(gv))
    near = trunk & np.isfinite(dp) & (dp <= thr)
    out = {cfg["prox"]: near, cfg["dist"]: trunk & ~near}
    if min(int(m.sum()) for m in out.values()) < 5:
        _ACA_MEMO[key] = {}; return {}          # 한쪽이 사실상 비면 분할 실패
    if len(_ACA_MEMO) > 4:
        _ACA_MEMO.clear()
    _ACA_MEMO[key] = out
    return out


def ica_trunk_split(ves, spacing_xyz, side):
    """ICA67 trunk 을 (근위=C6-nonOA, 원위=C7-nonBranch) 두 마스크로 가른다.

    **파라미터가 없다.** 각 ICA67 복셀에서 근위 앵커(ICA C1-C5)와 원위 앵커(M1·A1A2)까지의
    **혈관 트리를 따라 잰 거리**(geodesic)를 비교해 가까운 쪽에 준다. 임계를 적합하지 않으므로
    소표본(소수 클래스 4~5건)에서도 과적합이 없다.

    ⚠️ 직선거리로는 안 된다 — Acom 이 두 A1 을 짧게 잇는 등, 구간 경계는 **호길이 사실**이다
       (`geodesic_from` 의 주석 참조).

    반환 {loc_id: bool mask} — 앵커 혈관이 없어 가를 수 없으면 **{}** (호출부가 통짜로 폴백).
    """
    s = ICA_PAIR.get(side)
    if s is None:
        return {}
    key = (_ves_key(ves), side, tuple(np.round(spacing_xyz, 5)))
    if key in _ICA_MEMO:
        return _ICA_MEMO[key]
    trunk = ves == s["vessel"]
    tree = ves > 0
    if not trunk.any():
        _ICA_MEMO[key] = {}; return {}
    samp = tuple(np.asarray(spacing_xyz, float)[::-1])
    dp = geodesic_from(np.isin(ves, s["pa"]), tree, samp)
    dd = geodesic_from(np.isin(ves, s["da"]), tree, samp)
    if dp is None or dd is None:
        # 한쪽 앵커만 있으면 그 앵커까지 거리의 **중앙값**으로 가른다(partition() 과 같은 규칙)
        g = dp if dp is not None else dd
        if g is None:
            _ICA_MEMO[key] = {}; return {}
        gv = g[trunk]; gv = gv[np.isfinite(gv)]
        if gv.size == 0:
            _ICA_MEMO[key] = {}; return {}
        thr = float(np.median(gv))
        near = trunk & np.isfinite(g) & (g <= thr)
        out = ({s["prox"]: near, s["dist"]: trunk & ~near} if dp is not None
               else {s["dist"]: near, s["prox"]: trunk & ~near})
    else:
        fp = np.where(np.isfinite(dp), dp, np.inf)
        fd = np.where(np.isfinite(dd), dd, np.inf)
        both_inf = ~np.isfinite(fp) & ~np.isfinite(fd)
        prox = trunk & (fp <= fd) & ~both_inf
        out = {s["prox"]: prox, s["dist"]: trunk & ~prox}
    if min(int(m.sum()) for m in out.values()) == 0:
        _ICA_MEMO[key] = {}; return {}          # 한쪽이 비면 분할 실패 → 통짜 폴백
    if len(_ICA_MEMO) > 4:
        _ICA_MEMO.clear()
    _ICA_MEMO[key] = out
    return out


def _grow(mask, grow_mm, spacing_xyz):
    """마스크를 물리 거리 grow_mm 만큼 등방으로 부풀린다. 0 이면 그대로 돌려준다.

    ★ §M-59 τ sweep: 구역을 넓히면 ① 적중률 50.6% → 85.1%, ② 오염률 7.7% → 27.5%.
      단일 문턱으로는 맞바꿈이라 «겹침 프로파일»(--coin) 이 정공법이고, 여기는 **후보 생성**용이다.
    """
    if not grow_mm or not mask.any():
        return mask
    return ndimage.binary_dilation(mask, iterations=_iso_iters(float(grow_mm), spacing_xyz))


def territory(loc, ves, spacing_xyz, junc_mm=3.0, relax=False, min_vox=5, grow_mm=0.0):
    """binary territory mask for location `loc` given a vessel-label volume `ves`.

    relax=True (2026-08-07, 후보생성 상한 88.6% 해소 시도):
      엄격 규칙이 **빈 마스크**를 내면 주혈관(rule[1]) 전체로 폴백한다.
      예) junction(ICA67, Pcom) 인데 Stage-2 가 Pcom 을 놓치면(존재율 53%) 교집합이 비어
          그 위치의 후보 patch 가 아예 생성되지 않고 → 그 위치는 **예측할 기회조차 없다**.
          영상에는 Pcom 이 찍혀 있으므로, ICA67 전체를 후보로 주면 학습 모델(headB)이
          영상 문맥으로 판단할 여지가 생긴다.
      ⚠️ 대가: 후보가 늘어 오탐도 늘 수 있다(dil 3→8mm 에서 recall↑·정확도↓ 전례). 상한뿐 아니라
         **e2e 까지 확인해야 한다.** 규칙 pick 경로에는 쓰지 말 것(=학습 경로 전용).
    """
    if ACA_SPLIT and loc in ACA_PAIR_LOCS:     # ★ §M-61 처방3 — A1/A2 · A3/distal 축퇴 해소
        d = aca_trunk_split(ves, spacing_xyz, loc)
        if loc in d:
            return d[loc]
        # 분할 실패(Acom 없음 등) → 아래 통짜 규칙으로 떨어진다 = 현행과 동일
    if loc in M1_PAIR_LOCS:                    # v2: 같은 접합부를 호길이로 나눠 갖는 쌍
        side = "R" if loc in (M1_PAIR.get("R", {}).get("prox"), M1_PAIR.get("R", {}).get("dist")) else "L"
        d = m1_junction_split(ves, spacing_xyz, side, junc_mm)
        if loc in d:
            return d[loc]
        rule = RULES[loc]                      # 분할 실패 시 기존 junction 규칙으로 폴백
        it = _iso_iters(junc_mm, spacing_xyz)
        a = ndimage.binary_dilation(np.isin(ves, rule[1]), iterations=it)
        b = ndimage.binary_dilation(np.isin(ves, rule[2]), iterations=it)
        # ★ 2026-08-27 §M-61 (처방 2) — **여기에 relax 폴백이 없었다.**
        #   M1∩M2 교집합이 비면 territory 가 비고 → 그 위치는 후보가 **하나도 안 생긴다**.
        #   실측(§M-59 C): 47/48 M1 early bifurcation 이 **80% 의 케이스에서 후보 0** 이다.
        #   junction/terminus 분기에는 이미 있는 폴백을 같은 규칙으로 맞춘다.
        return (a & b) if ((a & b).sum() >= min_vox or not relax) else np.isin(ves, rule[1])
    if loc in ICA_PAIR_LOCS:                   # ★ §VII-16: C6/C7 을 앵커 geodesic 으로 가른다
        side = "R" if loc in (ICA_PAIR["R"]["prox"], ICA_PAIR["R"]["dist"]) else "L"
        d = ica_trunk_split(ves, spacing_xyz, side)
        if loc in d:
            return d[loc]
        # 분할 실패 → 기존 동작(혈관 통째). 두 위치가 다시 같아지지만 **후퇴는 아니다**.
    rule = RULES[loc]
    kind = rule[0]
    if kind == "trunk":
        return _grow(np.isin(ves, rule[1]), grow_mm, spacing_xyz)
    it = _iso_iters(junc_mm, spacing_xyz)
    if kind == "junction":
        a = ndimage.binary_dilation(np.isin(ves, rule[1]), iterations=it)
        b = ndimage.binary_dilation(np.isin(ves, rule[2]), iterations=it)
        m = a & b
        return _grow(m if (m.sum() >= min_vox or not relax) else np.isin(ves, rule[1]),
                     grow_mm, spacing_xyz)
    if kind == "terminus":
        p = np.isin(ves, rule[1])
        nb = ndimage.binary_dilation(np.isin(ves, rule[2]), iterations=it)
        m = p & nb                          # parent voxels adjacent to its distal neighbours
        # ★ §M-61 처방2 — terminus 는 ① 적중률이 **0%** 였다(34·35 각 0/2). 분기 꼭짓점의
        #   동맥류가 부모 혈관 복셀 밖에 앉기 때문. grow_mm 으로 띠를 넓힌다.
        return _grow(m if (m.sum() >= min_vox or not relax) else p, grow_mm, spacing_xyz)
    raise ValueError(kind)
