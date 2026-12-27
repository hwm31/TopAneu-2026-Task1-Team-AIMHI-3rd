"""TopAneu-26 Task-1 — `TSsdsw` arm 추론 (Grand Challenge 컨테이너용)

파이프라인 — **조립본(ASM)** 2026-08-31
    영상(sitk) → 전처리 → Stage-2(37클래스 예측혈관)
      → ① 검출기(pjh nnU-Net 3-class) → 후보 연결성분 n 개
      → ② 게이트: territory_v3 가 후보에서 GATE_MM 안인 위치만 남긴다
      → ③ 남은 위치에 대해서만 patch + 4채널 생성 (연산량 ~50% 절감)
      → ④ headB(위치 질의) → 위치별 최대점수
      → ⑤ 조 안에서 logit softmax 재정규화 (경쟁)
      → ⑥ 상위 k 개, k = n + 1
      → ⑦ 사후 임계 ASM_POST 로 한 번 더 거른다 → 예측 위치 집합

  ★ 조합 근거 — val41 out-of-sample 격자 80개 중 5위(§M-113).
    test83 최고였던 `k=max(2,n)·thr0.5` 는 val41 64위라 노이즈로 보고 버렸다.
  ⚠️ **혈관은 전부 우리 Stage-2 예측혈관이다.** 주최측 참조 vessel_mask 는 컨테이너에 없다.

⚠️ **테스트에는 혈관 마스크가 주어지지 않는다** — 그래서 Stage-2 가 필수다.
   (*"Optional auxiliary data **(training only)**: Vessel segmentation masks"*)

⚠️ 로컬 검증 파이프라인(`submit_e2e/run_inference.py`)과 **같은 계산**이어야 한다.
   그쪽은 test83 5례에서 본 저장소와 점수 단위 동치(최대차 ≤0.0010)를 확인했다.
   차이는 두 가지뿐:
     ① 입력이 파일 경로가 아니라 sitk.Image (GC 가 읽어서 넘겨준다)
     ② modality 를 파일명이 아니라 **호출한 핸들러**에서 받는다 (ct / mr)
"""
import os, sys
from pathlib import Path
import numpy as np
import torch

_D = Path(__file__).resolve().parent
sys.path.insert(0, str(_D / "lib"))

import config as C
import pipeline as P
import models as M
import stage25_locations as S25
from patch_utils import tile_centers, _crop, PATCH
from infer_stage_a import infer_volume
from stage3_train_loc import build_net_for_ckpt, net_forward_ab

N_LOC = 52

# ★ 제출 위치 상한. **조직자 채점 코드와 일치시킨다** (`evaluate.py`, N_CLASSES=52, range(1,53)).
#   경위 — GC 제출 스키마가 한때 50 을 상한으로 두어 sanity check 가 떨어졌다:
#     "JSON does not fulfill schema: instance is greater than the maximum of 50"
#   그래서 51·52 를 잘라 냈었다. **2026-09-04 조직자가 스키마를 [0,52] 로 고쳤다**
#   (TopAneu 팀 회신) → 상한을 52 로 되돌려 **더 이상 자르지 않는다.**
#   실질 영향은 작다 — 51(R-5.3 Distal-M2M3) 은 416례 387 동맥류 중 1건, 52 는 0건이라
#   이 두 위치 예측은 대부분 FP 다. 그래도 «채점기가 세는 것을 스키마 때문에 버리는»
#   불일치가 사라지는 쪽이 옳다. 되돌리려면 TOPANEU_MAX_LOC 로 낮춘다.
MAX_SUBMIT_LOC = int(os.environ.get("TOPANEU_MAX_LOC", "52"))
# ★ 사전 등록 규칙으로 **유지 확정** (2026-08-25 §M-51, 2026-08-29 재확인).
#   test83 스윕에서 0.80 이 +0.0319 로 나왔지만 OOF(n=333)에서는 현행보다 -0.0050 이다.
#   두 표본이 정반대를 가리킨다 — n=83 에서 임계 14 개를 스캔한 전형적 선택 편향.
#   OOF 최적(0.55)도 Δ +0.0171 · CI [-0.0064,+0.0397] 로 0 을 포함해 채택 불가.
#   ⚠️ 임계 민감도가 원래 낮다: OOF 0.55~0.75 가 0.302~0.323 으로 평평(폭 0.021).
# ══════════════════════════════════════════════════════════════════════
# ★ 검출기 게이트 (2026-08-30 채택)
#
# 무엇 — pjh 3-class nnU-Net 검출기가 낸 동맥류 후보에서 **GATE_MM 안**에 있는
#        territory 만 남긴다. 그 밖의 위치는 headB 점수와 무관하게 버린다.
#
# 왜 — §M-90 에서 «동맥류 없는 후보(③)에서 새는 것» 이 격차의 64% 임을 오라클로 확인했다.
#      headA 하드 게이트로는 37% 만 회수됐는데(§M-90) 진짜 검출기로는 66% 회수된다.
#
# 근거 (e2e OOF n=333 · 짝지은 부트스트랩 4000회)
#      게이트 없음 0.2261 → **2mm 0.2984**   Δ +0.0723  CI [+0.0413,+0.0853]  ★유의
#      0/2/5/10mm 네 반경 **전부** CI 가 0 을 배제. 검출 한계 0.0389 의 1.9배.
#      ⚠️ test83(n=83)에서는 Δ +0.0087 CI [−0.0232,+0.0311] 로 **판정 불가**다.
#         다만 그 표본의 최소 검출 효과가 0.0336 이라 원래 잡힐 수 없는 크기이고,
#         부호는 양수다. 규칙(«OOF 로 중재»)에 따라 채택한다.
#
# 반경 — test83 은 5mm, OOF 는 2mm 를 꼽는다. **고르는 집합과 재는 집합을 분리**하는
#        원칙에 따라 OOF 의 2mm 를 쓴다(§M-51 전례).
#
# 후보 0개 케이스 — **버린다**(빈 예측). e2e OOF 로 세 규칙을 비교했다:
#        ① 버린다 0.2984 · ② 게이트 끈다 0.2927(Δ−0.0057 ★) · ③ 상위1개 0.2819(Δ−0.0165 ★)
#        검출기가 «없다» 고 한 65 케이스 중 실제 동맥류는 3개(4.6%)뿐이라
#        우리 예측을 살리면 대부분 오검출이 된다.
#
# 끄려면 TOPANEU_GATE=0.
# ══════════════════════════════════════════════════════════════════════
# ⚠️ **누수 주의 — OOF 수치는 부풀려져 있다.**
#   pjh 검출기 dataset.json 의 numTraining = 333 이 우리 dev(292+41) 와 정확히 같다.
#   즉 e2e OOF 평가 케이스를 검출기가 학습에서 봤다. 실측:
#       검출기 병변 회수율   dev 0.8966  vs  test83 0.8046   (+0.0920)
#   → 위 «OOF Δ +0.0723 ★유의» 는 신뢰하지 말 것. **누수 없는 test83 으로 판정한다.**
#
# ★ 그럼에도 **켠다**(2026-08-31). 게이트 단독으로는 test83 Δ +0.0087 CI[−0.0232,+0.0311]
#   로 판정 불가지만, 뒤에 조립(⑤⑥⑦)을 붙이면 test83 에서 유의해진다.
#   그리고 게이트만으로도 Precision 0.2464 → 0.3169(+29%), 예측/례 3.06 → 1.80 이다.
#
# ★ 반경 3mm — 조립 격자에서 val41 out-of-sample 로 고른 값이다(§M-113).
#   게이트 단독일 때 쓰던 2mm 와 다르다: 뒤에 경쟁·k·사후임계가 있으니
#   **게이트는 느슨하게 열고 회수율을 살린 뒤 뒤에서 조인다.**
#
# ⚠️ 검출기 회수율의 한계 (test83 86 병변 실측 · 2026-08-31)
#   검출 성분이 병변에 닿는 비율 77.9% — 작은 병변(≤303 복셀)은 **48.3%** 뿐이다.
#   우리 territory 패치는 95.3%(작은 병변 93.1%) 다. 그래서 검출기를 **후보 생성**에
#   쓰지 않고 **후보 선별(게이트)** 로만 쓴다. 생성에 쓰면 회수율 17.4%p 를 잃는다.
#
# 끄려면 TOPANEU_GATE=0.
# ══════════════════════════════════════════════════════════════════════
GATE_ON = os.environ.get("TOPANEU_GATE", "1") not in ("0", "false", "False")
GATE_MM = float(os.environ.get("TOPANEU_GATE_MM", "3.0"))
# ★ 예측을 막는 위치 (§M-170 · 2026-09-04 개정)
#   원래는 «dev 332례 GT 양성 0건» 인 10개였는데, 그 10개가 **근거의 강도가 다른 두 층**으로
#   갈린다는 것을 문헌 대조로 확인했다(§M-186). 이제 근거가 강한 ①만 남긴다.
#
#   ① trunk 6개 — **해부학적으로 정당하다. 유지한다.**
#      동맥류는 혈류 스트레스가 걸리는 «분기부» 에 생기지 혈관 몸통을 따라 생기지 않는다.
#      우리 데이터가 정확히 그 패턴이다 (dev GT):
#          PICA trunk 0  ↔  VA-PICA junction 3
#          AICA trunk 0  ↔  BA-AICA junction 1
#          SCA  trunk 0  ↔  BA-SCA  junction 1
#      문헌 빈도도 전부 분기부를 세는 것이다 — PICA 0.5~3% · AICA 0.1~0.5% · SCA 1~5%.
#
#   ② 나머지 4개 {12, 18, 20, 52} — **제외한다(= 다시 예측 허용).**
#      L12 BA-AICA junction L · L18 P1P2 R · L20 P3P4 R · L52 Distal-M2M3 L.
#      네 개 모두 **반대쪽이 정확히 1건씩** 있다 → 「이 부위엔 안 생긴다」가 아니라
#      「드문 부위인데 좌우 중 한쪽만 우연히 걸렸다」다. 실제 test 에 나오면 영원히 놓친다.
#      억제는 이진 삭제라 틀렸을 때 회복이 없으므로, 근거가 약한 쪽은 되돌린다.
#
#   끄려면 TOPANEU_ZEROLOC=0 · 구 10개로 되돌리려면 TOPANEU_ZEROLOC=all
_ZL = os.environ.get("TOPANEU_ZEROLOC", "1")
ZERO_LOC = (set() if _ZL in ("0", "false", "False")
            else {3, 4, 9, 10, 12, 13, 14, 18, 20, 52} if _ZL == "all"
            else {3, 4, 9, 10, 13, 14})          # ★ trunk 만 (기본)

# ══════════════════════════════════════════════════════════════════════
# ★ 조립(ASM) — 게이트 뒤에 «경쟁 → k → 사후임계» 를 붙인다 (2026-08-31 채택)
#
#   ⑤ 조내 softmax   남은 위치들의 logit 을 softmax 로 재정규화한다.
#                    절대 점수가 아니라 **서로 겨룬 상대 순위**로 고른다.
#   ⑥ k = n + 1      검출기가 센 병변 수 n 에 여유 1 을 더한다.
#                    (게이트를 느슨히 잡아 회수율을 살렸으니 +1 로 받는다)
#   ⑦ 사후 임계      softmax 가 아니라 **원 점수**가 ASM_POST 이하면 버린다.
#                    k 안에 들었더라도 근거가 약하면 내보내지 않는다.
#
#   후보 0개 케이스는 **빈 예측**이다(게이트 규칙과 동일).
#   끄려면 TOPANEU_ASM=0 → 게이트 뒤 단순 임계(THR) 로 되돌아간다.
# ══════════════════════════════════════════════════════════════════════
ASM_ON = os.environ.get("TOPANEU_ASM", "1") not in ("0", "false", "False")
# ★ 2026-09-10 G-4b — 귀속 융합(sblee 특징 RF × p_det) 과 headB 5폴드 앙상블. 끄면 챔피언 경로 그대로.
#   TOPANEU_G4B=0 → 융합 끔 · TOPANEU_HEADB_FOLDS=0 → fold0 만(챔피언) · 기본 "0,1,2,3,4"(있는 것만)
G4B_ON = os.environ.get("TOPANEU_G4B", "1") not in ("0", "false", "False")
HB_FOLDS = [int(x) for x in os.environ.get("TOPANEU_HEADB_FOLDS", "0,1,2,3,4").split(",") if x.strip() != ""]
ASM_POST = float(os.environ.get("TOPANEU_ASM_POST", "0.25"))   # ★ 2026-09-13 사용자 결정: 정직 dev·중첩 CV(A 등급) 기준 k=n·post .25 (§M-267/275). 종전 0.1
ASM_KPLUS = int(os.environ.get("TOPANEU_ASM_KPLUS", "0"))      # ★ 2026-09-13 종전 1 (k = n_cand + 1) → 0 (k = n_cand)

THR = 0.7
S1CH = "sdf"              # ★ TSsdsw 는 SDF territory. 가중치와 반드시 일치해야 한다

# ★ headB 순전파 배치. **T4(16 GiB) OOM 의 원인이었다** — 옛 값 64 는 최대 11.00 GiB 를
#   쓴다(실측). 16 이면 3.32 GiB 로 떨어지는데 **시간은 오히려 빠르다**(0.87s → 0.68s).
#   patch 끼리 독립이라 배치를 바꿔도 예측은 같다(실측 최대차 5.96e-07, 예측 12개 동일).
HB_BATCH = 16

# ★ 학습 캐시가 쓴 목표 spacing. `fingerprint_v2.json` 이 없으면 config 가 **경고 없이**
#   v1 기본값으로 폴백해 격자가 통째로 어긋난다(실측: 후보 patch 98→153).
EXPECTED_TARGET_SPACING = {"ct": (0.430, 0.430, 0.300), "mr": (0.3819, 0.3819, 0.500)}

_NET = {}


def _check_spacing():
    bad = [(m, C.TARGET_SPACING_XYZ.get(m), e) for m, e in EXPECTED_TARGET_SPACING.items()
           if not (C.TARGET_SPACING_XYZ.get(m)
                   and max(abs(a - b) for a, b in zip(C.TARGET_SPACING_XYZ[m], e)) < 1e-4)]
    if bad:
        raise SystemExit("❌ 목표 spacing 이 학습 때와 다르다 — lib/fingerprint_v2.json 확인.\n"
                         + "\n".join(f"   {m}: 지금 {g} · 기대 {e}" for m, g, e in bad))


def _model_dir() -> Path:
    """GC 는 tarball 을 /opt/ml/model 에 푼다. 로컬 테스트는 ./model 을 마운트한다."""
    for p in (Path("/opt/ml/model"), _D / "model"):
        if (p / "stage_2.pth").exists():
            return p
    raise SystemExit(f"가중치를 못 찾았다 — /opt/ml/model 또는 {_D/'model'} 에 "
                     f"stage_2.pth · headb_TSsdsw_f0.pth 가 있어야 한다")


def _load(dev):
    if _NET:
        return _NET
    md = _model_dir()
    s2 = M.build_resenc(1, 37).to(dev)
    s2.load_state_dict(torch.load(md / "stage_2.pth", map_location=dev))
    s2.eval()
    hbs = []
    for k in HB_FOLDS:
        f = md / f"headb_TSsdsw_f{k}.pth"
        if not f.exists():
            if k == 0:
                raise SystemExit(f"{f} 가 없다")
            print(f"  ⚠️ headB fold {k} 가중치 없음 → 제외", flush=True); continue
        hb, spec = build_net_for_ckpt(torch.load(f, map_location=dev), in_ch=4, backbone="resenc", device=dev)
        # ⚠️ 학습에만 있고 추론에 없는 모듈이 생기는 사고가 세 번 났다. spec 을 찍어 눈으로 확인한다.
        print(f"  headB f{k} spec: loc_factor={spec.get('loc_factor')} side_dim={spec.get('side_dim')} "
              f"aux_seg={spec.get('aux_seg')} in_ch={spec.get('in_ch')}", flush=True)
        if spec.get("loc_factor") != 1:
            raise SystemExit(f"TSsdsw 는 loc_factor=1 이어야 한다 (읽은 값 {spec.get('loc_factor')})")
        hbs.append(hb)
    print(f"  headB 폴드 {len(hbs)}개 앙상블 · G-4b {'켬' if G4B_ON else '끔'}", flush=True)
    _NET.update(s2=s2, hb=hbs[0], hbs=hbs, dev=dev)
    return _NET


def _trim(tag=""):
    """파이썬이 해제한 메모리를 **OS(=컨테이너 cgroup)에 실제로 반납**한다.

    ⚠️ numpy 배열을 del 해도 glibc 는 arena 를 붙들고 있어 RSS 가 안 내려간다.
       컨테이너 메모리 한도는 RSS 로 세므로, 다음 큰 할당이 «남는 게 있는데도» 실패한다.
       GC sanity check 이 196 MiB 할당에서 죽은 것이 그 모양이다(§M-126).
    """
    import gc, ctypes, time as _tm
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    if tag and _T0:                     # ★ GC 로그로 단계별 시간을 읽기 위해(T4 12 분 한도)
        print(f"  [time] {tag} · 시작 후 {_tm.time() - _T0[0]:.0f}s", flush=True)


def _proc_start():
    """프로세스 시작 시각(epoch s). /proc 가 없으면 지금."""
    import time as _tm
    try:
        with open("/proc/self/stat") as f:
            st = int(f.read().rsplit(")", 1)[1].split()[19])      # starttime (clock ticks since boot)
        with open("/proc/stat") as f:
            bt = next(int(l.split()[1]) for l in f if l.startswith("btime"))
        return bt + st / os.sysconf("SC_CLK_TCK")
    except Exception:
        return _tm.time()


_T0 = [_proc_start()]
# ★ 12 분(720 s) 한도 감시. 2026-09-11 GC sanity 에서 출력 직후 timeout 이 났다(CPU 누적으로 Stage-2 가 느려진 채 11 분).
#   남은 시간이 부족하면 «죽는 것보다 조금 덜 정확한 답» 을 낸다: 검출기 폴드 ↓ → headB 폴드 ↓ → G-4b 생략.
#   정상 속도에서는 어느 것도 발동하지 않는다(임계는 T4 실측 기준 여유 있게).
TIME_BUDGET = float(os.environ.get("TOPANEU_TIME_BUDGET", "inf"))  # ★ 2026-09-22 기본 끔(inf) — 폴드 축소·G-4b 생략 없이 끝까지 정직하게 돈다
_WD_DET_FOLD_S, _WD_DET_TAIL_S = 55.0, 200.0    # 검출기 폴드당 · 검출기 뒤 나머지(territory+headB+G-4b) 예상 (T4)
_WD_HB_FOLD_S, _WD_HB_TAIL_S = 20.0, 50.0       # headB 폴드당 · headB 뒤 나머지(G-4b+조립+저장) 예상 (T4)


def _remaining():
    import time as _tm
    return TIME_BUDGET - (_tm.time() - _T0[0])


def _watchdog_folds(all_folds, per_fold, tail, tag):
    """남은 시간 안에 들어가는 폴드 수. 전부 들어가면 그대로."""
    all_folds = list(all_folds)
    rem = _remaining()
    if rem >= len(all_folds) * per_fold + tail:
        return all_folds
    n = max(1, min(len(all_folds), int((rem - tail) // per_fold)))
    print(f"  ⏱ 시간 감시: 남은 {rem:.0f}s < {tag} {len(all_folds)}폴드 예상 {len(all_folds) * per_fold + tail:.0f}s → {tag} 폴드 {all_folds[:n]}", flush=True)
    return all_folds[:n]


def _sdf_patch(tb, ctr):
    """★ 학습 채널을 만든 `build_territory_channel.py` 와 **완전히 같은 계산**.
       64³ 로 **먼저 자른 뒤** 거리변환한다. 전체 볼륨에 걸고 자르면 다른 분포가 된다."""
    from scipy import ndimage
    sub = _crop(tb.astype(np.uint8), ctr, PATCH) > 0
    if sub.all():
        return -np.ones(tuple(PATCH), np.float32)
    if not sub.any():
        return np.ones(tuple(PATCH), np.float32)
    d = ndimage.distance_transform_edt(~sub) - ndimage.distance_transform_edt(sub)
    return np.clip(d / 10.0, -1.0, 1.0).astype(np.float32)


def _build_patches(img, ves, spacing, only_locs=None):
    """GT 없이 후보 patch + 4채널. 채널 = [영상, 혈관이진, 혈관36라벨/36, territory]

    ★ `only_locs` 를 주면 **그 위치만** 만든다(③단계). 게이트가 버릴 위치의
      patch·SDF 를 아예 계산하지 않아 연산량이 줄어든다. 점수는 바뀌지 않는다 —
      patch 끼리 독립이고 위치별 최대만 쓰기 때문이다."""
    vbin = (ves > 0).astype(np.float32)
    vseg = ves.astype(np.float32) / 36.0
    X, L = [], []
    for loc in range(1, N_LOC + 1):
        if only_locs is not None and loc not in only_locs:
            continue
        terr = S25.territory(loc, ves, spacing, relax=True)
        if terr is None or terr.sum() < 5:
            continue                                    # 그 위치의 혈관이 없다
        tb = terr.astype(bool)
        for ctr in tile_centers(tb, PATCH):
            tch = _sdf_patch(tb, ctr) if S1CH == "sdf" else _crop(tb.astype(np.float32), ctr, PATCH)
            X.append(np.stack([_crop(img, ctr, PATCH), _crop(vbin, ctr, PATCH),
                               _crop(vseg, ctr, PATCH), tch]).astype(np.float16))
            L.append(loc)
    if not X:
        return np.zeros((0, 4) + tuple(PATCH), np.float16), np.zeros((0,), np.int64)
    return np.stack(X), np.asarray(L, np.int64)


def _gate_locs(img_sitk, ves, spacing_xyz, dev):
    """검출기를 돌려 **(게이트 통과 위치 집합, 후보 연결성분 수 n)** 을 낸다.

    ★ 이 순차 버전이 GC 를 통과한 판본이다 (2026-09-01 실행 7분/제한 12분, 58%).
      검출기(GPU)와 territory(CPU)를 **병렬**로 돌리는 판본도 만들었지만
      사용자 지시로 쓰지 않는다(스레드 안전성 위험 대비 이득이 필수적이지 않다).

    ⚠️ n 은 복셀 수가 아니라 **연결성분 수**다 — 조립의 k=n+1 이 이 값을 쓴다.
       오프라인 `save_cands.py` 의 `ndimage.label(cand)` 와 같은 정의다.
    ⚠️ 검출기에는 **원본 영상**을 준다. 우리 전처리를 거친 배열을 넘기면 이중 리샘플이 되어
       연결성분이 쪼개진다(실측 n=3 → 5). 성분을 **원본 격자에서 센 뒤** 우리 격자로 옮긴다.
    ⚠️ territory 는 `territories_v3`, patch 는 `S25.territory(relax=True)` 로 서로 다르다.
       오프라인 측정을 재현하려면 이 비대칭을 유지해야 한다.
    ⚠️ VRAM — headB 피크가 크다. 검출기를 **먼저 쓰고 반납**해야 T4 에서 겹치지 않는다.
    """
    import det_config as _C
    sys.modules["config"] = _C
    import det_preprocess as _PP, det_detect as _DT
    import SimpleITK as _sitk
    from scipy import ndimage as _ndi
    _im = img_sitk
    _n, _arr, _st = _PP.preprocess(_im, "CTA" if str(modality_hint[0]).upper().startswith("C") else "MRA")
    _pred = _DT.build_predictor(dev, folds=_watchdog_folds(_C.NNUNET_FOLDS, _WD_DET_FOLD_S, _WD_DET_TAIL_S, "검출기"))
    _lab = _DT.predict_labels(_pred, _n)
    del _pred
    if dev == "cuda":
        torch.cuda.empty_cache()
    _li = _sitk.GetImageFromArray(_lab); _li.CopyInformation(_n)
    _r = _sitk.ResampleImageFilter(); _r.SetReferenceImage(_im)
    _r.SetInterpolator(_sitk.sitkNearestNeighbor); _r.SetDefaultPixelValue(0)
    _back = _sitk.GetArrayFromImage(_r.Execute(_li))
    _cl, _ncomp = _ndi.label(_back == 2)
    if _ncomp == 0:
        print("  [게이트] 후보 0개 → 빈 예측", flush=True)
        return set(), 0, None, {}
    if _cl.shape != tuple(ves.shape):
        _cl = _ndi.zoom(_cl, [ves.shape[i] / _cl.shape[i] for i in range(3)], order=0)
    _cand = _cl > 0
    _pt = np.ones(_cand.shape, bool); _pt[_cand] = False
    _dm = _ndi.distance_transform_edt(_pt, sampling=tuple(spacing_xyz)[::-1])
    sys.modules["config"] = C            # det_config 를 되돌린다(v3 가 C.WORK_DIR 를 본다)

    # ★ 후보 근처의 «해부 가족» 만 계산한다. territory 는 부모 혈관의 부분집합이라,
    #   어떤 가족의 혈관이 모두 GATE_MM 밖이면 그 가족 territory 도 전부 밖이다 → 동치.
    from stage25_territory_v3 import FAMILY_VESSELS, territories_v3
    _fams = set()
    for _fam, _vs in FAMILY_VESSELS.items():
        _m = np.isin(ves, list(_vs))
        if _m.any() and float(_dm[_m].min()) <= GATE_MM:
            _fams.add(_fam)
    if not _fams:
        print(f"  [게이트] 어떤 혈관 가족도 {GATE_MM}mm 안에 없다 → 빈 예측", flush=True)
        return set(), _ncomp, _cl.astype(np.int16), {}
    keep = set()
    _nT = [0]; terr_d = {}                       # ★ G-4b: 위치별 후보→territory 최소거리

    def _sink(_l, _m, _sl=None):
        _nT[0] += 1
        _d = float((_dm if _sl is None else _dm[_sl])[_m].min()); terr_d[int(_l)] = _d   # ★ 잘린 영역에서 같은 복셀 집합의 최솟값
        if _d <= GATE_MM:
            keep.add(int(_l))
    _sink.crop_ok = True

    territories_v3(ves, spacing_xyz, sink=_sink, fams=_fams)
    # ★ 2026-09-03 (§M-170) — **학습 데이터에 양성이 한 건도 없는 위치는 찍지 않는다.**
    #   근거: dev(train+val 332례) GT 에 양성 0건인 위치 10개. test 를 **안 보고** 정한 규칙이다.
    #   ① 새 채점식(2026-08-28~)은 예측 안 한 클래스를 PRECISION·MCC 분모에서 제외한다.
    #      ⚠️ RECALL 은 «다르다» — GT 가 있으면 tp+fn>0 이라 분모가 생기고 0 이 꽂힌다(§M-199).
    #   ② k=n+1 예산을 아낀다 — 실측 156 예측 중 10건(6.4%)이 이 위치들로 낭비되고 있었다
    #   실측: MCC 0.4574 → 0.4624 · TP 55 → 56 · FP 101 → 97
    #   ⚠️ 리더보드 test 에 이 위치의 GT 가 있으면 그 TP 를 잃는다. 다만 새 식에서는
    #      「안 찍은 클래스」는 PRECISION·MCC 분모에서만 빠진다. **RECALL 은 0 을 먹는다** —
    #      챔피언 환산 R 0.6006(유효36) → 1건이면 0.5844 (Δ -0.0162). 공짜가 아니다(§M-199).
    _n0 = len(keep)
    keep -= ZERO_LOC
    print(f"  [게이트] 후보 {int(_cand.sum())} 복셀 · **성분 {_ncomp}개** · "
          f"territory {_nT[0]}개(가족 {sorted(_fams)}) · {GATE_MM}mm 안 위치 {_n0}개"
          f"{f' → 무양성 위치 {_n0 - len(keep)}개 제외 → {len(keep)}개' if _n0 != len(keep) else ''}", flush=True)
    return keep, int(_ncomp), _cl.astype(np.int16), terr_d


def _assemble(best, n_comp):
    """⑤조내 softmax → ⑥상위 k=n+1 → ⑦사후임계. 오프라인 `pipeline_assemble.build()` 와 동치."""
    g = sorted(best)
    if not g:
        return []
    v = np.clip(np.array([best[L] for L in g], float), 1e-6, 1 - 1e-6)
    z = np.log(v / (1 - v))                      # logit
    p = np.exp(z - z.max()); p /= p.sum()         # 조 안에서만 재정규화
    k = max(0, n_comp + ASM_KPLUS)
    out = [int(g[j]) for j in np.argsort(-p)[:k] if best[g[j]] > ASM_POST]
    print(f"  [조립] 경쟁 {len(g)}개 · k={k}(=성분{n_comp}+{ASM_KPLUS}) · "
          f"사후thr {ASM_POST} → {len(out)}개", flush=True)
    return sorted(out)


modality_hint = ["MRA"]


def _predict(img_sitk, modality: str) -> list:
    import SimpleITK as sitk
    _check_spacing()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = _load(dev)
    _trim("모델 로드")

    # ★ 학습과 **같은 리더**. sitk 는 배열 [z,y,x] · spacing (x,y,z) 다.
    #   nibabel 로 바꾸면 배열이 [x,y,z] 라 리샘플 배율이 엉뚱한 축에 걸린다(실측 사고).
    vol = sitk.GetArrayFromImage(img_sitk).astype(np.float32)
    spacing_xyz = tuple(float(v) for v in img_sitk.GetSpacing())
    img, _, tgt, _meta = P.preprocess_case(vol, spacing_xyz, modality, masks=[])
    img = img.astype(np.float32)

    _trim("전처리")
    with torch.inference_mode():
        ves = infer_volume(net["s2"], img, dev, 0.5, 1).astype(np.int16)
    # ★ Stage-2 의 슬라이딩 윈도 버퍼와 확률 누적기를 반납한다.
    #   ⚠️ 단계별 실측(ct_141, 62.8M voxel): 모델로드 1.06 · Stage-2 4.10~6.5 ·
    #      headB(배치 64) 11.00 GiB. **피크는 Stage-2 가 아니라 headB 였다.**
    if dev == "cuda":
        torch.cuda.empty_cache()
    del vol                      # 원본 배열 — 전처리 뒤로는 안 쓴다
    _trim("Stage-2 뒤")

    # ── ①② 검출기 → 게이트.  headB 앞에서 돌리고 VRAM 을 즉시 반납한다.
    keep, n_comp, cl, terr_d = (None, 0, None, {})
    if GATE_ON:
        keep, n_comp, cl, terr_d = _gate_locs(img_sitk, ves, tuple(tgt), dev)
        if dev == "cuda":
            torch.cuda.empty_cache()
        _trim("게이트 뒤")        # territories_v3 가 피크다 — 여기서 반드시 반납
        if n_comp == 0:
            # 검출기가 «없다» 고 한 케이스는 버린다. e2e OOF 로 세 규칙을 비교해
            # ①버린다 0.2984 > ②게이트끔 0.2927 > ③상위1개 0.2819 였다.
            return []
        if not keep:
            print("  ⚠️ 게이트 통과 위치 0 — 빈 예측", flush=True)
            return []

    # ── ③ 게이트를 통과한 위치에 대해서만 patch 를 만든다
    X, L = _build_patches(img, ves, tuple(tgt), only_locs=keep)
    _trim("패치 생성 뒤")
    if len(X) == 0:
        print("  ⚠️ 후보 patch 0 — 빈 예측", flush=True)
        return []

    best = {}; headA = {}
    bs = HB_BATCH
    while True:
        try:
            # ★ 폴드마다 «위치별 최대 patch 점수» 를 낸 뒤 폴드 평균 (오프라인 5폴드 앙상블과 동일 정의)
            per_fold = []; per_fold_a = []
            _hbs = net["hbs"][:len(_watchdog_folds(list(range(len(net["hbs"]))), _WD_HB_FOLD_S, _WD_HB_TAIL_S, "headB"))]
            with torch.inference_mode():
                for hb in _hbs:
                    bk = {}; ak = {}
                    for i in range(0, len(X), bs):
                        xb = torch.from_numpy(X[i:i + bs].astype(np.float32)).to(dev)
                        lb = torch.from_numpy(L[i:i + bs]).to(dev)
                        A, B = net_forward_ab(hb, xb, lb)
                        pa = torch.sigmoid(A).float().view(-1).cpu().numpy()
                        for j, v in enumerate(torch.sigmoid(B).float().cpu().numpy()):
                            l = int(L[i + j])
                            if float(v) > bk.get(l, -1.0):
                                bk[l] = float(v); ak[l] = float(pa[j])
                    per_fold.append(bk); per_fold_a.append(ak)
            best = {l: float(np.mean([bk[l] for bk in per_fold])) for l in per_fold[0]}
            headA = {l: float(np.mean([ak[l] for ak in per_fold_a])) for l in per_fold_a[0]}
            break
        except torch.cuda.OutOfMemoryError:
            # ★ 카드가 더 작아도 죽지 않는다. 배치를 반으로 줄여 다시 시도한다.
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"  ⚠️ headB OOM → 배치를 {bs} 로 줄여 재시도", flush=True)
            torch.cuda.empty_cache()

    # ── ④' G-4b 귀속 융합 (조 안 점수만 바꾼다 · 출력 개수·임계 불변)
    if G4B_ON and GATE_ON and cl is not None and _remaining() < 45:
        print(f"  ⏱ 시간 감시: 남은 {_remaining():.0f}s → G-4b 융합 생략(CNN 조립만)", flush=True)
    elif G4B_ON and GATE_ON and cl is not None:
        try:                                   # ★ 안전장치: 융합 단계가 어떤 이유로든 실패하면 챔피언 점수로 조립한다 (빈 예측보다 낫다)
            import g4b_stage, time as _t
            _t0 = _t.time()
            best = g4b_stage.fuse(best, headA, cl, ves, tuple(tgt)[::-1], terr_d, n_comp, _model_dir())
            print(f"  [G-4b] 단계 시간 {_t.time()-_t0:.1f}s", flush=True)
        except Exception as _e:
            print(f"  ⚠️ G-4b 실패 → 융합 없이 진행: {type(_e).__name__} {_e}", flush=True)
        _trim("G-4b 뒤")
    if dev == "cuda":
        print(f"  [VRAM] peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB · reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)
    # ── ⑤⑥⑦ 조립. 끄면 게이트 뒤 단순 임계(THR) 로 되돌아간다.
    if ASM_ON and GATE_ON:
        raw = _assemble(best, n_comp)
    else:
        raw = sorted(int(l) for l, v in best.items() if v > THR)
    pred = [l for l in raw if l <= MAX_SUBMIT_LOC]
    dropped = [l for l in raw if l > MAX_SUBMIT_LOC]
    if dropped:
        print(f"  ⚠️ 위치 상한({MAX_SUBMIT_LOC}) 초과로 제외: {dropped}", flush=True)
    print(f"  modality {modality} · patch {len(X)} · 위치 {len(best)} · 예측 {len(pred)} → {pred}",
          flush=True)
    return pred


def infer_ct(img) -> list:
    return _predict(img, "ct")


def infer_mr(img) -> list:
    return _predict(img, "mr")
