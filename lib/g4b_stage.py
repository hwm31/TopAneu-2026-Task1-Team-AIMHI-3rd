"""★ 2026-09-10 G-4b — 귀속 융합 단계 (§M-219 G-4b · 메모리 topaneu-g4b-fusion).

챔피언 조립의 «조 안 점수» 만 바꾼다:  fused[L] = best[L]^(1-α) · (max_k p_det(k)·P_RF(L|k) + 1e-3)^α,  α=0.7
  · P_RF(L|k): sblee task-2 의 c5 특징(혈관 근접도 36 · sac 점유율 36 · 분기점 근접도 34 · 랜드마크 좌표 6)을
               «우리 후보 성분 × 우리 Stage-2 예측혈관» 위에서 계산 → dev 332 로 학습한 RF(500, balanced, 미러 증강, β 0.5)
  · p_det(k):  후보 신뢰도 로지스틱 [log(vol_mm3+1), log(contact_vox+1), 게이트 안 headB 최대, headA 최대, 최근접 territory 거리, log(n_cand+1)]
  · 출력 개수(k=n+1)·사후임계·ZERO_LOC 은 그대로 → 재현율을 지키며 P·F1·MCC 가 오른다 (test83 5폴드 전부 상승, 폴드 평균 MCC 0.41→0.49)
오프라인 재현: runs/axisG/{g4_feats,g4b_fuse,g4b_export_v2}.py — 여기 계산은 그 스크립트와 «같은 함수·같은 순서» 다.
"""
import os, sys, json, pickle, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

_D = Path(__file__).resolve().parent / "g4b"
if str(_D) not in sys.path:
    sys.path.insert(0, str(_D))
import c4_branchpoint_graph as C4      # noqa: E402
import c5_location_v2 as C5            # noqa: E402

VES = {int(v): k for k, v in json.load(open(_D / "d800_dataset.json"))["labels"].items() if int(v) != 0}
ADJ = {int(k): set(int(n) for n in v["neighbors"]) for k, v in json.load(open(_D / "postproc_params.json"))["classes"].items()}
N2I = {k: int(v) for k, v in json.load(open(_D / "location_mapping.json"))["labels"].items()}
_M = {}


def load_model(model_dir):
    if _M:
        return _M
    p = Path(model_dir) / "g4b_model_dev_v2.pkl"
    if not p.exists():
        return None
    m = pickle.load(open(p, "rb"))
    C5.USE_POS = bool(m.get("use_pos", True)); C5.CONF_TAU = float(m.get("conf_tau", 0.5)); C5.CONF_BETA_HI = float(m.get("conf_beta_hi", 0.0))
    _M.update(m)
    print(f"  [G-4b] 모델 로드: RF 클래스 {len(m['classes'])} · α={m['alpha']} · β={m['beta']} · pos={C5.USE_POS}", flush=True)
    return _M


def _pdet_feats(cl, k, ves, sp, best, headA, terr_d, n_cand):
    """오프라인 comp_feat3 와 동일. neck 없는 성분(25mm 크롭 안 혈관 없음)은 None → w=1."""
    m = cl == k
    if not m.any():
        return None
    vox = float(np.prod(sp)); vol = float(m.sum()) * vox
    idx = np.nonzero(m)
    lo = [max(0, int(idx[a].min()) - int(np.ceil(25 / sp[a]))) for a in range(3)]
    hi = [min(ves.shape[a], int(idx[a].max()) + int(np.ceil(25 / sp[a])) + 1) for a in range(3)]
    sl = tuple(slice(lo[a], hi[a]) for a in range(3)); ms = m[sl]; ts = ves[sl] > 0
    if not ts.any():
        return None
    contact = int((ms & ndi.binary_dilation(ts, iterations=1)).sum())
    cnn_max = max(best.values(), default=0.0); ha_max = max(headA.values(), default=0.0)
    dmin = min(terr_d.values(), default=10.0)
    return [np.log(vol + 1), np.log(contact + 1), float(cnn_max), float(ha_max), min(dmin, 10.0) / 10, np.log(n_cand + 1)]


def fuse(best, headA, cl, ves, spacing_zyx, terr_d, n_cand, model_dir, alpha=None):
    """best: {L: headB 최대점수(게이트 통과 위치)} → 융합 점수 dict (같은 키). 실패 시 best 그대로."""
    m = load_model(model_dir)
    if m is None or not best:
        print("  [G-4b] 모델 없음 또는 후보 위치 0 → 융합 생략", flush=True)
        return best
    t0 = time.time(); sp = np.asarray(spacing_zyx, float); a = float(m["alpha"] if alpha is None else alpha)
    nodes, st = C4.extract_nodes(ves, sp, ADJ, VES)
    rows, lesions = C5.extract_case_rows(cl > 0, ves, sp, VES, nodes)
    s = {}; n_used = 0
    for r in rows:
        lm = lesions == r["lesion_mask_idx"]; vals = cl[lm]; vals = vals[vals > 0]
        if vals.size == 0:
            continue
        k = int(np.bincount(vals).argmax())
        names, p, _ = C5.predict_ranked(m["rf"], r, float(m["beta"]))
        if names is None:
            continue
        f = _pdet_feats(cl, k, ves, sp, best, headA, terr_d, n_cand)
        w = float(m["pdet"].predict_proba(np.array([f]))[0, 1]) if f is not None else 1.0
        n_used += 1
        for n, v in zip(names, p):
            L = N2I.get(n)
            if L is not None:
                s[L] = max(s.get(L, 0.0), w * float(v))
    fused = {L: (float(v) ** (1 - a)) * ((s.get(L, 0.0) + 1e-3) ** a) for L, v in best.items()}
    top_c = max(best, key=best.get); top_f = max(fused, key=fused.get)
    print(f"  [G-4b] 분기점 {len(nodes)}개(스켈 {st.get('n_skel')}) · 후보 rows {len(rows)} · 사용 {n_used} · "
          f"조 안 1위 {top_c}→{top_f} · {time.time()-t0:.1f}s", flush=True)
    return fused
