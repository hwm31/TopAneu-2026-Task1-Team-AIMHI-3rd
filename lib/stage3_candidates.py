"""
Phase 0 — Stage-3 candidate-patch DESIGN VALIDATION on CLEAN (GT) inputs.

The prior stage3_exp framed Stage-3 as ONE whole-CoW input -> 51-way multi-label classification, which
was data-starved (top1 0.13 < prior 0.18) because 50 classes over 98 cases is long-tailed. The candidate
reframe: per case, make ONE patch per anatomically-present location TERRITORY (Stage-2.5), and a single
BINARY detector answers "aneurysm here?" for each -> the location is GIVEN by which territory we cropped,
so the long tail collapses (98 cases -> ~4900 patches, ~2.6% positive) and one shared model sees them all.

This file builds the candidate patches + labels and caches them. Phase 0 uses GT vessel seg (clean input
= design CEILING). Channels: [image, GT-vessel-binary, GT-vessel-seg/36]. Label = 1 iff a GT aneurysm is
assigned to that location (case.aneurysm_locations). Union of yes-patches = predicted location set.

Run (CPU; parallel-safe with GPU training):  python stage3_candidates.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os, sys, time, json
import numpy as np
from scipy import ndimage
import config as C
import data as D
import preprocess_dataset as PC
import stage25_locations as S25

PATCH = (64, 64, 64)
CACHE = os.path.join(C.WORK_DIR, "stage3_cand_cache")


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
    if (over <= 1).all():
        return [np.array(ndimage.center_of_mass(terr))]
    ax = int(np.argmax(over)); p = patch[ax]; stride = max(1, p // 2)
    centers, pos = [], int(lo[ax])
    while True:
        c0, c1 = pos, min(pos + p, int(hi[ax]))
        sl = [slice(None)] * 3; sl[ax] = slice(c0, c1)
        sub = np.zeros_like(terr); sub[tuple(sl)] = terr[tuple(sl)]
        if sub.sum() > 0:
            ctr = np.array(ndimage.center_of_mass(sub)); ctr[ax] = pos + p / 2.0
            centers.append(ctr)
        if c1 >= int(hi[ax]):
            break
        pos += stride
    return centers


def case_candidates(c, ves=None, recenter=False, relax=False):
    """Candidates for one case. `ves` overrides GT vessel (for later OOF-prediction inputs).
    recenter=True: tile long territories + label by CONTAINMENT (patch has aneurysm voxels), removing
    the empty-positive defect. recenter=False: legacy (1 centroid patch/loc, label by location).
    Returns list of {loc, label, x(3,64,64,64) f16, seg}."""
    d = PC.load_cached(c.case_id)
    img = d["image"].astype(np.float32)
    if ves is None:
        ves = d["vessel"].astype(np.int16)                       # Phase 0: clean GT vessel seg
    spacing = tuple(map(float, d["spacing"].tolist()))
    pos_locs = set(int(l) for l in c.aneurysm_locations)         # GT aneurysm location set
    aneur = (d["location"].astype(np.int16) > 0).astype(np.float32)   # aneurysm voxel mask (seg target)
    vbin = (ves > 0).astype(np.float32)
    vseg = ves.astype(np.float32) / 36.0
    out = []
    for loc in range(1, S25.N_LOC + 1):
        terr = S25.territory(loc, ves, spacing, relax=relax)
        if terr.sum() < 5:                                       # vessels for this location absent
            continue
        centers = tile_centers(terr, PATCH) if recenter else [ndimage.center_of_mass(terr)]
        for ctr in centers:
            seg = _crop(aneur, ctr, PATCH).astype(np.int8)       # aneurysm voxels inside this patch
            if recenter:
                label = 1 if int(seg.sum()) >= MIN_ANEUR_VOX else 0   # containment-based (no empty positives)
            else:
                label = 1 if loc in pos_locs else 0                   # legacy location-based
            x = np.stack([_crop(img, ctr, PATCH), _crop(vbin, ctr, PATCH), _crop(vseg, ctr, PATCH)]).astype(np.float16)
            out.append({"loc": loc, "label": label, "x": x, "seg": seg, "ctr": np.asarray(ctr, float)})
    return out, spacing


_G = {}


def _pred_vessel(cid):
    """예측혈관 소스(_G['pv_dir'])에서 vessel 로드.

    ⚠️ 2026-08-10: 파일이 없을 때 **조용히 제공혈관으로 폴백**하던 동작을 막았다.
       dev334 예측혈관 캐시를 만들다가 예측혈관이 없는 **test 78례가 GT 혈관으로 생성되어**
       "predves" 캐시에 섞였다(적발 후 삭제). 혈관 소스가 섞인 캐시는 어떤 비교도 무효로 만든다.
       → pv_dir 을 지정했는데 파일이 없으면 **그 케이스를 건너뛴다**(에러로 알린다).
    """
    pv = _G.get("pv_dir")
    if not pv: return None
    p = os.path.join(pv, cid + ".npz")
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"예측혈관 없음: {cid} — pv_dir 지정 시 제공혈관 폴백 금지(혈관 소스 혼입 방지). "
            f"--split 으로 대상을 좁히거나 예측혈관을 먼저 생성할 것")
    return np.load(p)["vessel"].astype(np.int16)


def _build_one(c):
    """멀티프로세싱 워커: 케이스 1개의 후보 캐시를 쓰고 요약행을 돌려준다."""
    cache, recenter = _G["cache"], _G["recenter"]
    out = os.path.join(cache, c.case_id + ".npz")
    if os.path.exists(out) and not _G["overwrite"]:
        d = np.load(out, allow_pickle=True)
        y = np.asarray(d["y"]); loc = np.asarray(d["loc"])
        pos_locs = set(int(l) for l in c.aneurysm_locations)
        got = set(int(l) for l, yy in zip(loc, y) if yy == 1)
        return {"case": c.case_id, "mod": c.modality, "n_cand": int(len(y)), "n_pos": int(y.sum()),
                "gt_locs": sorted(pos_locs), "missed": sorted(pos_locs - got), "cached": True}
    cands, spacing = case_candidates(c, ves=_pred_vessel(c.case_id), recenter=recenter,
                                     relax=_G.get("relax", False))
    pos_locs = set(int(l) for l in c.aneurysm_locations)
    got = set(int(cc["loc"]) for cc in cands if cc["label"] == 1)
    if not cands:                      # 혈관 마스크가 사실상 비어 territory 가 하나도 안 생기는 케이스
        np.savez_compressed(out, x=np.zeros((0, 3) + PATCH, np.float16), y=np.zeros((0,), np.float32),
                            loc=np.zeros((0,), np.int16), seg=np.zeros((0,) + PATCH, np.int8),
                            modality=c.modality, case=c.case_id,
                            gt_locs=np.array(sorted(pos_locs), np.int16),
                            centers=np.zeros((0, 3), np.float32), spacing=np.asarray(spacing, np.float32))
        return {"case": c.case_id, "mod": c.modality, "n_cand": 0, "n_pos": 0,
                "gt_locs": sorted(pos_locs), "missed": sorted(pos_locs), "cached": False, "empty": True}
    X = np.stack([cc["x"] for cc in cands]); y = np.array([cc["label"] for cc in cands], np.float32)
    loc = np.array([cc["loc"] for cc in cands], np.int16); SEG = np.stack([cc["seg"] for cc in cands])
    tmp = out + ".tmp.npz"
    # centers/spacing 도 저장 → 별도 centers 캐시(케이스당 territory 재산출, 수 시간) 불필요.
    np.savez_compressed(tmp, x=X, y=y, loc=loc, seg=SEG, modality=c.modality, case=c.case_id,
                        gt_locs=np.array(sorted(pos_locs), np.int16),
                        centers=np.stack([cc["ctr"] for cc in cands]),
                        spacing=np.asarray(spacing, np.float32))
    os.replace(tmp, out)
    return {"case": c.case_id, "mod": c.modality, "n_cand": len(cands), "n_pos": int(y.sum()),
            "gt_locs": sorted(pos_locs), "missed": sorted(pos_locs - got), "cached": False}


def main():
    import argparse
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--recenter", action="store_true", help="tile long territories + containment labels")
    ap.add_argument("--np", type=int, default=1, help=">1 이면 멀티프로세싱 (v2 417례용)")
    ap.add_argument("--out-dir", default=None, help="캐시 디렉토리 직접 지정 (기본 stage3_cand_cache[_rc])")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--pred-vessel", default="", help="예측혈관 npz 디렉토리(비우면 제공혈관 사용)")
    ap.add_argument("--relax", action="store_true",
                    help="territory 완화: 엄격 규칙이 빈 마스크면 주혈관 전체로 폴백(S25-(ad)). "
                         "탐침: 라벨커버 88.6→97.7%%, headB 상한 79.5→86.4%%, patch 67→71/례")
    ap.add_argument("--cases", nargs="*", default=None, help="특정 케이스만")
    ap.add_argument("--split", default="", choices=["", "train", "val", "test"], help="공식 split 만 처리")
    a = ap.parse_args()
    cache = a.out_dir or (CACHE + "_rc" if a.recenter else CACHE)
    stats_f = "stage3_cand_stats_rc.json" if a.recenter else "stage3_cand_stats.json"
    os.makedirs(cache, exist_ok=True)
    cases = D.discover_cases()
    if a.split:
        tr, va, te = D.split_indices(cases)
        cases = [cases[i] for i in {"train": tr, "val": va, "test": te}[a.split]]
    if a.cases:
        cases = [c for c in cases if c.case_id in set(a.cases)]
    src = "예측혈관" if a.pred_vessel else "제공혈관"
    print(f"building Stage-3 candidates ({src}, recenter={a.recenter}) for {len(cases)} cases -> {cache}", flush=True)
    t0 = time.time()
    n_cand = n_pos = 0
    miss_aneu = 0       # GT aneurysms not captured by ANY positive patch -> hard ceiling loss
    rows = []
    if a.np > 1:
        _G.update(cache=cache, recenter=a.recenter, overwrite=a.overwrite,
                  pv_dir=(os.path.join(C.WORK_DIR, a.pred_vessel) if a.pred_vessel else ""),
                  relax=a.relax)
        with Pool(a.np) as pool:
            for k, r in enumerate(pool.imap_unordered(_build_one, cases)):
                rows.append(r); n_cand += r["n_cand"]; n_pos += r["n_pos"]; miss_aneu += len(r["missed"])
                if (k + 1) % 25 == 0:
                    print(f"  {k+1}/{len(cases)}  ({time.time()-t0:.0f}s)", flush=True)
        n_gt = sum(len(set(int(l) for l in c.aneurysm_locations)) for c in cases)
        print("\n" + "=" * 60)
        print(f"cases={len(cases)}  candidates={n_cand}  positive patches={n_pos} ({100*n_pos/max(1,n_cand):.1f}%)  "
              f"avg cand/case={n_cand/len(cases):.1f}")
        print(f"GT-location capture: {n_gt-miss_aneu}/{n_gt} ({100*(n_gt-miss_aneu)/max(1,n_gt):.1f}%) | {miss_aneu} missed")
        json.dump({"n_cand": n_cand, "n_pos": n_pos, "miss": miss_aneu, "recenter": a.recenter, "rows": rows},
                  open(C.res(stats_f), "w"), indent=1)
        print(f"saved cache -> {cache}")
        return
    for k, c in enumerate(cases):
        cands, _sp = case_candidates(c, recenter=a.recenter)
        pos_locs = set(int(l) for l in c.aneurysm_locations)
        # coverage: a GT location is captured if some patch of that loc is positive (recenter=containment)
        pos_patch_locs = set(int(cc["loc"]) for cc in cands if cc["label"] == 1)
        miss = pos_locs - pos_patch_locs
        miss_aneu += len(miss)
        X = np.stack([cc["x"] for cc in cands])
        y = np.array([cc["label"] for cc in cands], np.float32)
        loc = np.array([cc["loc"] for cc in cands], np.int16)
        SEG = np.stack([cc["seg"] for cc in cands])              # (N,64,64,64) int8 aneurysm target
        np.savez_compressed(os.path.join(cache, c.case_id + ".npz"),
                            x=X, y=y, loc=loc, seg=SEG, modality=c.modality, case=c.case_id,
                            gt_locs=np.array(sorted(pos_locs), np.int16))   # true GT locations for eval
        n_cand += len(cands); n_pos += int(y.sum())
        rows.append({"case": c.case_id, "mod": c.modality, "n_cand": len(cands),
                     "n_pos": int(y.sum()), "gt_locs": sorted(pos_locs), "missed": sorted(miss)})
        if miss:
            print(f"  [miss] {c.case_id[:26]} GT locs {sorted(pos_locs)} not captured {sorted(miss)}", flush=True)
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(cases)}  ({time.time()-t0:.0f}s)", flush=True)
    n_gt = sum(len(set(int(l) for l in c.aneurysm_locations)) for c in cases)
    print("\n" + "=" * 60)
    print(f"cases={len(cases)}  candidates={n_cand}  positive patches={n_pos} ({100*n_pos/n_cand:.1f}%)  "
          f"avg cand/case={n_cand/len(cases):.1f}")
    print(f"GT-location capture: {n_gt-miss_aneu}/{n_gt} ({100*(n_gt-miss_aneu)/n_gt:.1f}%) | {miss_aneu} missed")
    json.dump({"n_cand": n_cand, "n_pos": n_pos, "miss": miss_aneu, "recenter": a.recenter, "rows": rows},
              open(os.path.join(C.WORK_DIR, stats_f), "w"), indent=1)
    print(f"saved cache -> {cache}")


if __name__ == "__main__":
    main()
