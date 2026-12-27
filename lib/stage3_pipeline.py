"""
B: 실검출 + 강화 rule 통합 (fold-0 val15, GT vessel). 빠른 재작성.
검출(저장 cls) → cls>thr patch 공간 클러스터 → 클러스터 중심에서 혈관 라벨별 거리(precompute) →
혈관 SET(<=dilate_mm)+거리기반 pick → 위치. coupled와 비교.
최적화: 케이스당 혈관 라벨 좌표 1번 계산, 거리는 min-norm.
"""
import os as _os, sys as _sys                    # 계층화 후 import 경로 보정
_R = _os.path.dirname(_os.path.abspath(__file__))   # ★ 자립: lib/ 자신
_sys.path.insert(0, _R)          # ★ 자립: 필요한 모듈은 전부 lib/ 안에 복사돼 있다
import os, json, numpy as np
from scipy import ndimage
from collections import defaultdict
import config as C, data as D
import preprocess_dataset as PC
import stage25_locations as S25
import stage3_candidates as S3C


def centers_of(cid):
    d = PC.load_cached(cid); ves = d["vessel"].astype(np.int16)
    sp = tuple(map(float, d["spacing"].tolist()))          # (x,y,z) — S25.territory 가 요구하는 순서
    spz = np.asarray(sp)[::-1]                              # (z,y,x) — 배열 축 순서. 좌표×spacing 은 이걸 써야 함
    cen, loc = [], []
    for L in range(1, S25.N_LOC + 1):
        terr = S25.territory(L, ves, sp)
        if terr.sum() < 5: continue
        for ctr in S3C.tile_centers(terr, S3C.PATCH):
            cen.append(np.asarray(ctr, float)); loc.append(L)
    # 케이스당 혈관 라벨 좌표(mm) precompute
    labc = {}
    for l in range(1, 37):
        idx = np.argwhere(ves == l)
        if len(idx):
            labc[l] = idx * spz
    return np.array(cen), np.array(loc), labc, spz


def cluster(cen, sc, thr, R_mm, sp):
    idx = [i for i in np.argsort(-sc) if sc[i] > thr]
    used = set(); out = []
    for i in idx:
        if i in used: continue
        mem = [j for j in idx if j not in used and np.linalg.norm((cen[j] - cen[i]) * sp) <= R_mm]
        used |= set(mem)
        w = sc[mem]; out.append((cen[mem] * w[:, None]).sum(0) / w.sum())
    return out


def dist_to_labels(dcent, labels):
    ds = [dcent[l] for l in labels if l in dcent]
    return min(ds) if ds else 1e9


def pick(cand, dcent):
    """distance 기반 arc-length 픽 (assignv2 pick_v3와 동일 로직, precompute 거리 사용)."""
    if not cand: return 0
    if len(cand) == 1: return next(iter(cand))
    PEN = S25.PICK_PENALTY                       # 배포 기본 = legacy (0/2/1/4). SA-(v2c) 원복
    def sc(L):
        r = S25.RULES[L]
        if r[0] == "junction":
            # v2 M1 접합 쌍(47/49·48/50)은 규칙이 동일해 점수가 반드시 동점 → 다수 클래스(원위)로 결정적 타이브레이크.
            # 진짜 판정은 호출부에서 S25.m1_resolve_point(호길이)로 한다.
            tie = -1e-3 if L in getattr(S25, "M1_PAIR_LOCS", ()) and L in (47, 48) else 0.0
            return -max(dist_to_labels(dcent, r[1]), dist_to_labels(dcent, r[2])) - PEN["junction"] + tie
        if r[0] == "terminus":
            return -dist_to_labels(dcent, r[1]) - PEN["terminus"]
        anch = S25.ANCHOR.get(L)
        if anch:
            return -dist_to_labels(dcent, anch) - PEN["trunk_anchor"]
        return -dist_to_labels(dcent, r[1]) - PEN["trunk_plain"]
    return max(cand, key=sc)


def candidates(S):
    out = set()
    for L, r in S25.RULES.items():
        if r[0] == "trunk":
            if set(r[1]) & S: out.add(L)
        elif r[0] == "junction":
            if (set(r[1]) & S) and (set(r[2]) & S): out.add(L)
        elif r[0] == "terminus":
            if set(r[1]) & S: out.add(L)
    return out


def prf(preds, gts):
    hit = tot = pd_ = 0
    for p, g in zip(preds, gts):
        hit += len(p & g); tot += len(g); pd_ += len(p)
    r = hit / max(1, tot); pr = hit / max(1, pd_)
    return r, pr, (2 * r * pr / (r + pr) if r + pr else 0), hit, tot, pd_


def main():
    rows = json.load(open(C.res("stage3_eval_rc.json")))["rows"]
    byc = defaultdict(list)
    for r in rows: byc[r["case"]].append(r)
    gt = {c.case_id: set(int(l) for l in c.aneurysm_locations) for c in D.discover_cases()}
    cache = {}
    for cid in byc:
        cen, loc, labc, sp = centers_of(cid)
        assert len(cen) == len(byc[cid])
        cache[cid] = (cen, loc, labc, sp, np.array([r["cls"] for r in byc[cid]]))
    print(f"val {len(byc)} cases precompute OK", flush=True)

    print("\nB: 실검출+강화rule (fold-0 val15, GT vessel). thr×R×dilate:")
    best = None
    for thr in [0.5, 0.7, 0.9]:
        for R in [12]:
            for dil in [3, 5]:
                coup, deco, gts = [], [], []
                for cid, (cen, loc, labc, sp, sc) in cache.items():
                    coup.append(set(int(loc[i]) for i in range(len(sc)) if sc[i] > thr))
                    preds = set()
                    for ctr in cluster(cen, sc, thr, R, sp):
                        cmm = ctr * sp
                        dcent = {l: float(np.min(np.linalg.norm(labc[l] - cmm, axis=1))) for l in labc}
                        S = set(l for l, dd in dcent.items() if dd <= dil)
                        p = pick(candidates(S), dcent)
                        if p > 0: preds.add(p)
                    deco.append(preds); gts.append(gt[cid])
                rc, pc, fc, *_ = prf(coup, gts)
                rd, pd_, fd, hd, td, pdd = prf(deco, gts)
                print(f"  thr{thr} R{R} dil{dil}: coupled F1={fc:.2f} → 강화 F1={fd:.2f} "
                      f"(R{rd:.2f}/P{pd_:.2f}, 맞춘{hd}/{td} 예측{pdd})", flush=True)
                if best is None or fd > best[0]:
                    best = (fd, thr, R, dil, rd, pd_)
    print(f"\n★ best 강화: F1={best[0]:.2f} (thr{best[1]} R{best[2]} dil{best[3]}, R{best[4]:.2f}/P{best[5]:.2f})")
    print("  비교: coupled top-K F1 0.29(val15)/0.06~0.11(OOF) | GT천장 강화rule exact 47.8%")
    json.dump(dict(best_f1=best[0], thr=best[1], R=best[2], dil=best[3], recall=best[4], precision=best[5]),
              open(C.res("stage3_pipeline.json"), "w"), indent=1)
    print("saved stage3_pipeline.json")


if __name__ == "__main__":
    main()
