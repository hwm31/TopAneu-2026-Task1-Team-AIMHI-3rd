"""
대표본 확인 (보류→GPU 여유 시 실행): 6-fold OOF 검출 → 강화 rule 위치, coupled와 비교.
- 검출: stage3_oof6 방식 6-fold OOF (전 98 held-out 예측). per-patch cls 사용.
- 센터: stage3_centers_cache (사전 precompute, territory 재계산 회피).
- 배정: 클러스터 → 혈관SET(GT vessel, dilate)+pick_v3 → 위치. coupled(발화 patch loc태그) 비교.
- 목적: val15 B결과(강화 F1 0.25 vs coupled 0.16)가 대표본서 유지되는지.
Run: CUDA_VISIBLE_DEVICES=<free_gpu> python stage3_oof_pipeline.py [--epochs 60]
"""
import os as _os, sys as _sys                    # 계층화 후 import 경로 보정
_R = _os.path.dirname(_os.path.abspath(__file__))   # ★ 자립: lib/ 자신
_sys.path.insert(0, _R)          # ★ 자립: 필요한 모듈은 전부 lib/ 안에 복사돼 있다
import os, sys, json, time, argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
import config as C, data as D
import preprocess_dataset as PC
import stage3_pipeline as PL   # cluster/pick/candidates/dist 재사용
sys.path.insert(0, _R)
import model as M3

CACHE = os.path.join(C.WORK_DIR, "stage3_cand_cache_rc")   # --cache 로 교체 가능(등방 캐시 비교용)
CEN = os.path.join(C.WORK_DIR, "stage3_centers_cache")


def load_rc(cache=None):
    out = {}
    cache = cache or CACHE
    for f in sorted(os.listdir(cache)):
        if f.endswith(".npz"):
            d = np.load(os.path.join(cache, f), allow_pickle=True)
            out[str(d["case"])] = dict(x=d["x"], y=d["y"].astype(np.float32), loc=d["loc"].astype(int))
    return out


class DS(Dataset):
    """p_fg 비율로 양성 오버샘플. P2: hard 가 주어지면 음성 중 near-miss(동맥류 근처지만 정답 아님)를
    p_hard 비율로 뽑는다 (Di Noto 2023 의 음성 샘플 구성을 우리 구조로 옮긴 것)."""
    def __init__(self, X, Y, p_fg=0.5, hard=None, p_hard=0.0, hard_mm=20.0):
        self.X, self.Y, self.pos, self.p_fg = X, Y, np.where(Y == 1)[0], p_fg
        self.p_hard = p_hard
        neg = np.where(Y == 0)[0]
        if hard is not None and p_hard > 0:
            self.neg_hard = neg[hard[neg] < hard_mm]
            self.neg_easy = neg[hard[neg] >= hard_mm]
            if len(self.neg_hard) == 0 or len(self.neg_easy) == 0:
                self.p_hard = 0.0
        else:
            self.neg_hard = self.neg_easy = neg
    def __len__(self): return len(self.Y)
    def __getitem__(self, i):
        r = np.random.rand()
        if len(self.pos) and r < self.p_fg:
            i = int(np.random.choice(self.pos))
        elif self.p_hard > 0:
            pool = self.neg_hard if np.random.rand() < self.p_hard else self.neg_easy
            i = int(np.random.choice(pool))
        return torch.from_numpy(self.X[i].astype(np.float32)), torch.tensor(self.Y[i])


def fold_map(cases, cv5=False):
    """cv5=False: 옛 modality round-robin 6-fold (i%6, test 미제외 — 레거시 재현용).
    cv5=True: seg 와 동일한 5-fold CV(data.make_cv_folds, test 14 제외). test 케이스는 fold=-1(전 fold 제외)."""
    if cv5:
        folds = D.make_cv_folds(cases, 5, C.SEED)
        fold = {c.case_id: -1 for c in cases}            # 기본 -1 = test/미배정 (어느 fold 학습에도 안 씀)
        for f, (_, va) in enumerate(folds):
            for i in va:
                fold[cases[i].case_id] = f
        return fold
    fold = {}
    for mod in ("ct", "mr"):
        ids = sorted(c.case_id for c in cases if c.modality == mod)
        for i, cid in enumerate(ids):
            fold[cid] = i % 6
    return fold


def train_oof(DATA, cases, epochs, folds=range(6), dev="cuda", p_hard=0.0, hard_mm=20.0, cv5=False):
    fold = fold_map(cases, cv5)
    oof = {}
    for f in folds:
        tr = [c.case_id for c in cases if fold[c.case_id] not in (-1, f)]   # -1(test) 은 학습서 제외
        va = [c.case_id for c in cases if fold[c.case_id] == f]
        Xtr = np.concatenate([DATA[c]["x"] for c in tr]); Ytr = np.concatenate([DATA[c]["y"] for c in tr])
        Htr = np.concatenate([DATA[c]["hard"] for c in tr]) if p_hard > 0 else None
        pw = torch.tensor([min(50.0, (Ytr == 0).sum() / max(1, (Ytr == 1).sum()))], device=dev)
        net = M3.build(n_classes=1, in_ch=3, pool="max").to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        dl = DataLoader(DS(Xtr, Ytr, hard=Htr, p_hard=p_hard, hard_mm=hard_mm), batch_size=16, shuffle=True, num_workers=4, drop_last=True)
        net.train(); t0 = time.time()
        for ep in range(epochs):
            for x, y in dl:
                x, y = x.to(dev), y.to(dev); opt.zero_grad()
                with torch.autocast("cuda"):
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(1), y, pos_weight=pw)
                loss.backward(); opt.step()
            sch.step()
        net.eval()
        with torch.inference_mode():
            for c in va:
                X = torch.from_numpy(DATA[c]["x"].astype(np.float32)).to(dev)
                oof[c] = torch.sigmoid(net(X).squeeze(1)).float().cpu().numpy()
        print(f"  fold{f}: {len(tr)}/{len(va)} [{time.time()-t0:.0f}s]", flush=True)
    return oof


def load_centers(cid, cen_dir=None):
    d = np.load(os.path.join(cen_dir or CEN, cid + ".npz"), allow_pickle=True)
    sp_xyz = tuple(map(float, d["spacing"].tolist()))
    return d["centers"], d["loc"].astype(int), tuple(sp_xyz[::-1])   # 좌표는 (z,y,x) 이므로 spacing 도 뒤집어 씀


TAG = ""      # 실험 태그 (등방 캐시 결과가 기존 점수 파일을 덮어쓰지 않게)


def score_path(f):
    return C.res(f"stage3_oof_scores{TAG}_f{f}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--folds", default="all", help="이 프로세스가 학습할 fold (예: '0,1'). GPU 분산용")
    ap.add_argument("--cv5", action="store_true", help="앙상블 5-fold CV (seg 와 동일, test 14 제외). 미지정=레거시 i%%6 6-fold")
    ap.add_argument("--cache", default=None, help="patch 캐시 디렉토리 (기본 stage3_cand_cache_rc)")
    ap.add_argument("--centers", default=None, help="patch 중심 캐시 (크기별 실험이면 stage3_centers_sweep/<mm>)")
    ap.add_argument("--modality", default=None, choices=["ct", "mr"],
                    help="P1: 이 모달리티만으로 학습·평가 (fold 는 모달리티별 round-robin 이라 held-out 동일)")
    ap.add_argument("--tag", default="", help="점수/결과 파일 접미사 (예: _iso)")
    ap.add_argument("--p-hard", type=float, default=0.0,
                    help="P2: 음성 샘플 중 near-miss 비율 (0=기존, 0.5=절반을 동맥류 근처 음성으로)")
    ap.add_argument("--hard-mm", type=float, default=20.0, help="near-miss 기준 거리(mm)")
    ap.add_argument("--sweep-only", action="store_true",
                    help="학습 건너뛰고 저장된 fold별 점수를 합쳐 스윕만 (전 fold 완료 후 실행)")
    a = ap.parse_args()
    global TAG; TAG = a.tag
    DATA = load_rc(a.cache)
    cases = [c for c in D.discover_cases() if c.case_id in DATA]
    if a.modality:
        cases = [c for c in cases if c.modality == a.modality]
        print(f"[P1] 모달리티 분리: {a.modality} {len(cases)} 케이스만 학습·평가", flush=True)
    gt = {c.case_id: set(int(l) for l in c.aneurysm_locations) for c in cases}
    cen_dir = a.centers or CEN
    missing = [c.case_id for c in cases if not os.path.exists(os.path.join(cen_dir, c.case_id + ".npz"))]
    if missing:
        print(f"[중단] 센터 캐시 없음 {len(missing)}개: {missing[:5]}... precompute 먼저 완료 필요"); return

    if a.sweep_only:
        oof = {}
        for f in range(5 if a.cv5 else 6):
            if not os.path.exists(score_path(f)):
                print(f"[중단] fold{f} 점수 파일 없음 — 학습 미완료"); return
            oof.update({k: np.asarray(v, np.float32) for k, v in json.load(open(score_path(f))).items()})
        expect = len(cases) - (len(D.official_test_ids()) if a.cv5 else 0)   # cv5 는 test 14 제외(dev 84)
        if len(oof) != expect:
            print(f"[중단] OOF 점수 {len(oof)}개 != 기대 {expect}개(cv5={a.cv5})"); return
        cases = [c for c in cases if c.case_id in oof]        # cv5: 평가도 dev 84 만
        gt = {c.case_id: gt[c.case_id] for c in cases}
        print(f"fold별 점수 병합 완료: {len(oof)} cases (held-out 예측, cv5={a.cv5})", flush=True)
    else:
        nfold = 5 if a.cv5 else 6
        folds = list(range(nfold)) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
        print(f"OOF 대표본 파이프라인: {len(cases)} cases, epochs={a.epochs}, folds={folds}", flush=True)
        if a.p_hard > 0:                                  # 하드네거티브 거리 로드
            hd = os.path.join(C.WORK_DIR, "stage3_hardneg")
            for c in list(DATA):
                f = os.path.join(hd, c + ".npz")
                DATA[c]["hard"] = np.load(f)["dist_mm"] if os.path.exists(f) else np.full(len(DATA[c]["y"]), 1e9, np.float32)
            print(f"[P2] near-miss 음성 비율 p_hard={a.p_hard}, 기준 {a.hard_mm}mm", flush=True)
        oof = train_oof(DATA, cases, a.epochs, folds, p_hard=a.p_hard, hard_mm=a.hard_mm, cv5=a.cv5)
        for f in folds:                       # fold별로 따로 저장 (프로세스 병렬 → 파일 충돌 없음)
            fm = fold_map(cases, a.cv5)
            sub = {c: oof[c].tolist() for c in oof if fm[c] == f}
            json.dump(sub, open(score_path(f), "w"))
        print(f"OOF 점수 저장: folds {folds}", flush=True)
        if len(folds) != nfold:               # 분산 실행 — 스윕은 마지막에 --sweep-only 로
            print("일부 fold만 학습 — 전체 완료 후 --sweep-only 실행 필요"); return

    # 케이스별 센터/혈관 precompute
    cache = {}
    for cid in oof:
        cen, loc, sp = load_centers(cid, cen_dir)
        assert len(cen) == len(DATA[cid]["y"]), f"{cid} {len(cen)}vs{len(DATA[cid]['y'])}"
        vd = PC.load_cached(cid); ves = vd["vessel"].astype(np.int16)
        labc = {l: np.argwhere(ves == l) * np.asarray(sp) for l in range(1, 37) if (ves == l).any()}
        cache[cid] = (np.asarray(cen), loc, labc, np.asarray(sp), oof[cid])
    print("센터/혈관 로드 완료, 스윕 시작", flush=True)

    print("\ncoupled vs 강화 (OOF 대표본, GT vessel):")
    best = bestc = None      # 강화 최적 / coupled 최적을 따로 기록 (같은 스윕 안에서 공정 비교)
    for thr in [0.5, 0.7, 0.9]:
        for dil in [3, 5]:
            coup, deco, gts = [], [], []
            for cid, (cen, loc, labc, sp, sc) in cache.items():
                coup.append(set(int(loc[i]) for i in range(len(sc)) if sc[i] > thr))
                preds = set()
                for ctr in PL.cluster(cen, sc, thr, 12, sp):
                    cmm = ctr * sp
                    dcent = {l: float(np.min(np.linalg.norm(labc[l] - cmm, axis=1))) for l in labc}
                    S = set(l for l, dd in dcent.items() if dd <= dil)
                    p = PL.pick(PL.candidates(S), dcent)
                    if p > 0: preds.add(p)
                deco.append(preds); gts.append(gt[cid])
            rc, pc, fc, *_ = PL.prf(coup, gts)
            rd, pd_, fd, hd, td, pdd = PL.prf(deco, gts)
            print(f"  thr{thr} dil{dil}: coupled F1={fc:.3f} → 강화 F1={fd:.3f} "
                  f"(R{rd:.2f}/P{pd_:.2f}, {hd}/{td} 예측{pdd})", flush=True)
            if best is None or fd > best[0]: best = (fd, thr, dil, rd, pd_, fc)
            if bestc is None or fc > bestc[0]: bestc = (fc, thr, dil, rc, pc)
    print(f"\n★ best 강화 F1={best[0]:.3f} (thr{best[1]} dil{best[2]}, R{best[3]:.2f}/P{best[4]:.2f}) | 그때 coupled {best[5]:.3f}")
    print(f"  best coupled F1={bestc[0]:.3f} (thr{bestc[1]}, R{bestc[3]:.2f}/P{bestc[4]:.2f})  ← coupled 자기 최적")
    print("  비교: val15 B — 강화 0.25 / coupled 0.16 | ⚠ thr/dil 은 같은 98케이스에서 고른 값(선택 낙관 포함)")
    json.dump(dict(best_f1=best[0], thr=best[1], dil=best[2], recall=best[3], precision=best[4],
                   coupled=best[5], coupled_best=bestc[0], coupled_best_thr=bestc[1],
                   coupled_best_recall=bestc[3], coupled_best_precision=bestc[4], n_cases=len(cases)),
              open(C.res(f"stage3_oof_pipeline{TAG}.json"), "w"), indent=1)
    print("saved stage3_oof_pipeline.json")


if __name__ == "__main__":
    main()
