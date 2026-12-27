"""Stage-3 검출기 학습/평가 (v2, 공식 split). — 분할 정책 2026-08-02

1-fold(기본): 공식 `dataset_split.json` 의 train 292 로 학습, val 42 로 검증(점수 덤프).
--oof:        dev(train+val)를 환자단위 K분할 → 각 fold val 을 OOF 예측(=n-fold 평가), test 는 전 fold 제외.
--eval-test:  사용자가 명시 요청할 때만 test 83 점수도 덤프([test] 라벨로 별도 기록할 것).

지표(EXPERIMENT_LOG 0.6bis): patch 이진검출 **AUC** + thr별 P/R/MCC/F1. GT=containment(≥10복셀).
출력: `results/oof_scores/stage3_oof_scores<tag>_f<k>.json` (score_pipeline 이 그대로 읽는 형식)

Run: CUDA_VISIBLE_DEVICES=2,3 python experiments/stage3/stage3_train_v2.py --epochs 60 --tag _v2official
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.abspath(__file__))   # ★ 자립: lib/ 자신
_sys.path.insert(0, _R)          # ★ 자립: 필요한 모듈은 전부 lib/ 안에 복사돼 있다
import os, sys, json, time, math, argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
import config as C, data as D
sys.path.insert(0, _R)
import model as M3
from stage3_oof_pipeline import DS


def load_cache(cache_dir, ids):
    out = {}
    for cid in ids:
        p = os.path.join(cache_dir, cid + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        if len(d["y"]) == 0:
            continue
        out[cid] = dict(x=d["x"], y=d["y"].astype(np.float32), loc=d["loc"].astype(int))
    return out


def mcc(tp, tn, fp, fn):
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den > 0 else 0.0


def auc(s, y):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s), float); r[o] = np.arange(1, len(s) + 1)
    ss = s[o]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]: j += 1
        if j > i: r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    p = y == 1; npos = int(p.sum()); nneg = len(y) - npos
    return float((r[p].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")


def prat(s, y, t):
    pr = s >= t
    tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum())
    fn = int((~pr & (y == 1)).sum()); tn = int((~pr & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return dict(thr=t, precision=round(p, 4), recall=round(r, 4),
                f1=round(2 * p * r / (p + r), 4) if p + r else 0.0,
                mcc=round(mcc(tp, tn, fp, fn), 4), tp=tp, fp=fp, fn=fn)


def train(DATA, tr_ids, epochs, dev="cuda", lr=1e-3, bs=16, workers=4, log=print):
    Xtr = np.concatenate([DATA[c]["x"] for c in tr_ids if c in DATA])
    Ytr = np.concatenate([DATA[c]["y"] for c in tr_ids if c in DATA])
    pw = torch.tensor([min(50.0, (Ytr == 0).sum() / max(1, (Ytr == 1).sum()))], device=dev)
    log(f"  train patch {len(Ytr)} (양성 {int(Ytr.sum())} = {100*Ytr.mean():.1f}%) · pos_weight {float(pw):.1f}")
    net = M3.build(n_classes=1, in_ch=3, pool="max").to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    dl = DataLoader(DS(Xtr, Ytr), batch_size=bs, shuffle=True, num_workers=workers, drop_last=True)
    net.train(); t0 = time.time()
    for ep in range(epochs):
        tot = n = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad()
            with torch.autocast("cuda"):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(1), y, pos_weight=pw)
            loss.backward(); opt.step(); tot += float(loss); n += 1
        sch.step()
        if (ep + 1) % 10 == 0 or ep == 0:
            log(f"    ep {ep+1}/{epochs} loss {tot/max(1,n):.4f} [{time.time()-t0:.0f}s]")
    return net


@torch.inference_mode()
def predict(net, DATA, ids, dev="cuda", bs=64):
    net.eval(); out = {}
    for c in ids:
        if c not in DATA: continue
        X = DATA[c]["x"]; s = []
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs].astype(np.float32)).to(dev)
            s.append(torch.sigmoid(net(xb).squeeze(1)).float().cpu().numpy())
        out[c] = np.concatenate(s) if s else np.zeros(0, np.float32)
    return out


def pr_auc(s, y):
    """average precision (PR 곡선 아래 면적). 양성이 희소할 때 ROC-AUC 보다 정직하다."""
    o = np.argsort(-s); y = np.asarray(y)[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    prec = tp / np.maximum(1, tp + fp); rec = tp / max(1, y.sum())
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def report(scores, DATA, name, log=print, fracs=(0.05, 0.11, 0.14, 0.20)):
    """★ 2026-08-06: ROC-AUC 만 보면 안 된다(사용자 지적).
    실측: ROC-AUC 최고인 arm 이 end-to-end 조직자 MCC 최저였다. PR-AUC 도 end-to-end 와 순위상관 −0.03.
    → patch 지표는 **진단용**으로 전부 남기고, arm 선택은 반드시 조직자 채점으로 한다.
    또한 raw thr 은 모델마다 발화량이 11~65% 로 달라 비교 불가 → **발화 비율(frac)** 기준으로도 보고한다."""
    S = np.concatenate([scores[c] for c in scores]); Y = np.concatenate([DATA[c]["y"] for c in scores])
    r = dict(n_patch=int(len(S)), prevalence=round(float(Y.mean()), 4),
             auc=round(auc(S, Y), 4), pr_auc=round(pr_auc(S, Y), 4), thr0p5=prat(S, Y, 0.5),
             fired_at_0p5=round(float((S > 0.5).mean()), 4))
    r["pr_lift"] = round(r["pr_auc"] / max(1e-9, r["prevalence"]), 2)
    best = max((prat(S, Y, t) for t in np.arange(0.05, 0.96, 0.05)), key=lambda d: d["f1"])
    r["best_f1"] = best
    r["at_frac"] = {f"{f:.2f}": prat(S, Y, float(np.percentile(S, 100 * (1 - f)))) for f in fracs}
    log(f"  [{name}] patch {r['n_patch']} (양성 {100*r['prevalence']:.1f}%) · ROC-AUC {r['auc']} · "
        f"**PR-AUC {r['pr_auc']}** (lift {r['pr_lift']}x)")
    log(f"      thr0.5 (발화 {100*r['fired_at_0p5']:.0f}%) P{r['thr0p5']['precision']} R{r['thr0p5']['recall']} "
        f"MCC{r['thr0p5']['mcc']} F1{r['thr0p5']['f1']} · best-F1 {best['f1']} @thr{best['thr']:.2f}")
    for f in fracs:
        d = r["at_frac"][f"{f:.2f}"]
        log(f"      발화 상위 {100*f:>4.0f}%: P{d['precision']} R{d['recall']} F1{d['f1']} MCC{d['mcc']}")
    log("      ⚠️ 위는 전부 patch 수준 진단값. **arm 선택은 조직자 52-avg MCC 로만** 한다(S3-(x)).")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="stage3_cand_cache_v2_relax_icasplit")
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--tag", default="_v2official")
    ap.add_argument("--oof", action="store_true"); ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--eval-test", action="store_true", help="test 83 도 채점(명시 요청 시에만)")
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cache_dir = os.path.join(C.WORK_DIR, a.cache)
    cases = D.discover_cases()
    tr_i, va_i, te_i = D.split_indices(cases)
    tr = [cases[i].case_id for i in tr_i]; va = [cases[i].case_id for i in va_i]; te = [cases[i].case_id for i in te_i]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    print(f"[Stage-3 v2] cache={a.cache} · split train {len(tr)} / val {len(va)} / test {len(te)} · dev={dev}", flush=True)

    need = tr + va + (te if a.eval_test else [])
    DATA = load_cache(cache_dir, need)
    print(f"  캐시 로드 {len(DATA)}/{len(need)} 케이스 [{time.time()-t0:.0f}s]", flush=True)

    out = {"tag": a.tag, "n_train": len(tr), "n_val": len(va), "epochs": a.epochs}
    if a.oof:
        folds = D.make_oof_folds(cases, a.nfold, C.SEED)
        oof = {}
        for f, (tri, vai) in enumerate(folds):
            ftr = [cases[i].case_id for i in tri]; fva = [cases[i].case_id for i in vai]
            print(f"  fold {f}: train {len(ftr)} / val {len(fva)}", flush=True)
            net = train(DATA, ftr, a.epochs, dev, bs=a.bs, workers=a.workers)
            sc = predict(net, DATA, fva, dev)
            json.dump({k: v.tolist() for k, v in sc.items()}, open(C.res(f"stage3_oof_scores{a.tag}_f{f}.json"), "w"))
            oof.update(sc)
        out["oof"] = report(oof, DATA, "OOF(dev)")
    else:
        net = train(DATA, tr, a.epochs, dev, bs=a.bs, workers=a.workers)
        sc_va = predict(net, DATA, va, dev)
        json.dump({k: v.tolist() for k, v in sc_va.items()}, open(C.res(f"stage3_oof_scores{a.tag}_f0.json"), "w"))
        out["val"] = report(sc_va, DATA, "val 42")
        torch.save(net.state_dict(), os.path.join(C.WORK_DIR, f"models_stage3{a.tag}.pth"))
        if a.eval_test:
            sc_te = predict(net, DATA, te, dev)
            json.dump({k: v.tolist() for k, v in sc_te.items()}, open(C.res(f"stage3_oof_scores{a.tag}_test.json"), "w"))
            out["test"] = report(sc_te, DATA, "[test] 83")
    json.dump(out, open(C.res(f"stage3_train{a.tag}.json"), "w"), indent=1)
    print(f"saved stage3_train{a.tag}.json  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
