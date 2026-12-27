"""
nnU-Net-style preprocessing cache: preprocess ONCE (crop -> foreground-normalize -> resample to
per-modality target spacing) and save to disk, then training samples patches from the cache.

Each case -> preprocessed/<case_id>.npz  with:
  image (float16, normalised+resampled), vessel (int8), location (int8),
  loc_multihot (float32), modality, spacing (target, xyz), meta.

CLI:
  python preprocess_dataset.py            # preprocess ALL 98 cases
  python preprocess_dataset.py --only 6   # first 6 cases (quick)
  python preprocess_dataset.py --cases topaneu_center4_ct_002 ...   # specific cases
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os, sys, argparse, json
import numpy as np

import config as C
import data as D
import pipeline as P


def cache_path(case_id: str) -> str:
    return os.path.join(C.CACHE_DIR, case_id + ".npz")


def is_cached(case_id: str) -> bool:
    return os.path.exists(cache_path(case_id))


def preprocess_case_to_cache(case: "D.Case", overwrite: bool = False):
    """Preprocess one case and write its .npz. Returns (path, did_work)."""
    p = cache_path(case.case_id)
    if os.path.exists(p) and not overwrite:
        return p, False
    vol, spacing = D.load_volume(case.image)
    vessel, _ = D.load_volume(case.vessel)
    location, _ = D.load_volume(case.location)
    img, [ves, loc], tgt, meta = P.preprocess_case(vol, spacing, case.modality, masks=[vessel, location])
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    tmp = p + ".tmp.npz"
    np.savez_compressed(
        tmp,
        image=img.astype(np.float16),
        vessel=ves.astype(np.int8),
        location=loc.astype(np.int8),
        loc_multihot=D.location_multihot(case).astype(np.float32),
        modality=np.array(case.modality),
        spacing=np.array(tgt, dtype=np.float32),
        meta=np.array(json.dumps(meta)),
    )
    os.replace(tmp, p)                     # atomic
    return p, True


def load_cached(case_id: str) -> dict:
    d = np.load(cache_path(case_id), allow_pickle=True)
    out = {k: d[k] for k in d.files}
    out["modality"] = str(out["modality"])
    return out


def ensure_cached(cases, overwrite: bool = False, verbose: bool = True):
    """Preprocess+cache any of `cases` not yet on disk. Returns count of newly written."""
    n = 0
    for i, c in enumerate(cases):
        _, did = preprocess_case_to_cache(c, overwrite=overwrite)
        n += int(did)
        if verbose and did:
            print(f"  [{i+1}/{len(cases)}] cached {c.case_id}")
    return n


def _worker(args):
    """멀티프로세싱용: (case, overwrite) -> (case_id, did_work, error)."""
    case, overwrite = args
    try:
        _, did = preprocess_case_to_cache(case, overwrite=overwrite)
        return case.case_id, bool(did), None
    except Exception as e:                       # 한 케이스 실패가 전체를 죽이지 않게
        return case.case_id, False, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, default=None, help="first N cases only")
    ap.add_argument("--cases", nargs="*", default=None, help="specific case ids")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--np", type=int, default=1, help=">1 이면 멀티프로세싱 (v2 417례용)")
    a = ap.parse_args()
    cases = D.discover_cases()
    if a.cases:
        cases = [c for c in cases if c.case_id in set(a.cases)]
    elif a.only:
        cases = cases[: a.only]
    print(f"[{C.DATASET_VERSION}] preprocessing {len(cases)} cases -> {C.CACHE_DIR}", flush=True)
    print(f"  target spacing = {C.TARGET_SPACING_XYZ}", flush=True)
    if a.np <= 1:
        n = ensure_cached(cases, overwrite=a.overwrite)
        print(f"done: {n} newly cached, {len(cases)-n} already present")
        return
    import time
    from multiprocessing import Pool
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    t0 = time.time(); n = 0; errs = []
    with Pool(a.np) as pool:
        for i, (cid, did, err) in enumerate(pool.imap_unordered(_worker, [(c, a.overwrite) for c in cases])):
            n += int(did)
            if err: errs.append((cid, err))
            if (i + 1) % 25 == 0 or i + 1 == len(cases):
                print(f"  [{i+1}/{len(cases)}] new={n} err={len(errs)} [{time.time()-t0:.0f}s]", flush=True)
    print(f"done: {n} newly cached, {len(cases)-n-len(errs)} already present, {len(errs)} errors")
    for cid, e in errs[:20]: print(f"  ERROR {cid}: {e}")


if __name__ == "__main__":
    main()
