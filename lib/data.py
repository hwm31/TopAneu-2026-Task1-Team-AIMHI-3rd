"""
Data discovery, per-case metadata, geometry pairing checks, and stratified K-fold split.
Kept light: only location_jsons (tiny) are parsed for every case; volumes are loaded lazily.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os, re, json, glob
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

import config as C


@dataclass
class Case:
    case_id: str
    center: str
    modality: str            # "ct" | "mr"
    image: str
    vessel: str
    location: str
    type: str
    location_json: str
    aneurysm_locations: List[int] = field(default_factory=list)  # from location_jsons
    patient_id: str = ""     # v2: 종단 스캔(_1/_2/_3)은 같은 환자 → split·fold 는 환자 단위로 묶어야 함
    timepoint: Optional[int] = None

    @property
    def n_aneurysms(self) -> int:
        return len(self.aneurysm_locations)


# v2 부터 종단 스캔 접미사(_1/_2/_3)가 붙는다: topaneu_center4_ct_020_2
_CASE_RE = re.compile(r"^topaneu_(?P<center>center\d+)_(?P<mod>mr|ct)_(?P<cid>\d+)(?:_(?P<tp>\d+))?$")


def _case_id_from_image(path: str) -> Optional[str]:
    base = os.path.basename(path)
    if not base.endswith(C.IMAGE_SUFFIX):
        return None
    return base[: -len(C.IMAGE_SUFFIX)]


def discover_cases() -> List[Case]:
    """Find every case and pair image <-> 3 masks <-> json. Raises if a pair is missing."""
    cases: List[Case] = []
    for img in sorted(glob.glob(os.path.join(C.IMAGES_DIR, f"*{C.IMAGE_SUFFIX}"))):
        cid = _case_id_from_image(img)
        m = _CASE_RE.match(cid or "")
        if not m:
            raise ValueError(f"Unexpected case id: {cid}")
        vessel = os.path.join(C.VESSEL_DIR,   cid + C.MASK_SUFFIX)
        loc    = os.path.join(C.LOCATION_DIR, cid + C.MASK_SUFFIX)
        typ    = os.path.join(C.TYPE_DIR,     cid + C.MASK_SUFFIX)
        js     = os.path.join(C.LOCATION_JSON_DIR, cid + ".json")
        # non-destructive L/R fix (2026-07-21): prefer corrected location mask/json if present.
        # v2 에서는 C.CORRECTED_DIR="" 이라 이 블록이 비활성(공식 라벨만 사용).
        if C.CORRECTED_DIR:
            cloc = os.path.join(C.CORRECTED_DIR, "location_masks", cid + C.MASK_SUFFIX)
            cjs  = os.path.join(C.CORRECTED_DIR, "location_jsons", cid + ".json")
            if os.path.exists(cloc):
                loc = cloc
            if os.path.exists(cjs):
                js = cjs
        for p, tag in [(vessel, "vessel"), (loc, "location"), (typ, "type"), (js, "json")]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"[{cid}] missing {tag}: {p}")
        aneu = []
        try:
            aneu = json.load(open(js)).get("locations", []) or []
        except Exception as e:
            raise ValueError(f"[{cid}] bad location json: {e}")
        tp = m["tp"]
        cases.append(Case(cid, m["center"], m["mod"], img, vessel, loc, typ, js, list(map(int, aneu)),
                          patient_id=f"topaneu_{m['center']}_{m['mod']}_{m['cid']}",
                          timepoint=int(tp) if tp else None))
    return cases


# ------------------------------------------------------------------ volume IO (lazy, only when needed)
def load_volume(path):
    """Return (np.ndarray [z,y,x], spacing (x,y,z)). Uses SimpleITK."""
    import SimpleITK as sitk
    itk = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(itk), itk.GetSpacing()


def geometry_matches(case: Case) -> dict:
    """Load image + 3 masks headers only and check shape/spacing agreement. Returns a report dict."""
    import SimpleITK as sitk
    def hdr(p):
        r = sitk.ImageFileReader(); r.SetFileName(p); r.ReadImageInformation()
        return tuple(r.GetSize()), tuple(round(s, 4) for s in r.GetSpacing())
    ref = hdr(case.image)
    rep = {"case": case.case_id, "ref_size": ref[0], "ref_spacing": ref[1], "ok": True, "mismatch": []}
    for tag, p in [("vessel", case.vessel), ("location", case.location), ("type", case.type)]:
        s = hdr(p)
        if s != ref:
            rep["ok"] = False
            rep["mismatch"].append((tag, s))
    return rep


# ------------------------------------------------------------------ stratified K-fold (ensemble folds)
def location_group(case: "Case") -> str:
    """Coarse aneurysm territory from the location name prefix: 1.x posterior, 2.x PCA, 3.x ICA,
    4.x ACA/Acom, 5.x MCA. Per-LOCATION stratification is impossible (29 active classes, many n=1;
    2.x has a single case in the whole dataset), so we stratify on this 5-way territory instead."""
    import json as _json
    global _LOC_GRP
    try:
        _LOC_GRP
    except NameError:
        names = _json.load(open(C.LOCATION_MAP))["labels"]
        _LOC_GRP = {i: nm.split()[0].split("-")[-1].split(".")[0] for nm, i in names.items() if i != 0}
    gs = sorted({_LOC_GRP[l] for l in case.aneurysm_locations if l in _LOC_GRP})
    return gs[0] if gs else "?"                      # primary territory


def make_folds(cases: List[Case], n_folds: int = C.N_FOLDS, seed: int = C.SEED, official_fold0: bool = True):
    """Return list of (train_idx, val_idx), stratified by (modality x location territory).

    Round-robin dealing inside each stratum rather than StratifiedKFold: the smallest cell has a
    single case (('mr','1.x')), which StratifiedKFold cannot split. Dealing spreads every cell as
    evenly as possible and degrades gracefully to "put it in one fold" for n=1.
    The same split is reused by every stage, so Stage-3 never sees a case its Stage-1/2 inputs
    were trained on.
    """
    rng = np.random.RandomState(seed)
    strata = {}
    for i, c in enumerate(cases):
        strata.setdefault((c.modality, location_group(c)), []).append(i)
    assign = np.zeros(len(cases), dtype=int)
    for k in sorted(strata):
        idx = np.array(strata[k]); rng.shuffle(idx)
        # deal into folds, starting at a stratum-dependent offset so small cells don't all land in fold 0
        off = rng.randint(n_folds)
        for j, ci in enumerate(idx):
            assign[ci] = (j + off) % n_folds
    folds = [((np.where(assign != f)[0]).tolist(), (np.where(assign == f)[0]).tolist())
             for f in range(n_folds)]
    # fold-0 = canonical corrected split (train 69 / val 15, test 14 held-out). 무조건 이 split 사용.
    if official_fold0 and os.path.exists(C.FOLD0_SPLIT):   # False = round-robin fold-0 (baseline A 재현용)
        sp = json.load(open(C.FOLD0_SPLIT))["split_ids"]
        id2idx = {c.case_id: i for i, c in enumerate(cases)}
        folds[0] = ([id2idx[x] for x in sp["train"] if x in id2idx],
                    [id2idx[x] for x in sp["val"]   if x in id2idx])   # test excluded
    return folds


def official_test_ids():
    """dataset_split_fold0.json 의 test 14 케이스 ID (공유 홀드아웃). 파일 없으면 빈 집합."""
    if os.path.exists(C.FOLD0_SPLIT):
        return set(json.load(open(C.FOLD0_SPLIT))["split_ids"].get("test", []))
    return set()


def make_cv_folds(cases: List[Case], n_folds: int = 5, seed: int = C.SEED):
    """앙상블용 K-fold CV (기본 5-fold). **dataset_split_fold0.json 의 test 14 케이스를 전부 제외**
    (= 전 fold 공유 홀드아웃) 하고, 남은 dev(98-14=84) 만 (modality x location_group) 층화 round-robin 으로
    n_folds 분할한다. test 14 는 어느 fold 의 train 에도 val 에도 안 들어간다.
    반환: n_folds 개 (train_idx, val_idx), 인덱스는 원본 `cases` 기준.
    ※ 단일모델 학습은 make_folds(official_fold0=True) 의 fold-0(공식 split) 사용. 앙상블만 이 함수 사용."""
    test = official_test_ids()
    rng = np.random.RandomState(seed)
    strata = {}
    for i, c in enumerate(cases):
        if c.case_id in test:
            continue                                          # ★ test 제외
        strata.setdefault((c.modality, location_group(c)), []).append(i)
    assign = {}
    for k in sorted(strata):
        idx = np.array(strata[k]); rng.shuffle(idx)
        off = rng.randint(n_folds)
        for j, ci in enumerate(idx):
            assign[ci] = int((j + off) % n_folds)
    dev = sorted(assign)
    return [([ci for ci in dev if assign[ci] != f],
             [ci for ci in dev if assign[ci] == f]) for f in range(n_folds)]


# ================================================================== v2 split 정책 (2026-08-02 사용자 지시)
# 원칙 ─ 평가는 항상 `dataset_split.json` 기준.
#   · **n-fold 학습** → dev(train+val)를 fold 로 나눠 학습하고 **OOF 예측**으로 평가(각 케이스는 자기를
#     학습하지 않은 fold 가 예측). test 83 은 전 fold 공유 홀드아웃으로 **완전 제외**.
#   · **smoke / 1-fold 학습** → 이 split 의 train 292 / val 42 / test 83 을 그대로 사용.
# 종단 스캔(같은 환자 여러 스캔)은 어떤 분할에서도 **환자 단위로** 함께 움직인다(누수 방지).

def load_official_split(path: str = None) -> dict:
    """dataset_split.json → {"train": [case_id...], "val": [...], "test": [...]}."""
    p = path or C.OFFICIAL_SPLIT
    d = json.load(open(p))
    # v1(dataset_split_fold0.json) 도 "splits" 키를 갖지만 값이 dict(케이스 메타)이라 우선순위를 split_ids 에 둔다.
    if "split_ids" in d:
        sp = d["split_ids"]
    elif "splits" in d:
        sp = d["splits"]
    else:
        raise ValueError(f"알 수 없는 split 형식: {p} (keys={list(d)[:8]})")
    out = {}
    for k in ("train", "val", "test"):
        v = sp.get(k, [])
        out[k] = list(v) if not isinstance(v, dict) else list(v)   # dict 면 key(=case_id) 목록
    return out


def split_indices(cases: List[Case], path: str = None):
    """smoke/1-fold 용. 공식 split 을 `cases` 인덱스로 변환 → (train_idx, val_idx, test_idx)."""
    sp = load_official_split(path)
    id2i = {c.case_id: i for i, c in enumerate(cases)}
    miss = [c for s in sp.values() for c in s if c not in id2i]
    if miss:
        raise ValueError(f"split 에 있으나 데이터에 없는 케이스 {len(miss)}건: {miss[:5]}")
    return tuple([id2i[c] for c in sp[k]] for k in ("train", "val", "test"))


def official_holdout_ids(path: str = None) -> set:
    """전 fold 공유 홀드아웃 = 공식 split 의 test."""
    return set(load_official_split(path)["test"])


def make_oof_folds(cases: List[Case], n_folds: int = 5, seed: int = C.SEED, path: str = None):
    """n-fold 학습용 **OOF** 분할. dev = 공식 train+val (test 는 전 fold 제외).

    환자 단위 그룹핑 + (modality × location territory × 양/음성) 층화 round-robin.
    - 그룹핑: 같은 환자의 종단 스캔이 train/val 로 갈라지면 누수 → 환자를 통째로 한 fold 에 넣는다.
    - 층화: 위치 클래스는 43종 중 다수가 n≤3 이라 클래스 단위 층화가 불가능 → 5-영역(territory)로.
    반환: n_folds 개 (train_idx, val_idx). 합집합 = dev, 교집합 없음, test 는 어디에도 안 들어감.
    """
    hold = official_holdout_ids(path)
    rng = np.random.RandomState(seed)
    groups = {}                                          # patient_id -> [case idx]
    for i, c in enumerate(cases):
        if c.case_id in hold:
            continue
        groups.setdefault(c.patient_id or c.case_id, []).append(i)
    strata = {}
    for pid, idxs in groups.items():
        c0 = cases[idxs[0]]
        pos = any(cases[i].n_aneurysms > 0 for i in idxs)
        strata.setdefault((c0.modality, location_group(c0), pos), []).append(pid)
    assign = {}
    for k in sorted(strata, key=lambda t: (t[0], t[1], t[2])):
        pids = np.array(sorted(strata[k])); rng.shuffle(pids)
        off = rng.randint(n_folds)
        for j, pid in enumerate(pids):
            assign[pid] = int((j + off) % n_folds)
    dev = sorted(i for pid, idxs in groups.items() for i in idxs)
    fold_of = {i: assign[pid] for pid, idxs in groups.items() for i in idxs}
    return [([i for i in dev if fold_of[i] != f], [i for i in dev if fold_of[i] == f])
            for f in range(n_folds)]


def compute_dataset_fingerprint(cases: List[Case] = None, save: bool = True) -> dict:
    """
    nnU-Net-style fingerprint (header-only, fast): per-modality MEDIAN voxel spacing -> resample target.
    Saved to <work>/fingerprint.json so config can load it (else config uses built-in defaults).
    """
    import SimpleITK as sitk
    from collections import defaultdict
    cases = cases or discover_cases()
    sp = defaultdict(list)
    for c in cases:
        r = sitk.ImageFileReader(); r.SetFileName(c.image); r.ReadImageInformation()
        sp[c.modality].append(list(r.GetSpacing()))          # (x, y, z)
    fp = {"target_spacing_xyz": {}, "n_cases": {}}
    for mod, arr in sp.items():
        a = np.asarray(arr, dtype=float)
        fp["target_spacing_xyz"][mod] = [round(float(x), 4) for x in np.median(a, axis=0)]
        fp["n_cases"][mod] = len(a)
    if save:
        json.dump(fp, open(C.FINGERPRINT_JSON, "w"), indent=1)      # 버전별 파일 (v2 = fingerprint_v2.json)
    return fp


def location_multihot(case: Case) -> np.ndarray:
    """Stage-3 classification target: multi-hot over location classes (which locations have an aneurysm)."""
    v = np.zeros(C.N_LOCATION_CLASSES, dtype=np.float32)
    for l in case.aneurysm_locations:
        if 0 <= l < C.N_LOCATION_CLASSES:
            v[l] = 1.0
    return v
