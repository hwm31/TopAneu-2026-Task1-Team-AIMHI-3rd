"""
TopAneu 3-stage aneurysm-location pipeline — configuration.

Design (mirrors the analysed TopBrain Team_ARG cascade, adapted for TopAneu):
  Stage-1: binary VESSEL segmentation (+ soft-clDice / skeleton loss)  -> vessel probability map
  Stage-2: multiclass anatomical VESSEL segmentation (36 vessels)      -> Circle-of-Willis ROI (bbox)
  Stage-3: aneurysm LOCATION classification inside the ROI             -> output (later: location-mask segmentation)
  Ensemble: N_FOLDS models (5-6), logit-averaged.

Framework: hybrid — nnU-Net-style 3D seg for stage 1/2, custom classification head for stage 3.
This file holds ONLY constants/paths; no heavy imports.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os

# ----------------------------------------------------------------------------- dataset version
# 2026-08-01 배포본(batch-2)에서 데이터가 통째로 바뀌었다: 98→417 케이스, location 50→**52 클래스**
# (MCA 재편: 47/48=M1 early bifurcation 신설, 구 47/48 M1-M2junc→49/50, 구 49/50 Distal-M2M3→51/52),
# 케이스 리네임(종단 스캔 _1/_2/_3), batch-1 52건 라벨·마스크·defacing 수정, ct_095 삭제.
# 구 경로(~/dataset/topaneu)는 없어지고 ~/dataset/topaneu_old 로 남았다.
#   v2 (기본)  = 신 데이터셋 /home/irteam/dataset/TopAneu   · 52 클래스 · dataset_split.json 사용
#   v1 (레거시) = 구 데이터셋 ~/dataset/topaneu_old         · 50 클래스 · 기존 산출물 재현 전용
# 전환: 환경변수 TOPANEU_DATASET=v1|v2
DATASET_VERSION = os.environ.get("TOPANEU_DATASET", "v2").lower()
_V2 = DATASET_VERSION == "v2"

# ----------------------------------------------------------------------------- paths
DATA_ROOT = "/home/irteam/dataset/TopAneu" if _V2 else os.path.expanduser("~/dataset/topaneu_old")
IMAGES_DIR       = os.path.join(DATA_ROOT, "images")
VESSEL_DIR       = os.path.join(DATA_ROOT, "vessel_masks")
LOCATION_DIR     = os.path.join(DATA_ROOT, "location_masks")
TYPE_DIR         = os.path.join(DATA_ROOT, "type_masks")
LOCATION_JSON_DIR= os.path.join(DATA_ROOT, "location_jsons")

VESSEL_MAP   = os.path.join(DATA_ROOT, "vessel_mapping.json")
LOCATION_MAP = os.path.join(DATA_ROOT, "location_mapping.json")
TYPE_MAP     = os.path.join(DATA_ROOT, "type_mapping.json")

# --- non-destructive corrections (원본 무수정; 2026-07-21, **v1 전용**) ---
# L/R location fixes for 3 cases (mr_032 46->45, ct_005 28->29, ct_102 43->44); discover_cases prefers these.
# v2 에서는 **무효**: 조직자가 batch-2 에서 공식 수정을 반영했고(ct_005 는 우리 정정과 일치),
# ct_102 는 공식본이 원래 라벨([43,44])을 유지해 우리 정정과 상충 → v2 에서는 공식 라벨만 쓴다.
CORRECTED_DIR = "" if _V2 else os.path.expanduser("~/jhch/topaneu/data_corrected")
# v1 fold-0 canonical split(train 69 / val 15, test 14 held-out).
FOLD0_SPLIT   = os.path.expanduser("~/jhch/topaneu/dataset_split_fold0.json")
# v2 공식 split (환자 단위 그룹핑 · 위치클래스 커버리지 층화): train 292 / val 42 / test 83
OFFICIAL_SPLIT = os.path.join(DATA_ROOT, "dataset_split.json") if _V2 else FOLD0_SPLIT

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(WORK_DIR) == "common":      # 계층화: common/ 아래로 내려가도 캐시·산출물은 프로젝트 루트
    WORK_DIR = os.path.dirname(WORK_DIR)
SPLIT_DIR = os.path.join(WORK_DIR, "splits")
RESULTS_DIR = os.path.join(WORK_DIR, "results")


def res(name):
    """결과 json 경로를 stage/실험별 results 하위폴더로 자동 배정(파일명 prefix 기준).
    루트 잡동사니 방지용 — 모든 결과 json I/O 는 os.path.join(WORK_DIR, ...) 대신 이걸 쓴다.
      stage3_oof_scores*        -> results/oof_scores/     (fold별 검출점수, 대량)
      rescore*/eval_sa*/eval_seg_fold*/hemi_feasibility* -> results/stage2_rescore/
      stage25*                  -> results/stage25/
      stage3*                   -> results/stage3/
      그 외(fingerprint/class_weights 등 인프라) -> 루트(WORK_DIR)"""
    b = os.path.basename(name)
    if b.startswith("stage3_oof_scores"):
        sub = "oof_scores"
    elif b.startswith(("rescore", "eval_sa", "eval_seg_fold", "hemi_feasibility")):
        sub = "stage2_rescore"
    elif b.startswith("stage25"):
        sub = "stage25"
    elif b.startswith(("stage3", "score_pipeline", "populated_", "compare_")):
        sub = "stage3"
    else:
        return os.path.join(WORK_DIR, b)               # 인프라 json 은 루트 유지
    d = os.path.join(RESULTS_DIR, sub)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, b)
# 캐시는 **데이터셋 버전별로 분리**한다 — v1 캐시는 구 영상·구 50-class 라벨로 만들어졌으므로
# v2 와 섞이면 조용히 잘못된 학습/평가가 된다(라벨 ID 이동 때문에 에러도 안 남).
CACHE_DIR = os.path.join(WORK_DIR, "preprocessed_v2" if _V2 else "preprocessed")
# Stage-1 foreground 확률맵 (Stage-2 의 2번째 입력 채널 / Stage-3 의 4번째 채널).
#   v1 = 6-fold OOF(`s1prob`, 98례) / v2 = 1-fold 모델 추론(`s1prob_v2`, 417례, 누수 격차 실측 ≈0 = S1-(v2p))
S1PROB_DIR = os.path.join(WORK_DIR, "s1prob_v2" if _V2 else "s1prob")
CV_PRED_DIR = os.path.join(WORK_DIR, "cv_pred_v2" if _V2 else "cv_pred")

# file-name schema:  topaneu_{center}_{modality}_{caseId}
#   image:  images/<case>_0000.nii.gz     mask:  <folder>/<case>.nii.gz     json: location_jsons/<case>.json
IMAGE_SUFFIX = "_0000.nii.gz"
MASK_SUFFIX  = ".nii.gz"

# ----------------------------------------------------------------------------- label spaces
N_VESSEL_CLASSES   = 37   # 0=bg + 1..36 vessels (v1/v2 동일)
# v2: 0=bg + 1..52 (M1 early bifurcation 신설로 MCA 가 4구간). v1: 0=bg + 1..50.
N_LOCATION_CLASSES = 53 if _V2 else 51
N_LOC = N_LOCATION_CLASSES - 1        # 실제 위치 클래스 수 (52 / 50)
N_TYPE_CLASSES     = 4    # 0=bg,1=saccular,2=dissecting,3=fusiform

# Circle-of-Willis vessel labels (subset of the 36) used to crop the Stage-3 ROI.
COW_VESSEL_LABELS = [
    1,        # BA
    2, 3,     # R/L-P1P2
    4, 6,     # R/L-ICA-C6-C7 (supraclinoid ICA)
    5, 7,     # R/L-M1
    8, 9,     # R/L-Pcom
    10,       # Acom
    11, 12,   # R/L-A1A2
]
ROI_MARGIN_MM = 10.0      # padding added around the CoW bbox

# ----------------------------------------------------------------------------- modality handling (CTA + MRA)
#   both modalities pass through the SAME pipeline; only intensity normalisation differs.
MODALITIES = ("ct", "mr")
NORM = {
    # per-modality intensity normalisation applied before each stage (manual, like Team_ARG).
    # fg_thresh: images are DEFACED + air/background padded. Normalisation stats are computed on the
    # FOREGROUND ONLY (voxels > fg_thresh) so the defaced/air region does not bias mean/std/percentiles.
    "ct": {"scheme": "ct_clip_zscore", "clip": (-100.0, 900.0), "fg_thresh": -500.0},  # tissue > -500 HU
    "mr": {"scheme": "minmax_percentile", "pclip": (0.5, 99.5), "fg_thresh": 0.0},      # nonzero (MR bg/defaced = 0)
}

# ----------------------------------------------------------------------------- resampling (per-modality target spacing)
# Data has variable through-plane spacing -> resample to a per-modality target (nnU-Net uses the median).
# CT and MR anisotropy differs a lot (CT thin-slice/coarse in-plane, MR fine in-plane/thick-slice),
# so a SINGLE common spacing would distort one modality -> per-modality targets.
# Values are the per-modality MEDIAN spacing (from data.compute_dataset_fingerprint); overridden by
# fingerprint.json if present. (x, y, z) mm, SimpleITK order.
_DEFAULT_TARGET_SPACING_XYZ = {
    "ct": (0.430, 0.430, 0.250),   # median CT (v1 n=58)
    "mr": (0.298, 0.298, 0.550),   # median MR (v1 n=40)
}
# fingerprint 도 데이터셋 버전별로 분리 — v2 는 센터 5곳이라 modality 중앙 spacing 이 다르다.
FINGERPRINT_JSON = os.path.join(WORK_DIR, "fingerprint_v2.json" if _V2 else "fingerprint.json")
def _load_target_spacing():
    fp = FINGERPRINT_JSON
    if os.path.exists(fp):
        import json
        d = json.load(open(fp)).get("target_spacing_xyz", {})
        return {m: tuple(d.get(m, _DEFAULT_TARGET_SPACING_XYZ[m])) for m in _DEFAULT_TARGET_SPACING_XYZ}
    return {m: tuple(v) for m, v in _DEFAULT_TARGET_SPACING_XYZ.items()}
TARGET_SPACING_XYZ = _load_target_spacing()   # dict: {"ct": (x,y,z), "mr": (x,y,z)}

# ----------------------------------------------------------------------------- loss config (imbalance-aware)
STAGE2_USE_FOCAL = False   # Dice+CE default; set True for Dice+FocalCE on thin vessels
STAGE3_USE_FOCAL = True    # multi-label location head is heavily imbalanced -> Focal-BCE
FOCAL_GAMMA = 2.0

# ----------------------------------------------------------------------------- stages
STAGE1 = dict(name="vessel_binary", in_ch=1,  out_ch=2,               loss="dice+softcldice")
STAGE2 = dict(name="vessel_multi",  in_ch=1,  out_ch=N_VESSEL_CLASSES,loss="dice+ce")
# Stage-3 input = [image, stage1 vessel-prob, stage2 vessel-seg(argmax as 1ch)] cropped to CoW ROI
STAGE3 = dict(name="aneurysm_loc",  in_ch=3,  out_ch=N_LOCATION_CLASSES,
              mode="classification",   # "classification" (multi-label present locations) -> later "segmentation"
              loss="bce_multilabel")

# ============================================================================= REAL-TRAINING CONFIG
# Proposed defaults (nnU-Net conventions + ADAM/CADA-winner practice). Tune before the full run.
TRAIN = {
    # ---- schedule ----
    "epochs": 250,             # 1000 = full nnU-Net(~5-7d/1GPU) | 250 = ~1.5-2d | 100 = ~half-1d
    "iters_per_epoch": 250,    # nnU-Net default
    "folds": 6,                # ensemble members (5-6)
    # ---- optimizer / LR (nnU-Net SGD+poly) ----
    "optimizer": "SGD", "lr": 1e-2, "momentum": 0.99, "nesterov": True, "weight_decay": 3e-5,
    "lr_schedule": "poly", "poly_exponent": 0.9, "amp": True,
    # ---- data / patch (per-modality, divisible by 8) ----
    "patch": {"ct": (128, 128, 128), "mr": (96, 192, 160)},
    "batch_size": 2,           # H200 can go higher; nnU-Net 3d_fullres default = 2
    "fg_oversample": 0.33,     # fraction of patches forced to contain foreground (nnU-Net = 1/3)
    # ---- architecture ----
    "arch": "PlainConvUNet",   # or "ResidualEncoderUNet" (ResEnc, +capacity, H200 has the memory)
    "features": (32, 64, 128, 256, 320, 320),
    "deep_supervision": True,
    # ---- augmentation (nnU-Net default set) ----
    "augment": ["rotation", "scaling", "gaussian_noise", "gaussian_blur",
                "brightness", "contrast", "gamma", "mirror"],
    # ---- losses ----
    "stage1_loss": {"dice": 1.0, "ce": 1.0, "cldice": 0.5},   # + skeleton for thin vessels
    "stage2_loss": {"dice": 1.0, "ce": 1.0, "topk": 0.0,      # TopK optional (ADAM winners used Dice+TopK)
                    "cldice": 0.5},                            # foreground connectivity (opt-in: --stage2-cldice)
    # ---- Stage-3 (aneurysm location) ----
    "stage3": {"mode": "classification", "loss": "focal_bce", "focal_gamma": 2.0,
               "pos_weight": "auto", "optimizer": "Adam", "lr": 1e-3, "epochs": 100},
    # ---- inference ----
    "mirror_tta": False,       # nnU-Net default True; Team_ARG used False (speed). Toggle per accuracy/time.
}

# ----------------------------------------------------------------------------- cross-validation / ensemble
N_FOLDS = 6          # 6 ensemble members
SEED = 42
STRATIFY_KEYS = ("modality",)   # keep CTA/MRA ratio balanced across folds

# ----------------------------------------------------------------------------- sanity-run knobs (dry-run keeps everything tiny & CPU-friendly)
SANITY_PATCH = (24, 32, 32)   # tiny (D,H,W) patch for forward-pass wiring checks
DEVICE = "cpu"                # dry-run needs no GPU
