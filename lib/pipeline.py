"""
The 3-stage inference/data flow (stubbed models) + intensity normalisation + CoW ROI extraction.
Everything here is shape-exact so the dry-run can verify wiring end-to-end.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np
import torch

import config as C
from models import TinySeg3D, TinyClassifier3D, Ensemble


# ------------------------------------------------------------------ intensity normalisation (per modality)
def foreground_mask(vol: np.ndarray, modality: str) -> np.ndarray:
    """Brain/tissue foreground, EXCLUDING the defaced + air/background region (so norm stats aren't biased)."""
    return vol > C.NORM[modality]["fg_thresh"]


def normalize(vol: np.ndarray, modality: str) -> np.ndarray:
    v = vol.astype(np.float32)
    spec = C.NORM[modality]
    fg = foreground_mask(v, modality)                # brain/tissue; excludes defaced+air
    if spec["scheme"] == "ct_clip_zscore":
        lo, hi = spec["clip"]
        v = np.clip(v, lo, hi)                        # HU window first
        vals = v[fg] if fg.any() else v.ravel()      # foreground stats on the CLIPPED values
        m, s = float(vals.mean()), float(vals.std())
        v = (v - m) / (s + 1e-8)                     # -> foreground mean~0, std~1
    else:  # minmax_percentile (MRA)
        vals = v[fg] if fg.any() else v.ravel()      # foreground percentiles (defaced 0s excluded)
        p_lo, p_hi = np.percentile(vals, spec["pclip"])
        v = np.clip(v, p_lo, p_hi)
        v = (v - p_lo) / (p_hi - p_lo + 1e-8)
    return v


# ------------------------------------------------------------------ crop to foreground (drop defaced/air border)
def crop_to_foreground(vol, modality, extra=()):
    """
    vol: (D,H,W). Crop to the foreground bbox (brain/tissue; excludes defaced+air).
    extra: list of same-shape arrays (masks) cropped identically.
    Returns (vol_cropped, [extra_cropped...], bbox[(lo,hi)x3]).
    """
    fg = foreground_mask(vol, modality)
    if not fg.any():
        bbox = [(0, s) for s in vol.shape]
    else:
        idx = np.where(fg)
        bbox = [(int(idx[a].min()), int(idx[a].max()) + 1) for a in range(3)]
    sl = tuple(slice(lo, hi) for lo, hi in bbox)
    return vol[sl], [e[sl] for e in extra], bbox


# ------------------------------------------------------------------ resample to a common target spacing
def resample_to_spacing(arr, src_spacing_xyz, target_spacing_xyz, is_seg=False):
    """
    arr: (D,H,W) [array axes z,y,x]. spacing given in SimpleITK (x,y,z) order.
    target_spacing_xyz: (x,y,z) tuple for THIS modality (e.g. C.TARGET_SPACING_XYZ[modality]).
    image -> cubic (order 3); segmentation -> nearest (order 0, label-preserving).
    """
    from scipy.ndimage import zoom
    src_zyx = np.array(src_spacing_xyz[::-1], dtype=np.float64)      # (z,y,x)
    tgt_zyx = np.array(target_spacing_xyz[::-1], dtype=np.float64)
    factors = (src_zyx / tgt_zyx).tolist()
    if np.allclose(factors, 1.0):
        return arr
    out = zoom(arr, factors, order=0 if is_seg else 3, mode="nearest")
    return out


# ------------------------------------------------------------------ full case preprocessing (crop -> normalize -> resample)
def preprocess_case(vol, spacing_xyz, modality, masks=None):
    """
    Returns (image_norm_resampled, [masks_resampled...], new_spacing, meta).
    Order: crop_to_foreground -> normalize(foreground) -> resample to TARGET_SPACING.
    """
    masks = masks or []
    tgt = C.TARGET_SPACING_XYZ[modality]                     # per-modality target spacing
    vol_c, masks_c, bbox = crop_to_foreground(vol, modality, extra=masks)
    vol_n = normalize(vol_c, modality)
    img_r = resample_to_spacing(vol_n, spacing_xyz, tgt, is_seg=False)
    masks_r = [resample_to_spacing(m, spacing_xyz, tgt, is_seg=True) for m in masks_c]
    meta = {"bbox": bbox, "orig_shape": tuple(vol.shape), "cropped_shape": tuple(vol_c.shape),
            "resampled_shape": tuple(img_r.shape), "target_spacing_xyz": tgt}
    return img_r, masks_r, tgt, meta


# ------------------------------------------------------------------ CoW ROI from a vessel segmentation
def cow_roi_bbox(vessel_seg: np.ndarray, spacing_xyz, margin_mm=C.ROI_MARGIN_MM):
    """
    vessel_seg: (D,H,W) int labels. Returns a slice tuple cropping the CoW bbox (+margin), or full volume if empty.
    spacing_xyz is (x,y,z); array axes are (z,y,x).
    """
    mask = np.isin(vessel_seg, C.COW_VESSEL_LABELS)
    if not mask.any():
        return tuple(slice(0, s) for s in vessel_seg.shape)
    sx, sy, sz = spacing_xyz
    mz, my, mx = int(margin_mm / sz), int(margin_mm / sy), int(margin_mm / sx)
    idx = np.where(mask)
    sl = []
    for ax, m in zip(range(3), (mz, my, mx)):
        lo = max(0, idx[ax].min() - m)
        hi = min(vessel_seg.shape[ax], idx[ax].max() + 1 + m)
        sl.append(slice(lo, hi))
    return tuple(sl)


# ------------------------------------------------------------------ model factories (ensemble of N members)
def build_models(n_folds: int = C.N_FOLDS, device: str = C.DEVICE):
    stage1 = Ensemble(lambda: TinySeg3D(C.STAGE1["in_ch"], C.STAGE1["out_ch"]), n_folds).to(device)
    stage2 = Ensemble(lambda: TinySeg3D(C.STAGE2["in_ch"], C.STAGE2["out_ch"]), n_folds).to(device)
    stage3 = Ensemble(lambda: TinyClassifier3D(C.STAGE3["in_ch"], C.STAGE3["out_ch"]), n_folds).to(device)
    return stage1, stage2, stage3


# ------------------------------------------------------------------ end-to-end forward (one case, tensors already normalised)
@torch.no_grad()
def forward_case(image_1chw, stage1, stage2, stage3, spacing_xyz):
    """
    image_1chw: torch (1,1,D,H,W) normalised. Runs the full cascade with stub models.
    Returns dict of intermediate shapes + final location logits.
    """
    dev = image_1chw.device
    out = {}

    # Stage-1: binary vessel -> foreground probability map
    s1_logits = stage1(image_1chw)                       # (1,2,D,H,W)
    vessel_prob = torch.softmax(s1_logits, 1)[:, 1:2]    # (1,1,D,H,W)
    out["stage1_logits"] = tuple(s1_logits.shape)
    out["vessel_prob"] = tuple(vessel_prob.shape)

    # Stage-2: multiclass vessel seg -> CoW ROI
    s2_logits = stage2(image_1chw)                       # (1,37,D,H,W)
    vessel_seg = s2_logits.argmax(1)[0].cpu().numpy()    # (D,H,W)
    roi = cow_roi_bbox(vessel_seg, spacing_xyz)
    out["stage2_logits"] = tuple(s2_logits.shape)
    out["cow_roi"] = tuple((s.start, s.stop) for s in roi)

    # Stage-3 input = [image, vessel_prob, vessel_seg(as 1ch float)] cropped to ROI
    seg_1ch = torch.from_numpy(vessel_seg.astype(np.float32))[None, None].to(dev)
    stack = torch.cat([image_1chw, vessel_prob, seg_1ch], dim=1)     # (1,3,D,H,W)
    zc, yc, xc = roi
    stage3_in = stack[..., zc, yc, xc]                              # cropped
    out["stage3_in"] = tuple(stage3_in.shape)

    loc_logits = stage3(stage3_in)                                  # (1, n_loc)
    out["location_logits"] = tuple(loc_logits.shape)
    return out, loc_logits
