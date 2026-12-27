# TopAneu-26 Task 1 — Team AIMHI — model weights in this image

All weights live in `/opt/ml/model` (same path the Grand Challenge runtime used for our separately
uploaded model tarball), so `python main.py` runs inference with no mount and no download.

| File | Component | Training data |
|---|---|---|
| `detector/stage1_nnunet/Dataset005_TopAneuSeg/.../fold_0,1,2/checkpoint_final.pth` | Aneurysm candidate detector, nnU-Net v2 3D full-res, 3-class (background / vessel / aneurysm), 3 of 5 folds | TopAneu-26 training release (292 training cases, 5-fold CV) |
| `stage_2.pth` | 36-class cerebral vessel segmentation, residual-encoder U-Net (fold 0) | TopAneu-26 training release (292 train / 42 val) using the organizer-provided vessel masks |
| `headb_TSsdsw_f0..f4.pth` | Location-classification CNN ("headB"), 5 folds (score average) | TopAneu-26 training release, 332 cases (our dev split), 5-fold |
| `g4b_model_dev_v2.pkl` | Random-forest location attribution (1,500 trees = 3 seeds × 500) + logistic candidate re-weighting (p_det) on 112 anatomical features | TopAneu-26 training release, 415 cases |

**Set A — trained only on the TopAneu challenge training data: this package.**
**Set B — trained with additional external data: not applicable.** No external imaging data, no
external pretrained weights and no synthetic data were used in the final submission. The headB
encoder is initialised from our own `stage_2.pth` (also TopAneu-only).

This is the final submission ("RF-G_lc100_opt", 2026-09-21; Grand Challenge algorithm "RFG",
Task 1 leaderboard: MCC 0.4659, P 0.4643, R 0.3945, F1 0.3561). The code in this image is
byte-identical to the submitted container.

## File hashes (MD5) — the 13 weight files inside this image

| Path in image | Bytes | MD5 |
|---|---|---|
| `/opt/ml/model/detector/stage1_nnunet/Dataset005_TopAneuSeg/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/dataset.json` | 566 | `1ea97221cfacf4b31d1bbb964d7df0da` |
| `/opt/ml/model/detector/stage1_nnunet/Dataset005_TopAneuSeg/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/dataset_fingerprint.json` | 62,764 | `1988dc2e847496cea170f63e7c8bf4c6` |
| `/opt/ml/model/detector/stage1_nnunet/Dataset005_TopAneuSeg/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth` | 246,514,430 | `905e97990434158a2658afa81861e09d` |
| `/opt/ml/model/detector/stage1_nnunet/Dataset005_TopAneuSeg/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/fold_1/checkpoint_final.pth` | 246,514,238 | `a6c2f3d7599e347fda6ba44ebc004de5` |
| `/opt/ml/model/detector/stage1_nnunet/Dataset005_TopAneuSeg/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/fold_2/checkpoint_final.pth` | 246,514,238 | `f78fdfd3846c01f72f1cf9bbea61d7f9` |
| `/opt/ml/model/detector/stage1_nnunet/Dataset005_TopAneuSeg/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/plans.json` | 16,121 | `277f2f3acd12f76b56ce663fb2f5b70a` |
| `/opt/ml/model/g4b_model_dev_v2.pkl` | 257,271,670 | `794c700127dc6dfbd4224ccdb56cdd97` |
| `/opt/ml/model/headb_TSsdsw_f0.pth` | 363,743,503 | `81dba465b39ca73c0eea5facae930ed6` |
| `/opt/ml/model/headb_TSsdsw_f1.pth` | 363,743,503 | `f40a7ca1941ebef1df2f90d7d5538818` |
| `/opt/ml/model/headb_TSsdsw_f2.pth` | 363,743,503 | `12a550a76d10c49869dd84ea3e6479a1` |
| `/opt/ml/model/headb_TSsdsw_f3.pth` | 363,743,503 | `5676e538e417e55b4710dc9aed8d8f61` |
| `/opt/ml/model/headb_TSsdsw_f4.pth` | 363,743,503 | `6974c22141d655cee56896bff41f1d1b` |
| `/opt/ml/model/stage_2.pth` | 409,770,505 | `a9ee43a5ac0544653f85f781c6a67474` |

Verify inside the container, e.g. `docker run --rm --entrypoint md5sum <image> /opt/ml/model/stage_2.pth`.
The package folder that produced this image also carries `MANIFEST_SELFCONTAINED.md5` (all files incl. code).
