# TopAneu-2026-Task1-Team-AIMHI-3rd

Inference code and model weights of **Team AIMHI**, 3rd place in **Task 1** (multiclass aneurysm location
classification) of the [TopAneu-26 challenge](https://topaneu-26.grand-challenge.org/).

Given one head CTA or MRA volume, the container writes the list of anatomical locations (labels 1 to 52) at which
it finds an intracranial aneurysm.

**Looking for Task 2 (aneurysm location segmentation)?** See
[TopAneu-2026-Task2-Team-AIMHI-3rd](https://github.com/hwm31/TopAneu-2026-Task2-Team-AIMHI-3rd).

## Award

Team AIMHI received **third place in Task 1, Vessel-Specific Classification**, of the MICCAI 2026 TopAneu
challenge (Strasbourg, 27 September 2026).

<p align="center">
  <img src="assets/certificate.jpg" alt="MICCAI 2026 TopAneu certificate, third place, Task 1 Vessel-Specific Classification, team AIMHI" width="640">
</p>

## Results

Hidden-test leaderboard result of this configuration:

| Precision | Recall | F1 | MCC |
|---|---|---|---|
| 0.4643 | 0.3945 | 0.3561 | 0.4659 |

This repository covers **inference only**. Training code is not included as a usable pipeline.

## Method

<p align="center">
  <img src="assets/architecture.png" alt="Pipeline: a CTA or MRA volume feeds an aneurysm detector and a vessel segmentation model; location territories drawn on the vessels are gated by distance to a lesion; a location CNN and an anatomy random forest score each location; the scores are fused and assembled into the answer" width="100%">
</p>

1. **Aneurysm detection**: nnU-Net v2 `3d_fullres`, average of 3 folds. Each connected component is one lesion
   candidate; `n` is their number.
2. **Vessel segmentation**: 36 artery classes, residual-encoder U-Net.
3. **Location gate**: rule-based territories for the 52 locations are drawn on the predicted vessels. Only
   territories within 3 mm of a lesion candidate are kept. Six vessel-trunk locations (labels 3, 4, 9, 10, 13,
   14) are never predicted.
4. **Location CNN**: scores each remaining location from an image patch, the territory's signed distance field
   and a location query (average of 5 folds).
5. **Anatomy random forest**: scores locations from 112 vessel-graph features of each candidate, weighted by a
   logistic estimate of the candidate's confidence.
6. **Fusion and assembly**: the fused score is CNN^0.3 · RF^0.7. The top `n` locations are returned if their
   fused score is above 0.25.

## Usage

Requirements: Linux, Docker with the NVIDIA container toolkit, and a GPU. The weights need 3.2 GB of disk space
and the image about 10 GB. CPU also works but takes from tens of minutes to over an hour per case.

```bash
git clone https://github.com/hwm31/TopAneu-2026-Task1-Team-AIMHI-3rd.git
cd TopAneu-2026-Task1-Team-AIMHI-3rd
./download_weights.sh                # 3.2 GB in two archives from the v1.0 release, checksums verified
docker build --platform linux/amd64 -t topaneu-26-task1-aimhi .
docker run --rm --gpus all --network none \
  -v /path/to/case:/input:ro -v /path/to/output:/output \
  topaneu-26-task1-aimhi
```

`/path/to/output` must be writable by the container's non-root user. Input and output follow the Grand
Challenge interface, one case per run:

```
/input/inputs.json                             see below
/input/images/head-ct-angio/<case>.mha         for a CTA
/input/images/head-mr-angio/<case>.mha         for an MRA
/output/detected-aneurysm-locations.json       for example [36, 42]; an empty list means no aneurysm
```

`inputs.json` tells the container the modality; the file name is never used for that:

```json
[{"socket": {"slug": "head-ct-angiography"}}]
```

Use `head-mr-angiography` for an MRA. Label numbers and names are in `lib/g4b/location_mapping.json`.

The submitted settings are the defaults in the code. Keep them to reproduce the submission. Results can differ
by a label on other hardware when a score is close to the 0.25 threshold.

## Repository layout

| Path | Content |
|---|---|
| `main.py` | Container entry point (Grand Challenge interface) |
| `inference.py` | The whole pipeline for one case |
| `lib/` | Preprocessing, detector, vessel model, territories, location CNN. Some modules also contain training functions, which inference does not call |
| `lib/g4b/`, `lib/g4b_stage.py` | Branch-point graph, anatomical features, random forest and fusion |
| `assets/` | Architecture figure and award certificate |
| `model/` | Model weights, created by `download_weights.sh` |
| `WEIGHTS.md`, `weights.md5` | Description and checksums of the weights |

Many code comments are in Korean. They refer to internal experiment notes that are not part of this repository.

## Notes on the submitted code

The inference code and weights are the submitted ones, unchanged. Library files that inference does not use were
left out.

## Data

All models were trained only on the TopAneu-26 training release, without external data or external pre-trained
weights. The data are not redistributed here. They come from the TopAneu 2026 challenge
(https://topaneu-26.grand-challenge.org/); the owners are the contributing institutions, including Lausanne
University Hospital (CHUV), Geneva University Hospitals (HUG), University Medical Center Utrecht (UMCU) and
Mie Chuo Medical Center. The data terms allow non-commercial use with attribution; commercial use needs
permission from the data owners.

This software is for research only and is not a medical device.

## License

Our code is released under the [MIT License](LICENSE). Third-party parts keep their own licences, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
