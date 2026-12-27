# Third-party notices

The MIT licence in `LICENSE` covers our own code. The parts below are the work of others.

## TopAneu-26 templates and evaluation code (Apache License 2.0)

* `main.py`: the Task 1 submission template. Change: the input and output folders can be overridden with the
  environment variables `TOPANEU_INPUT` and `TOPANEU_OUTPUT`.
* `lib/evaluate_populated.py`: derived from the Task 1 evaluation code. Changes: averages over the locations
  present in the evaluation set, adds F1, and takes location lists instead of files. Not used by inference
  itself; another module imports it.
* Source: https://github.com/Bangulli/TopAneu-26
* Licence text: http://www.apache.org/licenses/LICENSE-2.0

## Python packages

Installed by `requirements.txt` and not included here. The detector uses
[nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) and the vessel model and location CNN use
[dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures), both Apache 2.0.

Please cite: Isensee et al., "nnU-Net: a self-configuring method for deep learning-based biomedical image
segmentation", Nature Methods 18, 203-211 (2021).
