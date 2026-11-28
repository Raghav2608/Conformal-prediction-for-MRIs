# Conformal Prediction for MRIs

Experiments in applying **conformal prediction** to brain-tumour segmentation on multi-modal MRI. The repo contains a 3D U-Net baseline trained on [BraTS](https://www.synapse.org/Synapse:syn51156910/wiki/621282) and a multi-GPU inference pipeline that produces the segmentation outputs used for calibration.

The aim is to wrap a standard segmentation model in a statistical layer that gives **finite-sample, distribution-free guarantees** on its outputs (for example, a bound on the false negative rate of the predicted tumour mask), rather than relying on raw softmax confidence.

> **Status:** research prototype. The baseline model and inference pipeline are in place; calibration code is being developed. <!-- TODO: update as the conformal methods land -->

---

## Background

Deep segmentation models give a single prediction with no guarantee on how wrong it might be. Conformal prediction and its extension, **Conformal Risk Control (CRC)**, use a held-out calibration set to choose a threshold so that a chosen risk (such as the false negative rate) is controlled in expectation on new data, with no assumptions about the model or the data distribution beyond exchangeability.

In a clinical imaging setting this matters most for missed tumour tissue, so false negative rate control is the primary target here.

## Repository Structure

```
Conformal-prediction-for-MRIs/
├── base_model/            # 3D U-Net and sliding-window inference utilities
│   ├── model.py           # UNet3D
│   └── inference.py       # sliding_window_inference, probs_to_brats_labels
├── inference_worker.py    # Multi-GPU batch inference over a folder of patients
├── requirements.txt
└── README.md
```

<!-- TODO: confirm base_model contents and add training / calibration scripts when present -->

## Installation

```bash
git clone https://github.com/Raghav2608/Conformal-prediction-for-MRIs.git
cd Conformal-prediction-for-MRIs
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Requirements:** Python 3.12+ (the inference script uses `itertools.batched`), PyTorch ≥ 2.0, nibabel, NumPy, SciPy (optional, for Hausdorff distance) and Matplotlib. A CUDA GPU is needed for inference.

## Data

The pipeline expects BraTS-style data: one folder per patient containing the four co-registered MRI modalities and, where available, the ground-truth segmentation, all as NIfTI files.

```
BraTS2021_Training_Data/
└── <split>/
    ├── BraTS2021_00000/
    │   ├── BraTS2021_00000_flair.nii.gz
    │   ├── BraTS2021_00000_t1.nii.gz
    │   ├── BraTS2021_00000_t1ce.nii.gz
    │   ├── BraTS2021_00000_t2.nii.gz
    │   └── BraTS2021_00000_seg.nii.gz   # excluded from model input
    └── ...
```

Each modality is z-score normalised over non-zero (brain) voxels before being stacked into a 4-channel input. Files whose name contains `seg` are treated as ground truth and kept out of the input.

BraTS data is available from the [BraTS challenge](https://www.synapse.org/) after registration.

## Usage

### Batch inference

`inference_worker.py` splits the patient folders evenly across all visible GPUs, runs sliding-window inference with the trained 3D U-Net in each process, and writes the predicted label volume back into each patient folder as `prediction_mask.npy` (shape `H × W × D`).

Before running, edit the paths at the bottom of the script:

```python
current_image_path = "path/to/BraTS2021_Training_Data/<split>"
model_path = "path/to/best_model.pt"   # checkpoint containing a "model" state dict
```

Then:

```bash
python inference_worker.py
```

The script was developed on Kaggle (multi-GPU) and currently uses Kaggle paths by default. <!-- TODO: move these to command-line arguments -->

### Conformal calibration

<!-- TODO: describe the calibration workflow once implemented, e.g.
1. Run inference on a calibration split.
2. Compute the chosen loss (e.g. per-patient false negative rate) at a range of thresholds.
3. Select the threshold that controls risk at level alpha.
4. Apply the calibrated threshold on the test split and report empirical risk. -->

## Method Overview

1. **Base model:** 3D U-Net trained for multi-class tumour segmentation, using sliding-window inference over full volumes.
2. **Probability maps:** the model outputs a 3-channel probability volume, which is converted to BraTS labels by `probs_to_brats_labels`.
3. **Calibration (in progress):** conformal risk control on a held-out calibration set to select a threshold with a finite-sample guarantee on the false negative rate.
4. **Evaluation:** empirical risk on a held-out test set against the target level, plus segmentation quality (Dice, optionally Hausdorff distance).

## Roadmap

- [ ] Command-line arguments for paths and GPU settings
- [ ] Calibration / test split utilities
- [ ] Conformal Risk Control on false negative rate
- [ ] Evaluation of empirical risk and Dice across target levels
- [ ] Comparison with pretrained backbones (e.g. MONAI SwinUNETR, nnU-Net)

## References

- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2022). *Conformal Risk Control.* arXiv:2208.02814.
- Angelopoulos, A. N., & Bates, S. (2021). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.* arXiv:2107.07511.
- Baid, U. et al. (2021). *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification.* arXiv:2107.02314.

## License

<!-- TODO: add a LICENSE file and update this section -->
