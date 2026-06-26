"""
Inference script — BraTS 3D U-Net
===================================
Runs sliding-window inference on a single subject and saves the predicted
segmentation as a NIfTI file in BraTS label convention.

Usage:
    python inference.py \
        --subject_dir /path/to/BraTS20_Training_001 \
        --checkpoint  /path/to/best_model.pt \
        --out_path    ./pred.nii.gz

Output label values (matching BraTS convention):
    0 = background
    1 = NCR/NET  (TC but not ET)
    2 = oedema   (WT but not TC)
    4 = enhancing tumour
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from model import UNet3D


# ─────────────────────────────────────────────
#  Sliding-window inference
# ─────────────────────────────────────────────

def sliding_window_inference(
    model: torch.nn.Module,
    image: torch.Tensor,
    roi_size: tuple = (128, 128, 128),
    sw_batch_size: int = 1,
    overlap: float = 0.5,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Tile the volume with overlapping windows, run the model on each tile,
    and Gaussian-weight-blend the outputs.

    Args:
        image : (1, C, H, W, D) tensor on CPU
        Returns: (1, 3, H, W, D) probability tensor (after sigmoid)
    """
    model.eval()
    _, C, H, W, D = image.shape
    rH, rW, rD = roi_size

    # Stride
    sH = max(1, int(rH * (1 - overlap)))
    sW = max(1, int(rW * (1 - overlap)))
    sD = max(1, int(rD * (1 - overlap)))

    # Pad so the volume is divisible by roi
    pH = max(0, rH - H)
    pW = max(0, rW - W)
    pD = max(0, rD - D)
    image_padded = F.pad(image, [0, pD, 0, pW, 0, pH])
    _, _, H2, W2, D2 = image_padded.shape

    # Gaussian importance map
    def gauss_kernel_1d(size):
        x = np.arange(size) - size // 2
        g = np.exp(-0.5 * (x / (size / 6)) ** 2)
        return g / g.max()

    gH = gauss_kernel_1d(rH)
    gW = gauss_kernel_1d(rW)
    gD = gauss_kernel_1d(rD)
    gauss3d = torch.from_numpy(
        gH[:, None, None] * gW[None, :, None] * gD[None, None, :]
    ).float()  # (rH, rW, rD)

    output = torch.zeros(1, 3, H2, W2, D2)
    count  = torch.zeros(1, 1, H2, W2, D2)

    # Collect all window start coords
    starts_H = list(range(0, H2 - rH + 1, sH))
    starts_W = list(range(0, W2 - rW + 1, sW))
    starts_D = list(range(0, D2 - rD + 1, sD))
    # Ensure last window reaches the end
    if starts_H[-1] + rH < H2: starts_H.append(H2 - rH)
    if starts_W[-1] + rW < W2: starts_W.append(W2 - rW)
    if starts_D[-1] + rD < D2: starts_D.append(D2 - rD)

    tiles, coords = [], []
    for sh in starts_H:
        for sw in starts_W:
            for sd in starts_D:
                tile = image_padded[:, :, sh:sh+rH, sw:sw+rW, sd:sd+rD]
                tiles.append(tile)
                coords.append((sh, sw, sd))

    # Run in micro-batches
    with torch.no_grad():
        for i in range(0, len(tiles), sw_batch_size):
            batch  = torch.cat(tiles[i:i+sw_batch_size], dim=0).to(device)
            logits = model(batch)                        # (B,3,rH,rW,rD)
            probs  = torch.sigmoid(logits).cpu()

            for j, (sh, sw_, sd) in enumerate(coords[i:i+sw_batch_size]):
                w = gauss3d.unsqueeze(0).unsqueeze(0)   # (1,1,rH,rW,rD)
                output[:, :, sh:sh+rH, sw_:sw_+rW, sd:sd+rD] += probs[j:j+1] * w
                count[:,  :, sh:sh+rH, sw_:sw_+rW, sd:sd+rD] += w

    output = output / (count + 1e-8)
    # Crop back to original size
    output = output[:, :, :H, :W, :D]
    return output  # (1, 3, H, W, D) — probabilities


# ─────────────────────────────────────────────
#  Label conversion
# ─────────────────────────────────────────────

def probs_to_brats_labels(probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Convert (3, H, W, D) probability array back to BraTS label map.
    Channel  0 = WT, 1 = TC, 2 = ET.

    Priority: ET > TC > WT > BG
    """
    wt = probs[0] > threshold
    tc = probs[1] > threshold
    et = probs[2] > threshold

    seg = np.zeros(probs.shape[1:], dtype=np.uint8)
    seg[wt] = 2   # oedema (WT only)
    seg[tc] = 1   # NCR/NET (TC)
    seg[et] = 4   # enhancing tumour
    return seg


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def infer_subject(
    subject_dir: str,
    checkpoint: str,
    out_path: str,
    roi_size: tuple = (128, 128, 128),
    overlap: float = 0.5,
    threshold: float = 0.5,
    base_features: int = 32,
    depth: int = 4,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    subj = Path(subject_dir)
    modalities = ["flair", "t1", "t1ce", "t2"]

    # ── Load & normalise modalities ────────────
    def z_score(vol, eps=1e-8):
        mask = vol > 0
        if not mask.any():
            return vol
        m, s = vol[mask].mean(), vol[mask].std() + eps
        out = np.zeros_like(vol)
        out[mask] = (vol[mask] - m) / s
        return out

    vols, ref_nib = [], None
    for mod in modalities:
        matches = list(subj.glob(f"*{mod}*"))
        if not matches:
            raise FileNotFoundError(f"No {mod} file in {subj}")
        nib_img = nib.load(str(matches[0]))
        if ref_nib is None:
            ref_nib = nib_img                         # save affine/header
        vols.append(z_score(nib_img.get_fdata(dtype=np.float32)))

    image = torch.from_numpy(np.stack(vols, 0)).unsqueeze(0)  # (1,4,H,W,D)

    # ── Load model ─────────────────────────────
    model = UNet3D(in_channels=4, out_channels=3,
                   base_features=base_features, depth=depth).to(device)
    ckpt  = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    print("Checkpoint loaded.")

    # ── Sliding-window inference ───────────────
    print("Running sliding-window inference …")
    probs = sliding_window_inference(
        model, image, roi_size=roi_size, overlap=overlap, device=device
    )
    probs_np = probs[0].numpy()                        # (3, H, W, D)

    # ── Post-process & save ────────────────────
    seg = probs_to_brats_labels(probs_np, threshold=threshold)
    out_nib = nib.Nifti1Image(seg, ref_nib.affine, ref_nib.header)
    nib.save(out_nib, str(out_path))
    print(f"Saved prediction → {out_path}")

    # Quick stats
    for label, name in [(2, "Oedema (WT∖TC)"), (1, "NCR/NET (TC∖ET)"), (4, "Enhancing (ET)")]:
        print(f"  {name}: {(seg == label).sum():,} voxels")


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BraTS U-Net inference")
    parser.add_argument("--subject_dir",   required=True)
    parser.add_argument("--checkpoint",    required=True)
    parser.add_argument("--out_path",      default="./pred.nii.gz")
    parser.add_argument("--roi_size",      nargs=3, type=int, default=[128, 128, 128])
    parser.add_argument("--overlap",       type=float, default=0.5)
    parser.add_argument("--threshold",     type=float, default=0.5)
    parser.add_argument("--base_features", type=int,   default=32)
    parser.add_argument("--depth",         type=int,   default=4)
    args = parser.parse_args()

    infer_subject(
        subject_dir  = args.subject_dir,
        checkpoint   = args.checkpoint,
        out_path     = args.out_path,
        roi_size     = tuple(args.roi_size),
        overlap      = args.overlap,
        threshold    = args.threshold,
        base_features= args.base_features,
        depth        = args.depth,
    )
