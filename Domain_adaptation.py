"""
Domain Adaptation Pipeline for Stain Unmixing

Three-step pipeline for adapting a pre-trained stain unmixing model to a new domain:

  Step 1 – Stain unmixing inference
    Process input RGB images with the source model.
    Saves concentration patches (patch_output) and OD patches (od_output).

  Step 2 – Stain matrix estimation
    From the OD patches and model-predicted concentration maps collected in Step 1,
    estimate a domain-specific stain matrix.
    Saves overall_stain_matrix.txt.

  Step 3 – Model fine-tuning
    Fine-tune the source model using the estimated stain matrix as the fixed
    supervision signal.  Saves the fine-tuned model checkpoint.

Usage:
    python Domain_adaptation.py --config config/domain_adaptation_config.ini

"""

import argparse
import ast
import configparser
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize, nnls
from scipy.stats import chi2
from tqdm import tqdm

warnings.filterwarnings('ignore')

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, os.path.join(_SCRIPT_DIR, 'src'))

from src.data.data_loader import create_data_loaders
from src.models.unet2 import UNet2
from src.training.unet2_trainer import UNet2Trainer
from src.utils.concentration_scaling import (
    ConcentrationScaler,
    create_concentration_scaler_c99_from_predictions,
)


# ===========================================================================
# Background mask and optical-density utilities
# ===========================================================================

def get_background_mask(
    image: np.ndarray,
    tolerance: float = 0.01,
    verbose: bool = False,
) -> np.ndarray:
    """
    Compute a per-pixel background mask for an RGB image using auto mode.

    Uses the most-frequent RGB-sum peak as reference; if it is < 1.8,
    silently falls back to using the maximum RGB-sum as reference.

    Args:
        image: RGB array (H, W, 3), uint8 values 0–255.
        tolerance: Half-width around the peak (default 0.01).
        verbose: If True, print background detection info.

    Returns:
        Boolean mask (H, W) – True where the pixel is background.
    """
    normalized = np.round(image.astype(np.float32) / 255.0, 2)
    rgb_sum = np.round(np.sum(normalized, axis=2), 2)

    unique_vals, counts = np.unique(rgb_sum, return_counts=True)
    most_frequent_value = unique_vals[np.argmax(counts)]
    if most_frequent_value < 1.8:
        # Silently fallback to max RGB-sum when most frequent value is too low
        most_frequent_value = np.max(rgb_sum)
    background_mask = rgb_sum >= (most_frequent_value - tolerance)

    if verbose:
        bg_percent = 100.0 * np.sum(background_mask) / background_mask.size
        print(f"    Background detection: RGB sum={most_frequent_value:.2f}, background pixels={bg_percent:.2f}%")

    return background_mask


def compute_optical_density(
    image: np.ndarray,
    background_mask: np.ndarray,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """
    Compute optical density: OD = -log10(I / I0).

    I0 is estimated as the mean RGB of background pixels.

    Args:
        image: RGB array (H, W, 3), uint8 values 0–255.
        background_mask: Boolean (H, W) mask – True for background pixels.
        epsilon: Small constant added to pixel intensities before taking log.

    Returns:
        OD array (H, W, 3), float32, clipped to >= 0.
    """
    if np.sum(background_mask) > 0:
        I0 = np.mean(image[background_mask].astype(np.float32), axis=0)
    else:
        I0 = np.array([255.0, 255.0, 255.0])
    I0 = np.maximum(I0, epsilon)

    od = -np.log10(image.astype(np.float32) + epsilon) + np.log10(I0.reshape(1, 1, 3))
    return np.maximum(od, 0.0).astype(np.float32)


# ===========================================================================
# Step 1 – Stain Unmixing
# ===========================================================================

def load_rgb_image(
    image_path: str,
    target_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Load an RGB image from disk, optionally resizing it.

    Args:
        image_path: Path to the image file (jpg / tif / png / bmp).
        target_size: Optional (H, W) tuple; image is resized if provided.

    Returns:
        RGB array (H, W, 3), uint8.
    """
    img = Image.open(image_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    if target_size is not None:
        target_h, target_w = target_size
        if img.size != (target_w, target_h):
            try:
                resample = Image.Resampling.LANCZOS
            except AttributeError:
                resample = Image.LANCZOS
            img = img.resize((target_w, target_h), resample)
    return np.array(img, dtype=np.uint8)


def extract_patches_cover_all(
    od_map: np.ndarray,
    patch_size: int = 256,
    background_mask: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]], List[np.ndarray]]:
    """
    Tile the OD map into non-overlapping patches; the last row / column is
    right- / bottom-aligned to guarantee full coverage.

    Args:
        od_map: Optical density map (H, W, 3).
        patch_size: Side length of each square patch.
        background_mask: Optional (H, W) boolean mask; if provided, matching
                         mask patches are returned.

    Returns:
        patches:      List of (patch_size, patch_size, 3) OD arrays.
        positions:    List of (row_start, col_start) top-left corners.
        mask_patches: List of (patch_size, patch_size) mask arrays
                      (empty list when background_mask is None).
    """
    H, W, _ = od_map.shape
    n_rows = (H + patch_size - 1) // patch_size
    n_cols = (W + patch_size - 1) // patch_size
    patches, positions, mask_patches = [], [], []

    for i in range(n_rows):
        for j in range(n_cols):
            row_start = max(0, H - patch_size) if i == n_rows - 1 else i * patch_size
            col_start = max(0, W - patch_size) if j == n_cols - 1 else j * patch_size

            patch = od_map[row_start:row_start + patch_size,
                           col_start:col_start + patch_size, :]
            if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                pad_h = patch_size - patch.shape[0]
                pad_w = patch_size - patch.shape[1]
                patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

            patches.append(patch)
            positions.append((row_start, col_start))

            if background_mask is not None:
                mp = background_mask[row_start:row_start + patch_size,
                                     col_start:col_start + patch_size]
                if mp.shape[0] != patch_size or mp.shape[1] != patch_size:
                    pad_h = patch_size - mp.shape[0]
                    pad_w = patch_size - mp.shape[1]
                    mp = np.pad(mp, ((0, pad_h), (0, pad_w)),
                                mode='constant', constant_values=False)
                mask_patches.append(mp)

    return patches, positions, mask_patches


def predict_concentration_batch(
    model: torch.nn.Module,
    od_patches: List[np.ndarray],
    device: torch.device,
    batch_size: int = 64,
    scaler: Optional['ConcentrationScaler'] = None,
) -> List[np.ndarray]:
    """
    Run batch inference to predict concentration maps from OD patches.

    If a scaler is provided, the raw model outputs (in scaled space) are
    inverse-scaled back to the original concentration scale.

    Args:
        model: Trained UNet2 model (eval mode).
        od_patches: List of (256, 256, 3) float32 OD arrays.
        device: Torch device.
        batch_size: Number of patches per forward pass.
        scaler: Optional ConcentrationScaler used during training.
                When provided, predictions are inverse-scaled to the
                original concentration space.

    Returns:
        List of (256, 256, 4) float32 concentration arrays
        (in original scale when scaler is given).
    """
    model.eval()
    results = []
    with torch.no_grad():
        for i in range(0, len(od_patches), batch_size):
            batch_np = np.stack(od_patches[i:i + batch_size], axis=0)   # (B, H, W, 3)
            t = torch.from_numpy(batch_np).float().permute(0, 3, 1, 2).to(device)
            _, conc, _, _ = model(t)
            conc_np = conc.cpu().numpy().transpose(0, 2, 3, 1).astype(np.float32)
            if scaler is not None:
                for j in range(conc_np.shape[0]):
                    conc_np[j] = scaler.inverse_scale_concentrations(conc_np[j])
            for j in range(conc_np.shape[0]):
                results.append(conc_np[j])
    return results


def load_model(model_path: str, device: torch.device) -> torch.nn.Module:
    """
    Load a UNet2 model from a checkpoint file.

    Args:
        model_path: Path to the .pth checkpoint.
        device: Torch device for loading.

    Returns:
        UNet2 model in eval mode, on the requested device.
    """
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    if 'model_config' in checkpoint:
        cfg = checkpoint['model_config']
        model = UNet2(
            n_channels=cfg.get('n_channels', 3),
            n_classes=cfg.get('n_classes', 4),
            bilinear=cfg.get('bilinear', True),
            dropout_keep_prob=cfg.get('dropout_keep_prob', 0.85),
        )
    else:
        print("[WARN] model_config not found in checkpoint; using default UNet2(3→4).")
        model = UNet2(n_channels=3, n_classes=4, bilinear=True, dropout_keep_prob=0.85)

    state = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    print(f"Source model loaded: {model_path}")
    return model


def run_stain_unmixing(
    input_dir: str,
    model: torch.nn.Module,
    device: torch.device,
    patch_output_dir: str,
    od_output_dir: str,
    image_extensions: List[str],
    batch_size: int,
    epsilon: float = 0.5,
    background_threshold: float = 0.6,
    scaler: Optional['ConcentrationScaler'] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Step 1: Run stain unmixing over every image in input_dir.

    Input images are processed at their original resolution (no resize).

    Saves:
      - patch_output_dir/{name}_{idx}.npy   — concentration patches (all patches)
      - od_output_dir/{name}_OD_{idx}.npy   — OD patches whose background
                                              fraction <= background_threshold

    Args:
        input_dir: Directory containing input RGB images.
        model: Loaded UNet2 model.
        device: Torch device.
        patch_output_dir: Output directory for concentration .npy files.
        od_output_dir: Output directory for OD .npy files.
        image_extensions: Valid image file suffixes (e.g. ['.jpg', '.png']).
        batch_size: Inference batch size.
        epsilon: Epsilon for OD computation (default: 0.5).
        background_threshold: Max background fraction to keep an OD patch
                              (default: 0.6).
        scaler: Optional ConcentrationScaler from the source model checkpoint.
                When provided, model predictions are inverse-scaled to the
                original concentration space before stain matrix estimation.

    Returns:
        (all_od_patches, all_conc_patches): in-memory patch lists for Step 2.
    """
    os.makedirs(patch_output_dir, exist_ok=True)
    os.makedirs(od_output_dir, exist_ok=True)

    image_files: List[Path] = []
    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(f"*{ext}"))
        image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
    image_files = sorted(set(image_files))

    if not image_files:
        raise FileNotFoundError(
            f"No images found in '{input_dir}' with extensions {image_extensions}."
        )

    print(f"\n[Step 1] Found {len(image_files)} image(s) in '{input_dir}'.")

    all_od_patches: List[np.ndarray] = []
    all_conc_patches: List[np.ndarray] = []

    for img_path in tqdm(image_files, desc="Step 1 – Stain Unmixing"):
        name = img_path.stem
        print(f"  Processing: {img_path.name}")

        try:
            rgb = load_rgb_image(str(img_path))
        except Exception as exc:
            print(f"  [WARN] Failed to load '{img_path.name}': {exc}")
            continue

        H, W, _ = rgb.shape

        bg_i0 = get_background_mask(rgb, tolerance=0.01)
        bg_val = get_background_mask(rgb, tolerance=0.1)

        od_map = compute_optical_density(rgb, bg_i0, epsilon=epsilon)

        od_patches, positions, mask_patches = extract_patches_cover_all(
            od_map, patch_size=256, background_mask=bg_val
        )

        conc_patches = predict_concentration_batch(
            model, od_patches, device, batch_size, scaler=scaler,
        )

        saved_od = 0
        for idx, (od_p, conc_p) in enumerate(zip(od_patches, conc_patches)):
            np.save(
                os.path.join(patch_output_dir, f"{name}_{idx}.npy"),
                conc_p.astype(np.float32),
            )

            mp = mask_patches[idx]
            bg_ratio = np.sum(mp) / mp.size
            if bg_ratio <= background_threshold:
                np.save(
                    os.path.join(od_output_dir, f"{name}_OD_{idx}.npy"),
                    od_p.astype(np.float32),
                )
                saved_od += 1
                all_od_patches.append(od_p)
                all_conc_patches.append(conc_p)

        print(
            f"  Saved {len(conc_patches)} concentration patches; "
            f"{saved_od} OD patches (bg <= {background_threshold:.0%})."
        )

    print(
        f"\n[Step 1] Done. "
        f"Patches for Step 2 (same as OD patches saved): {len(all_od_patches)}."
    )
    return all_od_patches, all_conc_patches


# ===========================================================================
# Step 2 – Stain Matrix Estimation
# ===========================================================================

def _estimate_stain_matrix_per_patch(
    X: np.ndarray,
    Y: np.ndarray,
    max_iter: int = 1000,
) -> Tuple[np.ndarray, object, dict]:
    """
    Estimate stain matrix A (3×4) for a single patch.

    Minimises ||AX - Y||^2 subject to A >= 0 and ||A[:,j]||_2 = 1.
    Uses NNLS as an initial guess then refines with SLSQP.

    Args:
        X: Concentration matrix (4, N) – 4 stain channels.
        Y: OD matrix (3, N) – 3 colour channels (RGB).
        max_iter: Maximum SLSQP iterations.

    Returns:
        (A, result, loss_info) where A is (3, 4) with unit-norm columns.
    """
    m, _ = Y.shape   # m = 3
    k = X.shape[0]  # k = 4

    # Stage 1: NNLS initial guess
    A_init = np.zeros((m, k))
    for i in range(m):
        A_row, _ = nnls(X.T, Y[i])
        A_init[i] = A_row
    for j in range(k):
        norm_j = np.linalg.norm(A_init[:, j])
        A_init[:, j] = A_init[:, j] / norm_j if norm_j > 1e-10 else 1.0 / np.sqrt(m)

    # Stage 2: SLSQP with unit-column-norm constraints
    def objective(A_flat):
        return np.sum((A_flat.reshape(m, k) @ X - Y) ** 2)

    def gradient(A_flat):
        return (2.0 * (A_flat.reshape(m, k) @ X - Y) @ X.T).flatten()

    constraints = [
        {
            'type': 'eq',
            'fun': lambda A_flat, j=j: np.sum(A_flat.reshape(m, k)[:, j] ** 2) - 1.0,
        }
        for j in range(k)
    ]

    result = minimize(
        objective,
        A_init.flatten(),
        method='SLSQP',
        jac=gradient,
        bounds=[(0.0, None)] * (m * k),
        constraints=constraints,
        options={'maxiter': max_iter, 'ftol': 1e-9},
    )

    A = np.clip(result.x.reshape(m, k), 0.0, None)
    for j in range(k):
        norm_j = np.linalg.norm(A[:, j])
        A[:, j] = A[:, j] / norm_j if norm_j > 1e-10 else 1.0 / np.sqrt(m)

    loss = float(np.sum((A @ X - Y) ** 2))
    return A, result, {'loss': loss}


def _compute_patch_stats(
    conc_patches: List[np.ndarray],
    stain_matrices: List[np.ndarray],
    concentration_threshold: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Compute per-patch concentration mean fractions and per-stain RGB vectors.

    Global scalers = mean + 2*std per channel; if scaler <= 1e-10, use 1.0.

    Args:
        conc_patches: List of (H, W, 4) concentration arrays.
        stain_matrices: List of (3, 4) stain matrices (one per patch).
        concentration_threshold: Scaled-concentration threshold for foreground mask.

    Returns:
        (cons, EYs, Hs, LGs, OGs, n_valid)
        cons: (n, 4) – per-patch concentration mean fractions.
        EYs/Hs/LGs/OGs: (n, 3) – per-stain column vectors of A.
        n_valid: number of valid patches.
    """
    n = len(stain_matrices)
    assert len(conc_patches) == n

    all_X = np.concatenate(
        [cp.reshape(-1, 4).T for cp in conc_patches], axis=1
    )  # (4, total_N)
    scalers = np.zeros(4)
    for c in range(4):
        mean_c, std_c = np.mean(all_X[c]), np.std(all_X[c])
        scalers[c] = mean_c + 2.0 * std_c
        if scalers[c] <= 1e-10:
            scalers[c] = 1.0

    cons_list, EYs_list, Hs_list, LGs_list, OGs_list = [], [], [], [], []

    for A, cp in zip(stain_matrices, conc_patches):
        X = cp.reshape(-1, 4).T          # (4, N)
        X_sc = X / scalers[:, np.newaxis]  # (4, N)

        conc_means = np.zeros(4)
        for i in range(4):
            mask_i = X_sc[i] > concentration_threshold
            if np.any(mask_i):
                con_mask = np.array([np.mean(X_sc[c, mask_i]) for c in range(4)])
                s = con_mask.sum()
                conc_means[i] = con_mask[i] / s if s > 0 else 0.0

        cons_list.append(conc_means)
        EYs_list.append(A[:, 0])
        Hs_list.append(A[:, 1])
        LGs_list.append(A[:, 2])
        OGs_list.append(A[:, 3])

    return (
        np.array(cons_list),
        np.array(EYs_list),
        np.array(Hs_list),
        np.array(LGs_list),
        np.array(OGs_list),
        n,
    )


def _estimate_overall_stain_matrix(
    cons: np.ndarray,
    EYs: np.ndarray,
    Hs: np.ndarray,
    LGs: np.ndarray,
    OGs: np.ndarray,
    save_dir: str,
    top_percentage: float = 0.05,
    confidence_level: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate the domain stain matrix from per-patch statistics.

    Uses Mahalanobis-distance outlier rejection on the top-concentration patches.

    Args:
        cons: (n, 4) per-patch concentration mean fractions.
        EYs/Hs/LGs/OGs: (n, 3) per-stain RGB vectors.
        save_dir: Directory to write overall_stain_matrix.txt.
        top_percentage: Fraction of patches (per stain) to include.
        confidence_level: Chi-square confidence for outlier rejection.

    Returns:
        (wm, wm_normalized) both (4, 3).
        wm_normalized has unit row norms.
    """
    n_patches = cons.shape[0]
    sele_num = max(1, int(np.ceil(n_patches * top_percentage)))
    print(f"  Total patches: {n_patches}, selecting top {sele_num} per stain.")

    stain_labels = ['EY', 'H', 'LG', 'OG']
    stain_data = [EYs, Hs, LGs, OGs]
    stain_cons_idx = [0, 1, 2, 3]

    def _mahal_inliers(data: np.ndarray) -> np.ndarray:
        mean = np.mean(data, axis=0)
        cov = np.cov(data, rowvar=False) + np.eye(data.shape[1]) * 1e-6
        try:
            cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            cov_inv = np.linalg.pinv(cov)
        dists = np.array(
            [np.sqrt(np.maximum((r - mean) @ cov_inv @ (r - mean), 0.0)) for r in data]
        )
        thresh = np.sqrt(chi2.ppf(confidence_level, data.shape[1]))
        return np.where(dists < thresh)[0]

    wm = np.zeros((4, 3))
    inlier_counts = []

    for i, (label, vec_arr, ci) in enumerate(
        zip(stain_labels, stain_data, stain_cons_idx)
    ):
        top_idx = np.argsort(cons[:, ci])[::-1][:sele_num]
        inliers = _mahal_inliers(vec_arr[top_idx])
        wm[i] = np.mean(vec_arr[top_idx][inliers], axis=0)
        inlier_counts.append(len(inliers))
        print(f"  {label}: {len(inliers)}/{sele_num} inliers.")

    row_norms = np.linalg.norm(wm, axis=1, keepdims=True)
    wm_normalized = wm / np.maximum(row_norms, 1e-10)

    os.makedirs(save_dir, exist_ok=True)
    txt_path = os.path.join(save_dir, 'overall_stain_matrix.txt')

    with open(txt_path, 'w') as f:
        f.write("Overall Stain Matrix Estimation\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total patches:            {n_patches}\n")
        f.write(f"Top percentage:           {top_percentage * 100:.1f}%\n")
        f.write(f"Selected per stain:       {sele_num}\n")
        f.write(f"Confidence level:         {confidence_level * 100:.1f}%\n\n")
        f.write("Inliers after Mahalanobis outlier rejection:\n")
        for label, cnt in zip(stain_labels, inlier_counts):
            f.write(f"  {label}: {cnt}/{sele_num}\n")
        f.write("\n")
        f.write("=" * 60 + "\n")
        f.write("Overall Stain Matrix (wm_normalized, shape 4×3)\n")
        f.write("Row = stain (EY/H/LG/OG), Column = RGB channel\n")
        f.write("Each row has unit L2 norm.\n")
        f.write("=" * 60 + "\n\n")
        f.write("       R         G         B\n")
        for i, label in enumerate(stain_labels):
            r, g, b = wm_normalized[i]
            f.write(f"{label}:  {r:.6f}  {g:.6f}  {b:.6f}\n")
        f.write("\nNumPy array (4×3):\n")
        f.write("wm = np.array([\n")
        for i in range(4):
            r, g, b = wm_normalized[i]
            comma = "," if i < 3 else ""
            f.write(f"    [{r:.6f}, {g:.6f}, {b:.6f}]{comma}\n")
        f.write("])\n")
        wm_T = wm_normalized.T.tolist()
        f.write(
            "\nConfig file format for fixed_stain_matrix "
            "(transposed to 3×4, rows = RGB channels):\n"
        )
        f.write(f"fixed_stain_matrix = {wm_T}\n")

    print(f"  Stain matrix saved: {txt_path}")
    return wm, wm_normalized


def run_stain_matrix_estimation(
    all_od_patches: List[np.ndarray],
    all_conc_patches: List[np.ndarray],
    stain_matrix_dir: str,
    top_percentage: float = 0.05,
    confidence_level: float = 0.95,
    concentration_threshold: float = 0.1,
    max_iter: int = 1000,
    sample_number: Optional[int] = None,
) -> np.ndarray:
    """
    Step 2: Estimate the domain stain matrix from in-memory patch lists.

    Args:
        all_od_patches: List of (H, W, 3) OD arrays (from Step 1).
        all_conc_patches: List of (H, W, 4) concentration arrays (from Step 1).
        stain_matrix_dir: Directory to save overall_stain_matrix.txt.
        top_percentage: Fraction of top-concentration patches for global estimation.
        confidence_level: Mahalanobis outlier rejection confidence.
        concentration_threshold: Scaled-concentration cut-off for foreground mask
                                 (default: 0.1).
        max_iter: Maximum SLSQP iterations per patch (default: 1000).
        sample_number: If not None, randomly sample this many patches (default: None,
                       meaning all patches are used).

    Returns:
        wm_normalized: (4, 3) float32 stain matrix with unit row norms.
    """
    n_total = len(all_od_patches)
    print(f"\n[Step 2] Estimating stain matrices from {n_total} patches.")

    indices = list(range(n_total))
    if sample_number is not None and sample_number < n_total:
        rng = np.random.default_rng(42)
        indices = sorted(rng.choice(indices, size=sample_number, replace=False).tolist())
        print(f"  Randomly sampled {sample_number} patches for estimation.")

    stain_matrices: List[np.ndarray] = []
    valid_conc: List[np.ndarray] = []

    for i in tqdm(indices, desc="Step 2 – Per-patch matrix estimation"):
        X = all_conc_patches[i].reshape(-1, 4).T   # (4, N)
        Y = all_od_patches[i].reshape(-1, 3).T      # (3, N)
        try:
            A, _, _ = _estimate_stain_matrix_per_patch(X, Y, max_iter=max_iter)
            stain_matrices.append(A)
            valid_conc.append(all_conc_patches[i])
        except Exception as exc:
            print(f"  [WARN] Patch {i} failed: {exc}")

    print(f"  Successfully estimated {len(stain_matrices)} per-patch matrices.")

    if len(stain_matrices) == 0:
        raise RuntimeError("No stain matrices could be estimated. Check your data.")

    cons, EYs, Hs, LGs, OGs, _ = _compute_patch_stats(
        valid_conc, stain_matrices,
        concentration_threshold=concentration_threshold,
    )

    _, wm_normalized = _estimate_overall_stain_matrix(
        cons, EYs, Hs, LGs, OGs,
        save_dir=stain_matrix_dir,
        top_percentage=top_percentage,
        confidence_level=confidence_level,
    )

    print(f"\n[Step 2] Overall stain matrix (wm_normalized, 4×3):")
    for i, label in enumerate(['EY', 'H', 'LG', 'OG']):
        r, g, b = wm_normalized[i]
        print(f"  {label}:  R={r:.4f}  G={g:.4f}  B={b:.4f}")

    return wm_normalized


# ===========================================================================
# Step 3 – Model Fine-tuning
# ===========================================================================

def _plot_training_history(history: dict, save_path: str) -> None:
    """Save a three-panel training-history plot (loss, rec-loss, lr)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Fine-tune Training History', fontsize=16)
    epochs = range(1, len(history['train_total_loss']) + 1)

    axes[0].plot(epochs, history['train_total_loss'], 'b-', label='Train', linewidth=2)
    axes[0].plot(epochs, history['val_total_loss'], 'r--', label='Val', linewidth=2)
    axes[0].set_title('Total Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history['train_reconstruction_loss'], 'b-', label='Train', linewidth=2)
    axes[1].plot(epochs, history['val_reconstruction_loss'], 'r--', label='Val', linewidth=2)
    axes[1].set_title('Reconstruction Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(epochs, history['learning_rates'], 'g-', linewidth=2)
    axes[2].set_title('Learning Rate')
    axes[2].set_xlabel('Epoch')
    axes[2].set_yscale('log')
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Training history plot saved: {save_path}")


def run_finetune(
    da_config: configparser.ConfigParser,
    od_output_dir: str,
    base_model_path: str,
    finetuned_model_dir: str,
    wm_normalized: np.ndarray,
) -> str:
    """
    Step 3: Fine-tune the source model with the estimated stain matrix.

    The estimated wm_normalized has shape (4, 3) – rows are stains, columns are
    RGB channels.  The finetune trainer expects fixed_stain_matrix in (3, 4)
    format: [[EY_R, H_R, LG_R, OG_R], [EY_G, ...], [EY_B, ...]].
    This function transposes accordingly before passing the matrix.

    Args:
        da_config: Parsed domain_adaptation_config.ini.
        od_output_dir: Directory containing OD .npy patches (training data).
        base_model_path: Path to the source model checkpoint.
        finetuned_model_dir: Directory to save the fine-tuned model.
        wm_normalized: (4, 3) estimated stain matrix with unit row norms.

    Returns:
        Path to the best fine-tuned model checkpoint (unet2_stain_best.pth).
    """
    print(f"\n[Step 3] Starting model fine-tuning.")
    os.makedirs(finetuned_model_dir, exist_ok=True)

    fixed_sm_list: List[List[float]] = wm_normalized.T.tolist()  # (3, 4)
    print("  Fixed stain matrix (3×4, rows = R/G/B, columns = EY/H/LG/OG):")
    for row in fixed_sm_list:
        print(f"    {[round(v, 6) for v in row]}")

    ft_sec = da_config['FINETUNE']
    da_sec = da_config['DOMAIN_ADAPTATION']

    device_str = da_sec.get('device', 'cuda')
    gpu_id_str = da_sec.get('gpu_id', '').strip()

    if device_str == 'cuda' and not torch.cuda.is_available():
        print("  [WARN] CUDA not available, switching to CPU.")
        device_str = 'cpu'
    elif device_str == 'cuda' and gpu_id_str:
        try:
            gpu_id = int(gpu_id_str)
            if 0 <= gpu_id < torch.cuda.device_count():
                device_str = f'cuda:{gpu_id}'
                torch.cuda.set_device(gpu_id)
            else:
                device_str = 'cuda:0'
                torch.cuda.set_device(0)
        except ValueError:
            pass
    print(f"  Device: {device_str}")

    batch_size = int(ft_sec.get('batch_size', 32))
    num_epochs = int(ft_sec.get('num_epochs', 10))
    learning_rate = float(ft_sec.get('learning_rate', 1e-3))
    weight_decay = float(ft_sec.get('weight_decay', 1e-4))
    early_stopping_patience = int(ft_sec.get('early_stopping_patience', 5))
    save_every = int(ft_sec.get('save_every', 10))
    optimizer_type = ft_sec.get('optimizer', 'adamw')
    scheduler_patience = int(ft_sec.get('scheduler_patience', 5))
    scheduler_factor = float(ft_sec.get('scheduler_factor', 0.1))
    min_lr = float(ft_sec.get('min_lr', 1e-8))
    reconstruction_weight = float(ft_sec.get('reconstruction_weight', 1.0))
    compute_scaler_mode = ft_sec.get('compute_scaler_mode', 'c99')
    dropout_keep_prob = float(ft_sec.get('dropout_keep_prob', 0.95))
    channel_names = ['EY', 'H', 'LG', 'OG']

    checkpoint = torch.load(base_model_path, map_location=device_str, weights_only=False)

    base_scaler: Optional[ConcentrationScaler] = None
    if 'scaler' in checkpoint and checkpoint['scaler'] is not None:
        si = checkpoint['scaler']
        base_scaler = ConcentrationScaler(channel_names=si['channel_names'])
        base_scaler.means = si['means']
        base_scaler.stds = si['stds']
        base_scaler.scaling_factors = si['scaling_factors']
        base_scaler.is_fitted = si['is_fitted']
        print(f"  Base model scaler loaded; scaling_factors = {base_scaler.scaling_factors}")

    print(f"  Computing concentration scaler (mode: {compute_scaler_mode})...")
    initial_loader, _, _ = create_data_loaders(
        data_dir=od_output_dir,
        batch_size=batch_size,
        num_workers=0,
        validation_split=0.0,
        random_seed=42,
        scaler=None,
        fixed_stain_matrix=fixed_sm_list,
        horizontal_flip_prob=0.0,
        vertical_flip_prob=0.0,
        rotation_prob=0.0,
        use_concentration=False,
    )

    base_model_for_scaler = UNet2(n_channels=3, n_classes=4, scaler=base_scaler)
    base_model_for_scaler.load_state_dict(checkpoint['model_state_dict'], strict=False)

    scaler = create_concentration_scaler_c99_from_predictions(
        model=base_model_for_scaler,
        train_loader=initial_loader,
        channel_names=channel_names,
        device=device_str,
        fixed_c5=0.01,
    )
    print(f"  Scaler ready; scaling_factors = {scaler.scaling_factors}")

    train_loader, _, data_info = create_data_loaders(
        data_dir=od_output_dir,
        batch_size=batch_size,
        num_workers=0,
        validation_split=0.0,
        random_seed=42,
        scaler=scaler,
        fixed_stain_matrix=fixed_sm_list,
        horizontal_flip_prob=0.0,
        vertical_flip_prob=0.0,
        rotation_prob=0.0,
        use_concentration=False,
    )
    val_loader = train_loader
    print(f"  Training samples: {data_info['train_samples']}")

    model = UNet2(n_channels=3, n_classes=4, bilinear=True,
                  dropout_keep_prob=dropout_keep_prob, scaler=scaler)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    print("  Model weights loaded for fine-tuning.")

    fixed_sm_tensor = torch.tensor(fixed_sm_list, dtype=torch.float32)

    trainer = UNet2Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_type='basic',
        reconstruction_weight=reconstruction_weight,
        concentration_weight=0.0,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        optimizer_type=optimizer_type,
        scheduler_patience=scheduler_patience,
        scheduler_factor=scheduler_factor,
        min_lr=min_lr,
        device=device_str,
        save_dir=finetuned_model_dir,
        model_name='unet2_stain',
        scaler=scaler,
        train_eval=False,
        fixed_stain_matrix=fixed_sm_tensor,
        best_epoch_metric='val_total_loss',
    )

    print(f"  Training for up to {num_epochs} epoch(s) "
          f"(early stopping patience = {early_stopping_patience})...")
    t0 = time.time()
    history = trainer.train(
        num_epochs=num_epochs,
        early_stopping_patience=early_stopping_patience,
        save_every=save_every,
    )
    elapsed = time.time() - t0
    print(f"  Training finished in {elapsed:.1f}s ({elapsed / 60:.1f} min).")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    history_plot_path = os.path.join(finetuned_model_dir, f'training_history_{ts}.png')
    _plot_training_history(history, history_plot_path)

    finetuned_model_path = os.path.join(finetuned_model_dir, 'unet2_stain_best.pth')
    print(f"  Fine-tuned model: {finetuned_model_path}")
    return finetuned_model_path


# ===========================================================================
# Configuration loading
# ===========================================================================

def load_config(config_path: str) -> configparser.ConfigParser:
    """
    Load a domain-adaptation config file.

    Args:
        config_path: Path to the .ini file.

    Returns:
        Parsed ConfigParser object.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    cfg = configparser.ConfigParser()
    cfg.read(config_path, encoding='utf-8')
    return cfg


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    """Entry point for the domain adaptation pipeline."""
    parser = argparse.ArgumentParser(
        description='Domain Adaptation Pipeline for Stain Unmixing'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/domain_adaptation_config.ini',
        help='Path to domain adaptation config file.',
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Domain Adaptation Pipeline")
    print("=" * 60)

    cfg = load_config(args.config)
    da_sec = cfg['DOMAIN_ADAPTATION']
    inf_sec = cfg['INFERENCE']
    est_sec = cfg['ESTIMATION']

    input_dir = da_sec['input_dir']
    model_path = da_sec['model_path']
    output_base = da_sec['output_base_dir']

    patch_output_dir = os.path.join(output_base, 'patch_output')
    od_output_dir = os.path.join(output_base, 'od_output')
    stain_matrix_dir = os.path.join(output_base, 'stain_matrix')
    finetuned_model_dir = os.path.join(output_base, 'finetuned_model')

    batch_size = int(inf_sec.get('batch_size', 64))
    ext_str = inf_sec.get('image_extensions', '.jpg,.jpeg,.tif,.tiff,.png,.bmp')
    image_extensions = [e.strip() for e in ext_str.split(',')]

    top_percentage = float(est_sec.get('top_percentage', 0.05))
    confidence_level = float(est_sec.get('confidence_level', 0.95))

    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"input_dir not found: '{input_dir}'")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"model_path not found: '{model_path}'")

    device_str = da_sec.get('device', 'cuda')
    gpu_id_str = da_sec.get('gpu_id', '').strip()
    if device_str == 'cuda' and not torch.cuda.is_available():
        print("[WARN] CUDA not available, falling back to CPU.")
        device_str = 'cpu'
    elif device_str == 'cuda' and gpu_id_str:
        try:
            gpu_id = int(gpu_id_str)
            if 0 <= gpu_id < torch.cuda.device_count():
                device_str = f'cuda:{gpu_id}'
                torch.cuda.set_device(gpu_id)
        except ValueError:
            pass
    device_obj = torch.device(device_str)
    print(f"Device: {device_obj}")

    print("\nLoading source model...")
    model = load_model(model_path, device_obj)

    source_scaler: Optional[ConcentrationScaler] = None
    checkpoint = torch.load(model_path, map_location=device_obj, weights_only=False)
    if 'scaler' in checkpoint and checkpoint['scaler'] is not None:
        si = checkpoint['scaler']
        source_scaler = ConcentrationScaler(channel_names=si['channel_names'])
        source_scaler.means = si['means']
        source_scaler.stds = si['stds']
        source_scaler.scaling_factors = si['scaling_factors']
        source_scaler.is_fitted = si['is_fitted']
        print(f"Source model scaler loaded; scaling_factors = {source_scaler.scaling_factors}")
    else:
        print("No scaler found in source model checkpoint.")

    # ================================================================
    # Step 1 – Stain Unmixing
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 1: Stain Unmixing")
    print("=" * 60)
    all_od_patches, all_conc_patches = run_stain_unmixing(
        input_dir=input_dir,
        model=model,
        device=device_obj,
        patch_output_dir=patch_output_dir,
        od_output_dir=od_output_dir,
        image_extensions=image_extensions,
        batch_size=batch_size,
        scaler=source_scaler,
    )

    # ================================================================
    # Step 2 – Stain Matrix Estimation
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 2: Stain Matrix Estimation")
    print("=" * 60)
    wm_normalized = run_stain_matrix_estimation(
        all_od_patches=all_od_patches,
        all_conc_patches=all_conc_patches,
        stain_matrix_dir=stain_matrix_dir,
        top_percentage=top_percentage,
        confidence_level=confidence_level,
    )

    # ================================================================
    # Step 3 – Model Fine-tuning
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 3: Model Fine-tuning")
    print("=" * 60)
    finetuned_model_path = run_finetune(
        da_config=cfg,
        od_output_dir=od_output_dir,
        base_model_path=model_path,
        finetuned_model_dir=finetuned_model_dir,
        wm_normalized=wm_normalized,
    )

    # ================================================================
    # Summary
    # ================================================================
    print("\n" + "=" * 60)
    print("Domain Adaptation Complete!")
    print("=" * 60)
    print(f"  patch_output (concentration) : {patch_output_dir}")
    print(f"  od_output                    : {od_output_dir}")
    print(f"  stain_matrix txt             : "
          f"{os.path.join(stain_matrix_dir, 'overall_stain_matrix.txt')}")
    print(f"  finetuned model              : {finetuned_model_path}")


if __name__ == "__main__":
    main()
