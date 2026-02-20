"""
RGB Image Inference Script
Process RGB images and predict stain concentrations using a trained U-Net model

Features:
1. Read RGB images from image files (png/jpg/bmp/tif) or directories
2. Compute background mask and optical density (OD) images
3. Split OD images into 256x256 patches
4. Predict concentration for each patch using the model
5. Stitch concentration patches into a full concentration map
6. Reconstruct RGB images using the stain matrix

Usage:
    python inference.py --config config/inference_config.ini
"""

import os
import sys

# Resolve OpenMP library conflict
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import numpy as np
import argparse
import warnings
from PIL import Image
from tqdm import tqdm
import ast
import glob

warnings.filterwarnings('ignore')

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.models.unet2 import UNet2
from src.utils.config_parser import ConfigParser, str_to_bool
from src.utils.concentration_scaling import load_scaler_from_model


def get_image_files(input_path: str) -> list:
    """
    Get list of image files from input path.
    
    Args:
        input_path: Path to image file or directory
    
    Returns:
        List of image file paths
    """
    # Supported image formats
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
    
    if os.path.isfile(input_path):
        # Single file
        return [input_path]
    elif os.path.isdir(input_path):
        # Directory: get all image files
        image_files = []
        for ext in image_extensions:
            # Match both lower and upper case
            image_files.extend(glob.glob(os.path.join(input_path, f'*{ext}')))
            image_files.extend(glob.glob(os.path.join(input_path, f'*{ext.upper()}')))
        
        # Deduplicate and sort
        image_files = sorted(list(set(image_files)))
        
        if len(image_files) == 0:
            raise ValueError(f"No image files found in directory {input_path}")
        
        print(f"Found {len(image_files)} image files in directory {input_path}")
        return image_files
    else:
        raise FileNotFoundError(f"Path does not exist: {input_path}")


def load_image(image_path: str, verbose: bool = True) -> np.ndarray:
    """
    Load image from file.
    
    Args:
        image_path: Path to image file (png/jpg/bmp/tif)
        verbose: Whether to print detailed information
    
    Returns:
        RGB image array of shape (H, W, 3), values in 0-255
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")
    
    # Read image using PIL
    img = Image.open(image_path)
    
    # Convert to RGB format (if other format)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Convert to numpy array
    img_array = np.array(img, dtype=np.uint8)
    
    if verbose:
        print(f"    Size: {img_array.shape[0]} x {img_array.shape[1]}, value range: [{img_array.min()}, {img_array.max()}]")
    
    return img_array


def get_background_mask(
    image: np.ndarray, 
    background_mask_mode: str = 'auto',
    tolerance: float = 0.01,
    mask_threshold: float = 1.8,
    verbose: bool = True
) -> np.ndarray:
    """
    Get background mask for an image.
    
    Args:
        image: Image array in RGB format (H, W, 3), values in 0-255
        background_mask_mode: 'auto' for adaptive method, 'manual' for threshold method
        tolerance: Tolerance for adaptive background detection (default: 0.01, only used in 'auto' mode)
        mask_threshold: Threshold for manual background detection (default: 2.5, only used in 'manual' mode)
                       RGB intensity sum > mask_threshold pixels are considered background
        verbose: Whether to print detailed information
    
    Returns:
        Boolean mask where True indicates background pixels
    """
    # Normalize to 0-1 range and round to 2 decimal places
    normalized = np.round(image.astype(np.float32) / 255.0, 2)
    
    # Calculate RGB intensity sum for each pixel
    rgb_sum = np.sum(normalized, axis=2)
    
    # Round to 2 decimal places to ensure consistency
    rgb_sum = np.round(rgb_sum, 2)
    
    if background_mask_mode == 'auto':
        # Adaptive method: find most frequent RGB intensity sum
        unique_values, counts = np.unique(rgb_sum, return_counts=True)
        most_frequent_value = unique_values[np.argmax(counts)]
        
        # Check if most_frequent_value is too low (indicates potential issue)
        if most_frequent_value < 1.8:
            raise ValueError(
                f"Most frequent RGB intensity sum ({most_frequent_value:.2f}) is too low (< 1.8). "
            )
        
        # Background pixels: RGB sum >= m - tolerance
        background_mask = rgb_sum >= (most_frequent_value - tolerance)
    else:
        # Manual method: use fixed threshold
        background_mask = rgb_sum >= mask_threshold
    
    if verbose:
        bg_percent = 100.0 * np.sum(background_mask) / background_mask.size
        if background_mask_mode == 'auto':
            print(f"    Background detection: RGB sum={most_frequent_value:.2f}, background pixels={bg_percent:.2f}%")
        else:
            print(f"    Background detection: threshold={mask_threshold}, background pixels={bg_percent:.2f}%")
    
    return background_mask


def compute_optical_density(
    image: np.ndarray,
    background_mask: np.ndarray,
    epsilon: float = 0.5,
    verbose: bool = True
) -> tuple:
    """
    Compute optical density from RGB image.
    
    OD = -log10(I / I0), where:
    - I: pixel intensity (0-255)
    - I0: reference intensity (background mean RGB intensity for this image)
    
    Args:
        image: Image array in RGB format (H, W, 3), values in 0-255
        background_mask: Boolean mask where True indicates background pixels
        epsilon: Small value to avoid log(0)
        verbose: Whether to print detailed information
    
    Returns:
        Tuple of:
        - OD image array of shape (H, W, 3) with OD values for R, G, B channels
        - OD_background: -log10(I0/255) of shape (3,)
    """
    # Calculate reference intensity I0 from background pixels
    if np.sum(background_mask) > 0:
        # Use mean of background pixels as reference
        background_rgb = image[background_mask]  # Shape: (n_bg_pixels, 3)
        I0 = np.mean(background_rgb, axis=0)  # Shape: (3,) - mean for R, G, B
    else:
        # Fallback: use maximum intensity if no background detected
        I0 = np.array([255.0, 255.0, 255.0])
    
    # Ensure I0 is not too small
    I0 = np.maximum(I0, epsilon)
    
    # Compute OD: -log10(I / I0)
    # Add epsilon to avoid log(0)
    image_float = image.astype(np.float32) + epsilon
    od_image = -np.log10(image_float / I0.reshape(1, 1, 3))
    
    # Clip negative values (can occur if I > I0)
    od_image = np.maximum(od_image, 0.0)
    
    # Compute OD_background: -log10(I0/255)
    od_background = -np.log10(I0 / 255.0)
    
    if verbose:
        print(f"    OD range: [{od_image.min():.4f}, {od_image.max():.4f}], OD_bg: [{od_background.min():.4f}, {od_background.max():.4f}]")
    
    return od_image, od_background


def crop_to_patches(
    od_image: np.ndarray,
    patch_size: int = 256,
    stride: int = 256,
    verbose: bool = True
) -> tuple:
    """
    Crop OD image into patches.
    
    Args:
        od_image: OD image of shape (H, W, 3)
        patch_size: Size of each patch (default: 256)
        stride: Stride for cropping (default: 256, no overlap except edges)
        verbose: Whether to print detailed information
    
    Returns:
        Tuple of:
        - patches: List of patches, each of shape (patch_size, patch_size, 3)
        - positions: List of (row, col) positions for each patch
    """
    H, W, C = od_image.shape
    patches = []
    positions = []
    
    # Calculate number of patches needed
    n_rows = (H - patch_size) // stride + 1
    n_cols = (W - patch_size) // stride + 1
    
    # If the last row/column has remainder, add extra patch (allow overlap)
    if (H - patch_size) % stride != 0:
        n_rows += 1
    if (W - patch_size) % stride != 0:
        n_cols += 1
    
    for i in range(n_rows):
        for j in range(n_cols):
            # Calculate patch position
            row_start = i * stride
            col_start = j * stride
            
            # Ensure patch does not exceed image boundary
            if row_start + patch_size > H:
                row_start = H - patch_size
            if col_start + patch_size > W:
                col_start = W - patch_size
            
            # Extract patch
            patch = od_image[row_start:row_start+patch_size, col_start:col_start+patch_size, :]
            
            patches.append(patch)
            positions.append((row_start, col_start))
    
    if verbose:
        print(f"    Split into {len(patches)} patches ({n_rows}x{n_cols})")
    
    return patches, positions


def predict_patches(
    patches: list,
    model: torch.nn.Module,
    device: str,
    scaler=None,
    verbose: bool = True
) -> list:
    """
    Predict concentration for each patch using the model.
    
    Args:
        patches: List of OD patches, each of shape (256, 256, 3)
        model: Trained model
        device: Device to use (cuda/cpu)
        scaler: Concentration scaler (optional)
        verbose: Whether to show progress bar
    
    Returns:
        List of concentration patches, each of shape (256, 256, 4)
    """
    model.eval()
    concentration_patches = []
    
    with torch.no_grad():
        iterator = tqdm(patches, desc="    Predicting", ncols=80, leave=False) if verbose else patches
        for patch in iterator:
            # Convert to tensor: (256, 256, 3) -> (1, 3, 256, 256)
            patch_tensor = torch.from_numpy(patch).float().permute(2, 0, 1).unsqueeze(0).to(device)
            
            # Model prediction
            outputs = model(patch_tensor)
            
            # Extract concentration prediction
            if isinstance(outputs, tuple):
                concentration_pred = outputs[1]  # (1, 4, 256, 256)
            else:
                concentration_pred = outputs
            
            # Convert to numpy: (1, 4, 256, 256) -> (256, 256, 4)
            concentration_np = concentration_pred.cpu().numpy()[0].transpose(1, 2, 0)
            
            # If scaler available, inverse-scale to original scale
            if scaler is not None:
                concentration_np = scaler.inverse_scale_concentrations(concentration_np)
            
            concentration_patches.append(concentration_np)
    
    return concentration_patches


def stitch_patches(
    patches: list,
    positions: list,
    image_shape: tuple,
    patch_size: int = 256,
    verbose: bool = True
) -> np.ndarray:
    """
    Stitch concentration patches into full concentration map.
    
    If patches overlap, compute average values.
    
    Args:
        patches: List of concentration patches, each of shape (256, 256, 4)
        positions: List of (row, col) positions for each patch
        image_shape: Original image shape (H, W)
        patch_size: Size of each patch
        verbose: Whether to print detailed information
    
    Returns:
        Concentration map of shape (H, W, 4)
    """
    H, W = image_shape
    n_stains = patches[0].shape[2]
    
    # Initialize concentration map and count map (for averaging overlapping regions)
    concentration_map = np.zeros((H, W, n_stains), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.int32)
    
    # Stitch patches
    for patch, (row, col) in zip(patches, positions):
        concentration_map[row:row+patch_size, col:col+patch_size, :] += patch
        count_map[row:row+patch_size, col:col+patch_size] += 1
    
    # Compute average (handle overlapping regions)
    count_map = np.maximum(count_map, 1)
    concentration_map = concentration_map / count_map[:, :, np.newaxis]
    
    if verbose:
        overlap_pixels = np.sum(count_map > 1)
        overlap_percent = 100.0 * overlap_pixels / (H * W)
        if overlap_percent > 0:
            print(f"    Stitching complete, overlapping pixels={overlap_percent:.2f}%")
    
    return concentration_map


def save_results(
    concentration_map: np.ndarray,
    od_background: np.ndarray,
    output_dir: str,
    channel_names: list,
    image_basename: str = None,
    stain_matrix: np.ndarray = None,
    do_reconstruction: bool = True
):
    """
    Save all results to output directory.

    Args:
        concentration_map: Concentration map of shape (H, W, 4)
        od_background: OD background of shape (3,)
        output_dir: Output directory
        channel_names: List of channel names
        image_basename: Base name for the image (without extension), if None, use default names
        stain_matrix: Stain matrix of shape (3, 4); required only when do_reconstruction=True
        do_reconstruction: If True, generate reconstructed_RGB_* files; if False, only save concentration and OD_background
    """
    os.makedirs(output_dir, exist_ok=True)

    prefix = f"{image_basename}_" if image_basename else ""

    H, W, n_stains = concentration_map.shape

    # 1. Save OD_background.txt
    od_bg_path = os.path.join(output_dir, f'{prefix}OD_background.txt')
    with open(od_bg_path, 'w') as f:
        for i, value in enumerate(od_background):
            f.write(f"{value:.8f}\n")
    print(f"  OD_background saved: {os.path.basename(od_bg_path)}")

    # 2. Save concentration.npy (using float32)
    conc_path = os.path.join(output_dir, f'{prefix}concentration.npy')
    np.save(conc_path, concentration_map.astype(np.float32))
    print(f"  Concentration map saved: {os.path.basename(conc_path)}")

    if not do_reconstruction or stain_matrix is None:
        return

    # 3. Reconstruct RGB image for each stain channel
    for i in range(n_stains):
        conc_channel = concentration_map[:, :, i]
        stain_vector = stain_matrix[:, i]
        od_recon = conc_channel[:, :, np.newaxis] * stain_vector.reshape(1, 1, 3)
        rgb_single = 255.0 * np.power(10.0, -od_recon)
        rgb_single = np.clip(rgb_single, 0.0, 255.0).astype(np.uint8)
        channel_name = channel_names[i] if i < len(channel_names) else f"Channel_{i}"
        rgb_path = os.path.join(output_dir, f'{prefix}reconstructed_RGB_{channel_name}.png')
        Image.fromarray(rgb_single).save(rgb_path)
        print(f"  Reconstructed RGB image ({channel_name}) saved: {os.path.basename(rgb_path)}")

    # 4. Reconstruct full RGB image
    conc_flat = concentration_map.reshape(-1, n_stains)
    od_recon_flat = conc_flat @ stain_matrix.T
    od_recon = od_recon_flat.reshape(H, W, 3)
    od_recon_with_bg = od_recon + od_background.reshape(1, 1, 3)
    rgb_full = 255.0 * np.power(10.0, -od_recon_with_bg)
    rgb_full = np.clip(rgb_full, 0.0, 255.0).astype(np.uint8)
    try:
        rgb_full_path = os.path.join(output_dir, f'{prefix}reconstructed_RGB_all.png')
        Image.fromarray(rgb_full).save(rgb_full_path)
        print(f"  Full reconstructed RGB image saved: {os.path.basename(rgb_full_path)}")
    except Exception as e:
        print(f"  Failed to save full reconstructed RGB image: {e}")
        import traceback
        traceback.print_exc()


def _load_stain_matrix_from_file(txt_path: str) -> np.ndarray:
    """
    Read fixed_stain_matrix from the last line of an overall_stain_matrix.txt file.

    Expected last-line format (produced by Domain_adaptation.py):
        fixed_stain_matrix = [[...], [...], [...]]

    Args:
        txt_path: Path to the overall_stain_matrix.txt file.

    Returns:
        np.ndarray of shape (3, 4).

    Raises:
        FileNotFoundError / ValueError on failure.
    """
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"Stain matrix file not found: {txt_path}")

    with open(txt_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in reversed(lines):
        stripped = line.strip()
        if stripped.startswith('fixed_stain_matrix'):
            _, _, rhs = stripped.partition('=')
            matrix_list = ast.literal_eval(rhs.strip())
            matrix = np.array(matrix_list, dtype=np.float32)
            if matrix.shape != (3, 4):
                raise ValueError(
                    f"Stain matrix shape error: {matrix.shape}, expected (3, 4)"
                )
            return matrix

    raise ValueError(
        f"No 'fixed_stain_matrix = ...' line found in {txt_path}"
    )


def _load_stain_matrix_from_config(raw_config) -> 'np.ndarray | None':
    """
    Load fixed_stain_matrix from config, supporting two modes:

    1. fixed_stain_matrix_dir — path to an overall_stain_matrix.txt file;
       the matrix is read from the last ``fixed_stain_matrix = ...`` line.
    2. fixed_stain_matrix — inline 3x4 nested-list literal (legacy).

    Args:
        raw_config: configparser.ConfigParser with the [TESTING] section.

    Returns:
        np.ndarray of shape (3, 4), or None on error.
    """
    sm_dir = raw_config.get('TESTING', 'fixed_stain_matrix_dir', fallback=None)
    if sm_dir is not None and sm_dir.strip():
        try:
            matrix = _load_stain_matrix_from_file(sm_dir.strip())
            print(f"Stain matrix loaded from file: {sm_dir.strip()}")
            return matrix
        except Exception as e:
            print(f"Failed to load stain matrix from file: {e}")
            return None

    sm_str = raw_config.get('TESTING', 'fixed_stain_matrix', fallback=None)
    if sm_str is not None:
        try:
            sm_list = ast.literal_eval(sm_str) if isinstance(sm_str, str) else sm_str
            matrix = np.array(sm_list, dtype=np.float32)
            if matrix.shape != (3, 4):
                raise ValueError(
                    f"Stain matrix shape error: {matrix.shape}, expected (3, 4)"
                )
            return matrix
        except Exception as e:
            print(f"Failed to parse inline fixed_stain_matrix: {e}")
            return None

    print("Error: Do_reconstruction=true requires either "
          "fixed_stain_matrix_dir or fixed_stain_matrix in config")
    return None


def main():
    parser = argparse.ArgumentParser(description='RGB Image Inference - Stain Concentration Prediction')
    parser.add_argument('--config', type=str, default='./config/inference_config.ini',
                       help='Configuration file path')
    
    args = parser.parse_args()
    
    try:
        config_parser = ConfigParser(args.config)
        config = config_parser.get_all_config()
        print("Configuration loaded successfully\n")
    except Exception as e:
        print(f"Configuration loading failed: {e}")
        return
    
    raw_config = config_parser.config
    test_data_dir = config['data']['test_data_dir']
    model_path = config['testing']['model_path']
    output_dir = raw_config.get('PATHS', 'output_dir', fallback='./output')
    device = config['device']
    
    background_mask_mode = 'auto'
    tolerance = 0.01
    mask_threshold = 1.5
    
    epsilon = 0.5
    patch_size = raw_config.getint('TESTING', 'patch_size', fallback=256)
    patch_stride = raw_config.getint('TESTING', 'patch_stride', fallback=256)

    do_reconstruction = raw_config.getboolean('TESTING', 'Do_reconstruction', fallback=True)

    stain_matrix = None
    if do_reconstruction:
        stain_matrix = _load_stain_matrix_from_config(raw_config)
        if stain_matrix is None:
            return
        print(f"Stain Matrix:")
        print(stain_matrix)
    else:
        print("Do_reconstruction=false: skipping reconstructed RGB generation")
    print()
    
    channel_names = config['visualization']['channel_names']
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, switching to CPU")
        device = 'cpu'
    
    print(f"Using device: {device}\n")
    
    # ===== Step 1: Get image file list =====
    print("=" * 60)
    print("Step 1/7: Get image files")
    print("=" * 60)
    try:
        image_files = get_image_files(test_data_dir)
        print(f"Found {len(image_files)} image files in total")
        for i, f in enumerate(image_files[:5], 1):
            print(f"  {i}. {os.path.basename(f)}")
        if len(image_files) > 5:
            print(f"  ... and {len(image_files) - 5} more files")
    except Exception as e:
        print(f"Error: {e}")
        return
    print()
    
    # ===== Step 2: Load model (load once) =====
    print("=" * 60)
    print("Step 2/7: Load model")
    print("=" * 60)
    
    if not os.path.exists(model_path):
        print(f"Error: Model file does not exist - {model_path}")
        return
    
    use_scaling = raw_config.get('TESTING', 'use_concentration_scaling', fallback='auto')
    scaler = None
    
    if use_scaling == 'auto':
        try:
            scaler = load_scaler_from_model(model_path)
            if scaler:
                print("Automatically loaded concentration scaler from model file")
            else:
                print("No concentration scaler found in model file, using raw data")
        except Exception as e:
            print(f"Error loading scaler: {e}")
            print("Using raw data")
    elif use_scaling == 'true':
        scaler = load_scaler_from_model(model_path)
        if not scaler:
            print("Error: Config requires scaling but no scaler found in model file")
            return
        print("Forced use of concentration scaler")
    else:
        print("Config set to not use concentration scaling")
    
    try:
        print("Creating model...")
        
        model = UNet2(
            n_channels=config['model']['n_channels'],
            n_classes=config['model']['n_classes'],
            dropout_keep_prob=config['model'].get('dropout_keep_prob', 0.95)
        )
        
        model_type = config['model'].get('model_type', 'unet2')
        print(f"Using model type: {model_type}")
        
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        model = model.to(device)
        model.eval()
        
        print(f"Model loaded successfully: {model_path}")
        
        model_info = model.get_model_info()
        print(f"  Total model parameters: {model_info['total_parameters']:,}")
        print()
        
    except Exception as e:
        print(f"Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # ===== Steps 3-7: Batch process all images =====
    print("\n" + "=" * 60)
    print(f"Step 3/7: Start batch processing {len(image_files)} images")
    print("=" * 60)
    
    for idx, image_path in enumerate(image_files, 1):
        print(f"\n{'='*60}")
        print(f"Processing image [{idx}/{len(image_files)}]: {os.path.basename(image_path)}")
        print(f"{'='*60}")
        
        try:
            image_basename = os.path.splitext(os.path.basename(image_path))[0]
            
            print(f"  [1/5] Loading image...")
            image = load_image(image_path)
            
            print(f"  [2/5] Computing background mask...")
            background_mask = get_background_mask(
                image, 
                background_mask_mode=background_mask_mode,
                tolerance=tolerance,
                mask_threshold=mask_threshold
            )
            
            print(f"  [3/5] Computing optical density...")
            od_image, od_background = compute_optical_density(
                image, background_mask, epsilon=epsilon
            )
            
            print(f"  [4/5] Splitting into patches and predicting concentrations...")
            patches, positions = crop_to_patches(od_image, patch_size, patch_stride)
            concentration_patches = predict_patches(patches, model, device, scaler)
            
            concentration_map = stitch_patches(
                concentration_patches, positions, 
                (od_image.shape[0], od_image.shape[1]), 
                patch_size
            )
            
            print(f"  [5/5] Saving results...")
            save_results(
                concentration_map, od_background, output_dir, channel_names, image_basename,
                stain_matrix=stain_matrix, do_reconstruction=do_reconstruction
            )
            
            print(f"  Image processing complete: {image_basename}")
            
        except Exception as e:
            print(f"  Processing failed: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "=" * 60)
    print(f"Batch processing complete! Successfully processed {len(image_files)} images")
    print("=" * 60)
    print(f"All results saved to: {output_dir}")


if __name__ == "__main__":
    main()
