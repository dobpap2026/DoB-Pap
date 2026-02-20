"""
Synthetic OD Map Generation Script

This script generates synthetic OD (Optical Density) maps by multiplying
ground truth concentration patches with randomly selected stain matrices.

Usage:
    python Synthetic_data_generation.py [--config path/to/config.ini]
"""

import os
import sys
import configparser
import numpy as np
import glob
import csv
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import argparse
from tqdm import tqdm
from scipy.ndimage import gaussian_filter, map_coordinates


def load_config(config_path: str) -> configparser.ConfigParser:
    """
    Load configuration from INI file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        ConfigParser object with loaded configuration
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    config = configparser.ConfigParser()
    config.read(config_path, encoding='utf-8')
    return config


def load_gt_patches(gt_dir: str) -> List[str]:
    """
    Load list of ground truth concentration patch file paths.
    
    Args:
        gt_dir: Directory containing GT patches (256x256x4 .npy files)
        
    Returns:
        List of file paths to GT patches
    """
    if not os.path.exists(gt_dir):
        raise FileNotFoundError(f"GT directory not found: {gt_dir}")
    
    gt_files = glob.glob(os.path.join(gt_dir, "*.npy"))
    
    if len(gt_files) == 0:
        raise ValueError(f"No .npy files found in GT directory: {gt_dir}")
    
    print(f"Found {len(gt_files)} GT patches in {gt_dir}")
    return gt_files


def load_stain_vectors(sm_dir: str, stain_names: List[str]) -> Dict[str, np.ndarray]:
    """
    Load stain vectors from CSV files for each stain type.
    
    Args:
        sm_dir: Directory containing stain matrix CSV files
        stain_names: List of stain names (e.g., ['EY', 'H', 'LG', 'OG'])
        
    Returns:
        Dictionary mapping stain name to array of stain vectors (N x 3)
    """
    if not os.path.exists(sm_dir):
        raise FileNotFoundError(f"Stain Matrix directory not found: {sm_dir}")
    
    stain_vectors = {}
    
    for stain_name in stain_names:
        # Search for CSV files containing the stain name
        csv_files = glob.glob(os.path.join(sm_dir, f"*{stain_name}*.csv"))
        
        if len(csv_files) == 0:
            raise ValueError(f"No CSV file found for stain: {stain_name} in {sm_dir}")
        
        # Use the first matching file
        csv_file = csv_files[0]
        
        # Load CSV file
        try:
            vectors = np.loadtxt(csv_file, delimiter=',', dtype=np.float32)
            
            # Ensure it's 2D array
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            
            # Validate shape (should be N x 3)
            if vectors.shape[1] != 3:
                raise ValueError(f"Stain vectors should be 3D, got shape {vectors.shape} for {stain_name}")
            
            stain_vectors[stain_name] = vectors
            print(f"Loaded {len(vectors)} stain vectors for {stain_name} from {os.path.basename(csv_file)}")
            
        except Exception as e:
            raise RuntimeError(f"Error loading stain vectors for {stain_name}: {str(e)}")
    
    return stain_vectors


def apply_gaussian_perturbation(stain_vector: np.ndarray, 
                                noise_std: float, 
                                rng: np.random.Generator) -> np.ndarray:
    """
    Apply gaussian perturbation to stain vector and normalize.
    
    Args:
        stain_vector: Input stain vector (3D)
        noise_std: Standard deviation of gaussian noise
        rng: Random number generator
        
    Returns:
        Perturbed and normalized stain vector
    """
    # Add zero-mean gaussian noise
    noise = rng.normal(0, noise_std, size=stain_vector.shape)
    perturbed = stain_vector + noise
    
    # Clip negative values
    perturbed = np.clip(perturbed, 0, None)
    
    # Normalize to unit length (L2 norm)
    norm = np.linalg.norm(perturbed)
    if norm > 0:
        perturbed = perturbed / norm
    
    return perturbed.astype(np.float32)


def calculate_sad(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate Spectral Angle Distance (SAD) between two vectors.
    
    Args:
        v1: First vector (3D)
        v2: Second vector (3D)
        
    Returns:
        SAD in radians
    """
    # Normalize vectors
    v1_norm = v1 / (np.linalg.norm(v1) + 1e-10)
    v2_norm = v2 / (np.linalg.norm(v2) + 1e-10)
    
    # Calculate cosine similarity
    cos_angle = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
    
    # Return angle in radians
    return np.arccos(cos_angle)


def generate_random_stain_matrix(stain_vectors: Dict[str, np.ndarray], 
                                 stain_order: List[str],
                                 noise_std: float,
                                 min_sad: float,
                                 rng: np.random.Generator,
                                 max_attempts: int = 1000) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Generate a random stain matrix by selecting one vector for each stain.
    Apply gaussian perturbation and normalization.
    Repeat until all pairwise SADs meet the minimum threshold.
    
    Args:
        stain_vectors: Dictionary of stain vectors for each stain type
        stain_order: Order of stains in the matrix (e.g., ['EY', 'H', 'LG', 'OG'])
        noise_std: Standard deviation for gaussian perturbation
        min_sad: Minimum SAD threshold for any pair of stain vectors
        rng: Random number generator
        max_attempts: Maximum number of attempts to find valid stain matrix
        
    Returns:
        Tuple of:
        - Original stain matrix (4, 3) before perturbation
        - Perturbed stain matrix (4, 3) after perturbation and normalization
        - SAD values (7,) containing 6 pairwise SAD values and mean SAD
        - Number of attempts taken
    """
    n_stains = len(stain_order)
    
    for attempt in range(max_attempts):
        original_matrix = np.zeros((n_stains, 3), dtype=np.float32)
        perturbed_matrix = np.zeros((n_stains, 3), dtype=np.float32)
        
        # Select and perturb stain vectors
        for i, stain_name in enumerate(stain_order):
            vectors = stain_vectors[stain_name]
            # Randomly select one vector
            idx = rng.integers(0, len(vectors))
            original_vector = vectors[idx, :].copy()
            original_matrix[i, :] = original_vector
            
            # Apply gaussian perturbation and normalization
            perturbed_matrix[i, :] = apply_gaussian_perturbation(original_vector, noise_std, rng)
        
        # Calculate pairwise SAD values
        sad_values = []
        min_sad_found = float('inf')
        
        for i in range(n_stains):
            for j in range(i + 1, n_stains):
                sad = calculate_sad(perturbed_matrix[i, :], perturbed_matrix[j, :])
                sad_values.append(sad)
                min_sad_found = min(min_sad_found, sad)
        
        # Check if all pairwise SADs meet the threshold
        if min_sad_found >= min_sad:
            # Calculate mean SAD
            mean_sad = np.mean(sad_values)
            sad_values.append(mean_sad)
            
            return original_matrix, perturbed_matrix, np.array(sad_values, dtype=np.float32), attempt + 1
    
    # If max attempts reached, return the last generated matrix with a warning
    mean_sad = np.mean(sad_values)
    sad_values.append(mean_sad)
    print(f"\nWarning: Failed to find stain matrix meeting min_SAD={min_sad} after {max_attempts} attempts. "
          f"Using last attempt with min SAD={min_sad_found:.4f}")
    
    return original_matrix, perturbed_matrix, np.array(sad_values, dtype=np.float32), max_attempts


def apply_flip(patch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Randomly flip patch horizontally or vertically.
    
    Args:
        patch: Input patch (H x W x C)
        rng: Random number generator
        
    Returns:
        Flipped patch
    """
    # Randomly choose flip direction: 0 = horizontal, 1 = vertical
    flip_direction = rng.integers(0, 2)
    
    if flip_direction == 0:
        # Horizontal flip (left-right)
        return np.flip(patch, axis=1).copy()
    else:
        # Vertical flip (up-down)
        return np.flip(patch, axis=0).copy()


def apply_rotation(patch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Randomly rotate patch by 90, 180, or 270 degrees.
    
    Args:
        patch: Input patch (H x W x C)
        rng: Random number generator
        
    Returns:
        Rotated patch
    """
    # Randomly choose rotation: 1 = 90°, 2 = 180°, 3 = 270°
    k = rng.integers(1, 4)
    
    # Rotate in the plane of first two axes (H, W)
    return np.rot90(patch, k=k, axes=(0, 1)).copy()


def apply_elastic_deformation(patch: np.ndarray, 
                              alpha: float, 
                              sigma: float, 
                              rng: np.random.Generator) -> np.ndarray:
    """
    Apply elastic deformation to all channels of the patch.
    
    Args:
        patch: Input patch (H x W x C)
        alpha: Deformation strength
        sigma: Smoothness of deformation
        rng: Random number generator
        
    Returns:
        Deformed patch
    """
    h, w, c = patch.shape
    
    # Generate random displacement fields
    dx = gaussian_filter((rng.random((h, w)) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((rng.random((h, w)) * 2 - 1), sigma) * alpha
    
    # Create meshgrid for coordinates
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    
    # Apply displacement
    indices_x = np.clip(x + dx, 0, w - 1)
    indices_y = np.clip(y + dy, 0, h - 1)
    
    # Apply same deformation to all channels
    deformed_patch = np.zeros_like(patch)
    for i in range(c):
        deformed_patch[:, :, i] = map_coordinates(
            patch[:, :, i], 
            [indices_y, indices_x], 
            order=1, 
            mode='reflect'
        )
    
    return deformed_patch


def sample_scale_factor(scale_param: Tuple, rng: np.random.Generator) -> float:
    """
    Sample a scale factor based on the parameter format.
    
    Args:
        scale_param: Either (base,) for log-uniform or (min, max) for linear-uniform
        rng: Random number generator
        
    Returns:
        Sampled scale factor
    """
    if len(scale_param) == 1:
        # Log-uniform sampling: X = base^(2U - 1)
        base = scale_param[0]
        U = rng.uniform(0, 1)
        return np.power(base, 2 * U - 1)
    else:
        # Linear-uniform sampling: X ~ U(min, max)
        min_val, max_val = scale_param[0], scale_param[1]
        return rng.uniform(min_val, max_val)


def apply_scaling(patch: np.ndarray, 
                 scale_patch_param: Tuple,
                 scale_channel_params: List[Tuple],
                 rng: np.random.Generator) -> Tuple[np.ndarray, float, List[float]]:
    """
    Apply global and per-channel scaling to patch.
    
    Supports two sampling methods:
    1. Log-uniform: scale_param = (base,)
       Formula: X = base^(2U - 1), where U ~ (0, 1)
    2. Linear-uniform: scale_param = (min, max)
       Formula: X ~ U(min, max)
    
    Args:
        patch: Input patch (H x W x C)
        scale_patch_param: Parameter for global scaling
        scale_channel_params: List of parameters for each channel scaling
        rng: Random number generator
        
    Returns:
        Tuple of:
        - Scaled patch
        - Global scale factor applied
        - List of per-channel scale factors applied
    """
    # Global scaling
    global_scale = sample_scale_factor(scale_patch_param, rng)
    scaled_patch = patch * global_scale
    
    # Per-channel scaling (each channel with its own parameter)
    c = patch.shape[2]
    channel_scales = []
    for i in range(c):
        channel_scale = sample_scale_factor(scale_channel_params[i], rng)
        scaled_patch[:, :, i] *= channel_scale
        channel_scales.append(float(channel_scale))
    
    return scaled_patch, float(global_scale), channel_scales


def augment_gt_patch(patch: np.ndarray,
                    flip_prob: float,
                    rotate_prob: float,
                    elastic_prob: float,
                    elastic_alpha_range: Tuple[float, float],
                    elastic_sigma_range: Tuple[float, float],
                    scale_patch_param: Tuple,
                    scale_channel_params: List[Tuple],
                    rng: np.random.Generator) -> Tuple[np.ndarray, Dict]:
    """
    Apply data augmentation pipeline to GT patch and record parameters.
    
    Order: flip → rotate → elastic deformation → scale
    
    Args:
        patch: Input GT patch (256 x 256 x 4)
        flip_prob: Probability to apply flip
        rotate_prob: Probability to apply rotation
        elastic_prob: Probability to apply elastic deformation
        elastic_alpha_range: Range for elastic deformation alpha
        elastic_sigma_range: Range for elastic deformation sigma
        scale_patch_param: Parameter for global scaling (single value or range)
        scale_channel_params: List of parameters for each channel scaling
        rng: Random number generator
        
    Returns:
        Tuple of (augmented patch, augmentation parameters dict)
    """
    augmented_patch = patch.copy()
    aug_params = {
        'flip_applied': False,
        'rotate_applied': False,
        'rotation_angle': 0,
        'elastic_applied': False,
        'elastic_alpha': 0.0,
        'elastic_sigma': 0.0,
        'scale_patch': 1.0,
        'scale_channels': [1.0, 1.0, 1.0, 1.0]
    }
    
    # 1. Flip
    if rng.random() < flip_prob:
        augmented_patch = apply_flip(augmented_patch, rng)
        aug_params['flip_applied'] = True
    
    # 2. Rotate
    if rng.random() < rotate_prob:
        # Randomly choose rotation: 1 = 90°, 2 = 180°, 3 = 270°
        k = rng.integers(1, 4)
        augmented_patch = np.rot90(augmented_patch, k=k, axes=(0, 1)).copy()
        aug_params['rotate_applied'] = True
        aug_params['rotation_angle'] = k * 90
    
    # 3. Elastic deformation
    if rng.random() < elastic_prob:
        alpha = rng.uniform(elastic_alpha_range[0], elastic_alpha_range[1])
        sigma = rng.uniform(elastic_sigma_range[0], elastic_sigma_range[1])
        augmented_patch = apply_elastic_deformation(augmented_patch, alpha, sigma, rng)
        aug_params['elastic_applied'] = True
        aug_params['elastic_alpha'] = float(alpha)
        aug_params['elastic_sigma'] = float(sigma)
    
    # 4. Scaling (auto-detect log-uniform or linear-uniform)
    augmented_patch, global_scale, channel_scales = apply_scaling(
        augmented_patch,
        scale_patch_param,
        scale_channel_params,
        rng
    )
    aug_params['scale_patch'] = global_scale
    aug_params['scale_channels'] = channel_scales
    
    return augmented_patch, aug_params


def generate_synthetic_od(gt_patch: np.ndarray, stain_matrix: np.ndarray) -> np.ndarray:
    """
    Generate synthetic OD map by multiplying GT concentration with stain matrix.
    
    Args:
        gt_patch: Ground truth concentration patch (256 x 256 x 4)
        stain_matrix: Stain matrix (4 x 3)
        
    Returns:
        Synthetic OD map (256 x 256 x 3)
    """
    h, w, c = gt_patch.shape
    
    # Reshape GT patch to (H*W, 4)
    gt_reshaped = gt_patch.reshape(-1, c)
    
    # Matrix multiplication: (H*W, 4) @ (4, 3) = (H*W, 3)
    od_reshaped = gt_reshaped @ stain_matrix
    
    # Reshape back to (H, W, 3)
    od_map = od_reshaped.reshape(h, w, 3).astype(np.float32)
    
    return od_map


def od_to_rgb(od_map: np.ndarray, 
              back_gaussian_std: float,
              rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert OD map to RGB image with background gaussian noise.
    
    Formula: 
    1. Generate 3D gaussian noise vector with zero mean and back_gaussian_std
    2. Take absolute value of each element
    3. Add to clipped OD map: od_map_back = od_map_clipped + |noise|
    4. Convert: RGB = uint8(255 * 10^(-od_map_back))
    
    Args:
        od_map: OD map (H x W x 3)
        back_gaussian_std: Standard deviation for background gaussian noise
        rng: Random number generator
        
    Returns:
        Tuple of:
        - RGB image (H x W x 3) as uint8
        - Background noise vector (3,) - absolute value of gaussian noise
    """
    # Clip OD values to reasonable range to avoid overflow
    od_map_clipped = np.clip(od_map, 0, 10)
    
    # Generate background noise: absolute value of gaussian noise
    background_noise = rng.normal(0, back_gaussian_std, size=3)
    background_noise_abs = np.abs(background_noise)
    
    # Add background noise to OD map (broadcast to all pixels)
    od_map_back = od_map_clipped + background_noise_abs
    
    # Convert to RGB
    rgb = 255 * np.power(10, -od_map_back)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    
    return rgb, background_noise_abs.astype(np.float32)


def save_od_map(od_map: np.ndarray, output_path: str):
    """
    Save OD map as .npy file in float32 format to save space.
    
    Args:
        od_map: OD map to save
        output_path: Output file path
    """
    # Ensure float32 format to save space
    od_map_float32 = od_map.astype(np.float32)
    np.save(output_path, od_map_float32)


def save_concentration(concentration: np.ndarray, output_path: str):
    """
    Save concentration map as .npy file in float32 format to save space.
    
    Args:
        concentration: Concentration map to save
        output_path: Output file path
    """
    # Ensure float32 format to save space
    concentration_float32 = concentration.astype(np.float32)
    np.save(output_path, concentration_float32)


def save_rgb_image(rgb_image: np.ndarray, output_path: str):
    """
    Save RGB image as PNG file.
    
    Args:
        rgb_image: RGB image (H x W x 3) as uint8
        output_path: Output file path
    """
    try:
        from PIL import Image
        img = Image.fromarray(rgb_image)
        img.save(output_path)
    except ImportError:
        # Fallback to matplotlib if PIL not available
        import matplotlib.pyplot as plt
        plt.imsave(output_path, rgb_image)


def create_log_file(log_path: str, stain_order: List[str]):
    """
    Create CSV log file with header.
    
    Args:
        log_path: Path to log file
        stain_order: Order of stains (e.g., ['EY', 'H', 'LG', 'OG'])
    """
    with open(log_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Build header
        header = ['Index', 'GT_filename']
        
        # Augmentation parameters
        header.extend(['Flip_applied', 'Rotate_applied', 'Rotation_angle'])
        header.extend(['Elastic_applied', 'Elastic_alpha', 'Elastic_sigma'])
        header.append('Scale_patch')
        header.extend([f'Scale_channel_{stain}' for stain in stain_order])
        
        # Stain matrix selection attempts
        header.append('Stain_matrix_attempts')
        
        # Gaussian noise and SAD parameters
        header.extend(['Gaussian_noise_std', 'Min_SAD'])
        
        # Original stain vectors (12 values for 4 stains x 3 dimensions)
        for stain in stain_order:
            header.extend([f'{stain}_original_R', f'{stain}_original_G', f'{stain}_original_B'])
        
        # Perturbed stain vectors (12 values for 4 stains x 3 dimensions)
        for stain in stain_order:
            header.extend([f'{stain}_perturbed_R', f'{stain}_perturbed_G', f'{stain}_perturbed_B'])
        
        # SAD values (6 pairwise + 1 mean)
        n_stains = len(stain_order)
        for i in range(n_stains):
            for j in range(i + 1, n_stains):
                header.append(f'SAD_{stain_order[i]}_{stain_order[j]}')
        header.append('Mean_SAD')
        
        # Background noise vector for RGB generation
        header.extend(['Background_noise_R', 'Background_noise_G', 'Background_noise_B'])
        
        writer.writerow(header)


def log_generation_parameters(log_path: str,
                              index: int,
                              gt_filename: str,
                              aug_params: Dict,
                              original_stain_matrix: np.ndarray,
                              perturbed_stain_matrix: np.ndarray,
                              sad_values: np.ndarray,
                              stain_matrix_attempts: int,
                              gaussian_noise_std: float,
                              min_sad: float,
                              background_noise: Optional[np.ndarray] = None):
    """
    Log generation parameters to CSV file.
    
    Args:
        log_path: Path to log file
        index: Generation index
        gt_filename: GT patch filename
        aug_params: Dictionary of augmentation parameters
        original_stain_matrix: Original stain matrix (4, 3)
        perturbed_stain_matrix: Perturbed stain matrix (4, 3)
        sad_values: Array of SAD values (6 pairwise + 1 mean)
        stain_matrix_attempts: Number of attempts to generate valid stain matrix
        gaussian_noise_std: Standard deviation of gaussian noise
        min_sad: Minimum SAD threshold
        background_noise: Background noise vector (3,) for RGB generation (optional)
    """
    with open(log_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        row = [index, gt_filename]
        
        # Augmentation parameters
        row.extend([
            aug_params['flip_applied'],
            aug_params['rotate_applied'],
            aug_params['rotation_angle']
        ])
        row.extend([
            aug_params['elastic_applied'],
            aug_params['elastic_alpha'],
            aug_params['elastic_sigma']
        ])
        row.append(aug_params['scale_patch'])
        row.extend(aug_params['scale_channels'])
        
        # Stain matrix attempts
        row.append(stain_matrix_attempts)
        
        # Gaussian noise and SAD parameters
        row.extend([gaussian_noise_std, min_sad])
        
        # Original stain vectors (flatten 4x3 matrix)
        row.extend(original_stain_matrix.flatten())
        
        # Perturbed stain vectors (flatten 4x3 matrix)
        row.extend(perturbed_stain_matrix.flatten())
        
        # SAD values
        row.extend(sad_values)
        
        # Background noise vector
        if background_noise is not None:
            row.extend(background_noise)
        else:
            row.extend([0.0, 0.0, 0.0])
        
        writer.writerow(row)


def main():
    """
    Main function to generate synthetic OD maps.
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Generate synthetic OD maps from GT patches and stain matrices')
    parser.add_argument('--config', type=str, default='config/synthetic_data_generation_config.ini',
                       help='Path to configuration file')
    args = parser.parse_args()
    
    print("=" * 80)
    print("Synthetic OD Map Generation")
    print("=" * 80)
    
    # Load configuration
    print(f"\nLoading configuration from: {args.config}")
    config = load_config(args.config)
    
    # Parse configuration
    gt_dir = config.get('PATHS', 'GT_dir')
    sm_dir = config.get('PATHS', 'SM_dir')
    od_output_dir = config.get('PATHS', 'OD_output_dir')
    rgb_output_dir = config.get('PATHS', 'RGB_output_dir', fallback='./data/synthetic_RGB')
    
    generation_number = config.getint('GENERATION', 'Generation_number')
    random_seed = config.getint('GENERATION', 'random_seed', fallback=42)
    
    save_rgb = config.getboolean('OUTPUT', 'Save_RGB', fallback=False)
    log_filename = config.get('OUTPUT', 'log_filename', fallback='generation_log.csv')
    
    stain_order = [s.strip() for s in config.get('STAIN_MATRIX', 'stain_order').split(',')]
    
    # Parse augmentation parameters
    flip_prob = config.getfloat('AUGMENTATION', 'flip_probability', fallback=0.0)
    rotate_prob = config.getfloat('AUGMENTATION', 'rotate_probability', fallback=0.0)
    elastic_prob = config.getfloat('AUGMENTATION', 'elastic_probability', fallback=0.0)
    gaussian_noise_std = config.getfloat('AUGMENTATION', 'gaussian_noise_std', fallback=0.05)
    min_sad = config.getfloat('AUGMENTATION', 'min_SAD', fallback=0.25)
    back_gaussian_std = config.getfloat('AUGMENTATION', 'back_gaussian_std', fallback=0.1)
    
    # Parse scale parameters (auto-detect log-uniform or linear-uniform)
    scale_patch_str = config.get('AUGMENTATION', 'Scale_patch', fallback='2.0')
    if ',' in scale_patch_str:
        # Linear-uniform: range format
        scale_patch_param = tuple(map(float, scale_patch_str.split(',')))
    else:
        # Log-uniform: single value format
        scale_patch_param = (float(scale_patch_str),)
    
    # Parse per-channel scale parameters for each stain
    scale_channel_params = []
    for stain_name in stain_order:
        scale_key = f'Scale_{stain_name}'
        scale_str = config.get('AUGMENTATION', scale_key, fallback='2.0')
        if ',' in scale_str:
            # Linear-uniform: range format
            scale_param = tuple(map(float, scale_str.split(',')))
        else:
            # Log-uniform: single value format
            scale_param = (float(scale_str),)
        scale_channel_params.append(scale_param)
    
    elastic_alpha_str = config.get('AUGMENTATION', 'elastic_alpha', fallback='20,40')
    elastic_alpha_range = tuple(map(float, elastic_alpha_str.split(',')))
    
    elastic_sigma_str = config.get('AUGMENTATION', 'elastic_sigma', fallback='4,6')
    elastic_sigma_range = tuple(map(float, elastic_sigma_str.split(',')))
    
    # Create output directories
    os.makedirs(od_output_dir, exist_ok=True)
    if save_rgb:
        os.makedirs(rgb_output_dir, exist_ok=True)
    
    print(f"\nConfiguration:")
    print(f"  GT Directory: {gt_dir}")
    print(f"  Stain Matrix Directory: {sm_dir}")
    print(f"  OD Output Directory: {od_output_dir}")
    print(f"  Generation Number: {generation_number}")
    print(f"  Random Seed: {random_seed}")
    print(f"  Save RGB: {save_rgb}")
    print(f"  Stain Order: {stain_order}")
    
    # Determine scale method descriptions
    if len(scale_patch_param) == 1:
        scale_patch_desc = f"Log-uniform (base={scale_patch_param[0]}, range={1/scale_patch_param[0]:.3f} to {scale_patch_param[0]:.3f})"
    else:
        scale_patch_desc = f"Linear-uniform (range={scale_patch_param[0]:.3f} to {scale_patch_param[1]:.3f})"
    
    print(f"\nAugmentation Settings:")
    print(f"  Flip Probability: {flip_prob}")
    print(f"  Rotate Probability: {rotate_prob}")
    print(f"  Elastic Probability: {elastic_prob}")
    print(f"  Elastic Alpha Range: {elastic_alpha_range}")
    print(f"  Elastic Sigma Range: {elastic_sigma_range}")
    print(f"  Scale Patch: {scale_patch_desc}")
    
    # Print per-channel scale settings
    for i, stain_name in enumerate(stain_order):
        if len(scale_channel_params[i]) == 1:
            scale_desc = f"Log-uniform (base={scale_channel_params[i][0]}, range={1/scale_channel_params[i][0]:.3f} to {scale_channel_params[i][0]:.3f})"
        else:
            scale_desc = f"Linear-uniform (range={scale_channel_params[i][0]:.3f} to {scale_channel_params[i][1]:.3f})"
        print(f"  Scale {stain_name}: {scale_desc}")
    
    print(f"  Gaussian Noise Std: {gaussian_noise_std}")
    print(f"  Minimum SAD Threshold: {min_sad}")
    print(f"  Background Gaussian Std: {back_gaussian_std}")
    
    print(f"\nOutput Settings:")
    print(f"  Log Filename: {log_filename}")
    
    # Initialize random number generator
    rng = np.random.default_rng(random_seed)
    
    # Load GT patches
    print("\n" + "-" * 80)
    print("Loading Ground Truth Patches...")
    gt_files = load_gt_patches(gt_dir)
    
    # Load stain vectors
    print("\n" + "-" * 80)
    print("Loading Stain Vectors...")
    stain_vectors = load_stain_vectors(sm_dir, stain_order)
    
    # Create log file
    log_path = os.path.join(od_output_dir, log_filename)
    create_log_file(log_path, stain_order)
    print(f"\nLog file created: {log_path}")
    
    # Generate synthetic OD maps
    print("\n" + "-" * 80)
    print(f"Generating {generation_number} Synthetic OD Maps...")
    print("-" * 80)
    
    for i in tqdm(range(generation_number), desc="Generating OD maps"):
        # Randomly select a GT patch
        gt_file = gt_files[rng.integers(0, len(gt_files))]
        gt_patch = np.load(gt_file).astype(np.float32)
        
        # Validate GT patch shape
        if gt_patch.shape != (256, 256, 4):
            print(f"\nWarning: GT patch {gt_file} has unexpected shape {gt_patch.shape}, skipping...")
            continue
        
        # Apply data augmentation to GT patch
        gt_patch_augmented, aug_params = augment_gt_patch(
            gt_patch,
            flip_prob,
            rotate_prob,
            elastic_prob,
            elastic_alpha_range,
            elastic_sigma_range,
            scale_patch_param,
            scale_channel_params,
            rng
        )
        
        # Generate random stain matrix with gaussian perturbation
        # Repeat until all pairwise SADs meet the minimum threshold
        original_stain_matrix, perturbed_stain_matrix, sad_values, attempts = generate_random_stain_matrix(
            stain_vectors, 
            stain_order, 
            gaussian_noise_std,
            min_sad,
            rng
        )
        
        # Generate synthetic OD map using augmented GT patch and perturbed stain matrix
        od_map = generate_synthetic_od(gt_patch_augmented, perturbed_stain_matrix)
        
        # Extract GT filename without extension and drop 'GT_con_' prefix
        gt_basename = os.path.splitext(os.path.basename(gt_file))[0]
        gt_basename = gt_basename.replace("GT_con_", "", 1)
        
        # Generate output filenames with GT filename included
        od_filename = f"Synthetic_{generation_number}_{gt_basename}_OD_{i+1:06d}.npy"
        con_filename = f"Synthetic_{generation_number}_{gt_basename}_con_{i+1:06d}.npy"
        
        od_output_path = os.path.join(od_output_dir, od_filename)
        con_output_path = os.path.join(od_output_dir, con_filename)
        
        # Save OD map
        save_od_map(od_map, od_output_path)
        
        # Save augmented GT concentration
        save_concentration(gt_patch_augmented, con_output_path)
        
        # Generate RGB image with background noise
        background_noise = None
        if save_rgb:
            rgb_image, background_noise = od_to_rgb(od_map, back_gaussian_std, rng)
            rgb_filename = f"Synthetic_{generation_number}_{gt_basename}_RGB_{i+1:06d}.png"
            rgb_output_path = os.path.join(rgb_output_dir, rgb_filename)
            save_rgb_image(rgb_image, rgb_output_path)
        
        # Log generation parameters
        log_generation_parameters(
            log_path,
            i + 1,
            gt_basename,
            aug_params,
            original_stain_matrix,
            perturbed_stain_matrix,
            sad_values,
            attempts,
            gaussian_noise_std,
            min_sad,
            background_noise
        )
    
    print("\n" + "=" * 80)
    print("Generation Complete!")
    print("=" * 80)
    print(f"\nGenerated {generation_number} synthetic OD maps and concentration maps")
    print(f"OD maps and concentration maps saved to: {od_output_dir}")
    if save_rgb:
        print(f"RGB images saved to: {rgb_output_dir}")
    print(f"Generation log saved to: {log_path}")
    print("\nDone!")


if __name__ == "__main__":
    main()

