"""
Data loader implementation
Supports loading optical density and concentration data from .npy files
Supports loading per-patch ground-truth stain matrix from generation_log.csv
Supports deterministic data augmentation (expanding dataset based on probability)
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import glob
from typing import List, Tuple, Optional

from .augmentation import get_train_transforms, get_val_transforms


def extract_file_prefix(file_index: str) -> str:
    """
    Extract prefix from file index (removing _con_XXXXXX or _OD_XXXXXX suffix)
    Used for grouping by file prefix to avoid data leakage
    
    Args:
        file_index (str): File index, e.g. "Synthetic_100000_019-6467_[9081,37363]_con_01_con_000103"
    
    Returns:
        str: File prefix, e.g. "Synthetic_100000_019-6467_[9081,37363]_con_01"
    """
    import re
    # Match _con_XXXXXX or _OD_XXXXXX pattern (XXXXXX is a 6-digit number)
    pattern = r'_(con|OD)_\d{6}$'
    prefix = re.sub(pattern, '', file_index)
    return prefix


class StainDataset(Dataset):
    """Stain dataset class"""
    
    def __init__(self, 
                 data_dir: str,
                 file_indices: Optional[List[str]] = None,
                 transform=None,
                 od_suffix='_OD_',
                 conc_suffix='_con_',
                 use_gt_stain_matrix=True,
                 use_concentration=True):
        """
        Initialize dataset
        
        Args:
            data_dir (str): Data directory path
            file_indices (List[str], optional): List of file indices; auto-searches if None
            transform: Data transforms
            od_suffix (str): Optical density file suffix
            conc_suffix (str): Concentration file suffix
            use_gt_stain_matrix (bool): Whether to use ground-truth stain matrix
            use_concentration (bool): Whether to load concentration files; if False, only loads OD files
        """
        self.data_dir = data_dir
        self.transform = transform
        self.od_suffix = od_suffix
        self.conc_suffix = conc_suffix
        self.use_gt_stain_matrix = use_gt_stain_matrix
        self.use_concentration = use_concentration
        
        self.stain_matrix_dict = {}
        if use_gt_stain_matrix:
            self._load_stain_matrices()
        
        if file_indices is None:
            self.file_indices = self._find_file_indices()
        else:
            self.file_indices = file_indices
        
        print(f"Dataset initialization complete, found {len(self.file_indices)} samples")
        if len(self.file_indices) > 0:
            print(f"Sample example: {self.file_indices[0]}")
        if use_gt_stain_matrix:
            print(f"Loaded GT stain matrix for {len(self.stain_matrix_dict)} samples")
    
    def _load_stain_matrices(self):
        """Load GT stain matrices for all samples from generation_log.csv"""
        csv_path = os.path.join(self.data_dir, 'generation_log.csv')
        if not os.path.exists(csv_path):
            print(f"Warning: Cannot find generation_log.csv file: {csv_path}")
            print("Will not use GT stain matrix")
            self.use_gt_stain_matrix = False
            return
        
        try:
            df = pd.read_csv(csv_path)
            
            # CSV column names: columns 29-40 are EY_perturbed_R to OG_perturbed_B
            # Column indices: 28-39 (0-based)
            stain_columns = [
                'EY_perturbed_R', 'EY_perturbed_G', 'EY_perturbed_B',
                'H_perturbed_R', 'H_perturbed_G', 'H_perturbed_B',
                'LG_perturbed_R', 'LG_perturbed_G', 'LG_perturbed_B',
                'OG_perturbed_R', 'OG_perturbed_G', 'OG_perturbed_B'
            ]
            
            # Check whether all required columns exist
            missing_cols = [col for col in stain_columns if col not in df.columns]
            if missing_cols:
                print(f"Warning: CSV file missing columns: {missing_cols}")
                self.use_gt_stain_matrix = False
                return
            
            for _, row in df.iterrows():
                index = int(row['Index'])
                
                # Extract 12 values and reshape into (3, 4) matrix
                # Order: EY_R, EY_G, EY_B, H_R, H_G, H_B, LG_R, LG_G, LG_B, OG_R, OG_G, OG_B
                stain_values = [row[col] for col in stain_columns]
                
                # Reshape into (3, 4) matrix: [[EY_R, H_R, LG_R, OG_R],
                #                             [EY_G, H_G, LG_G, OG_G],
                #                             [EY_B, H_B, LG_B, OG_B]]
                stain_matrix = np.array([
                    [stain_values[0], stain_values[3], stain_values[6], stain_values[9]],   # R channel
                    [stain_values[1], stain_values[4], stain_values[7], stain_values[10]],  # G channel
                    [stain_values[2], stain_values[5], stain_values[8], stain_values[11]]   # B channel
                ], dtype=np.float32)
                
                self.stain_matrix_dict[index] = stain_matrix
            
            print(f"Successfully loaded {len(self.stain_matrix_dict)} stain matrices from generation_log.csv")
            
        except Exception as e:
            print(f"Warning: Error loading generation_log.csv: {e}")
            print("Will not use GT stain matrix")
            self.use_gt_stain_matrix = False
    
    def _find_file_indices(self) -> List[str]:
        """Automatically find data file indices"""
        od_pattern = os.path.join(self.data_dir, f"*{self.od_suffix}*.npy")
        od_files = glob.glob(od_pattern)
        
        indices = []
        for od_file in od_files:
            # Extract file index (remove path and suffix)
            basename = os.path.basename(od_file)
            # Generate corresponding con filename from OD filename
            if self.od_suffix in basename:
                if self.use_concentration:
                    # If concentration file is needed, check whether it exists
                    conc_basename = basename.replace(self.od_suffix, self.conc_suffix)
                    conc_file = os.path.join(self.data_dir, conc_basename)
                    
                    if os.path.exists(conc_file):
                        # Use the full filename (without extension) as the index
                        index = basename.replace('.npy', '')
                        indices.append(index)
                    else:
                        print(f"Warning: Cannot find corresponding concentration file {conc_file}")
                else:
                    # If concentration file is not needed, only use OD file
                    index = basename.replace('.npy', '')
                    indices.append(index)
        
        return sorted(indices)
    
    def __len__(self):
        return len(self.file_indices)
    
    def __getitem__(self, idx):
        """Get a single sample"""
        file_index = self.file_indices[idx]
        
        # Build file path
        od_path = os.path.join(self.data_dir, f"{file_index}.npy")
        
        try:
            optical_density = np.load(od_path).astype(np.float32)
        except Exception as e:
            raise RuntimeError(f"Failed to load file {od_path}: {e}")
        
        # Auto-detect and unify data format to (H, W, C)
        if optical_density.ndim == 3:
            original_shape = optical_density.shape
            if optical_density.shape[0] <= 4 and optical_density.shape[0] < min(optical_density.shape[1], optical_density.shape[2]):
                optical_density = np.transpose(optical_density, (1, 2, 0))
                if idx == 0:
                    print(f"Detected OD data format as (C, H, W): {original_shape}, auto-converted to (H, W, C): {optical_density.shape}")
        
        concentration = None
        if self.use_concentration:
            conc_path = os.path.join(self.data_dir, f"{file_index.replace(self.od_suffix, self.conc_suffix)}.npy")
            try:
                concentration = np.load(conc_path).astype(np.float32)
            except Exception as e:
                raise RuntimeError(f"Failed to load file {conc_path}: {e}")
            
            # Auto-detect and unify concentration format to (H, W, C)
            if concentration.ndim == 3:
                conc_original_shape = concentration.shape
                if concentration.shape[0] <= 4 and concentration.shape[0] < min(concentration.shape[1], concentration.shape[2]):
                    concentration = np.transpose(concentration, (1, 2, 0))
                    if idx == 0:
                        print(f"Detected concentration data format as (C, H, W): {conc_original_shape}, auto-converted to (H, W, C): {concentration.shape}")
            
            # Validate data shapes
            if optical_density.shape[:2] != concentration.shape[:2]:
                raise ValueError(f"Spatial dimensions of optical density and concentration do not match: "
                               f"{optical_density.shape} vs {concentration.shape}")
        else:
            n_classes = 4
            concentration = np.zeros((optical_density.shape[0], optical_density.shape[1], n_classes), dtype=np.float32)
        
        if self.transform:
            optical_density, concentration = self.transform(optical_density, concentration)
        
        stain_matrix = None
        if self.use_gt_stain_matrix:
            # Extract numeric index from filename
            # e.g.: "C13-0398_5_con_14_OD_1" -> 1
            try:
                # Filename format is typically ..._{number}
                parts = file_index.split('_')
                sample_index = int(parts[-1])  # The last part should be a number
                
                if sample_index in self.stain_matrix_dict:
                    stain_matrix = self.stain_matrix_dict[sample_index]
                else:
                    print(f"Warning: Sample index {sample_index} not found in stain_matrix_dict")
            except (ValueError, IndexError) as e:
                print(f"Warning: Cannot extract sample index from filename {file_index}: {e}")
        
        result = {
            'optical_density': optical_density,
            'file_index': file_index
        }
        
        # Only include concentration in batch when real GT data was loaded.
        # Dummy zeros (use_concentration=False) are intentionally excluded so that
        # downstream code can reliably detect the absence of concentration supervision.
        if self.use_concentration:
            result['concentration'] = concentration
        
        if stain_matrix is not None:
            result['stain_matrix'] = torch.from_numpy(stain_matrix).float()
        
        return result
    
    def get_sample_info(self, idx):
        """Get sample information"""
        if idx >= len(self.file_indices):
            return None
        
        file_index = self.file_indices[idx]
        od_path = os.path.join(self.data_dir, f"{file_index}.npy")
        conc_path = os.path.join(self.data_dir, f"{file_index.replace(self.od_suffix, self.conc_suffix)}.npy")
        
        try:
            od_data = np.load(od_path)
            conc_data = np.load(conc_path)
            
            return {
                'file_index': file_index,
                'od_path': od_path,
                'conc_path': conc_path,
                'od_shape': od_data.shape,
                'conc_shape': conc_data.shape,
                'od_range': (od_data.min(), od_data.max()),
                'conc_range': (conc_data.min(), conc_data.max())
            }
        except Exception as e:
            return {'error': str(e)}


class AugmentedStainDataset(Dataset):
    """
    Augmented stain dataset class
    Deterministically expands the dataset based on configured probabilities (rather than random augmentation)
    
    For example: horizontal_flip_prob=0.5 means 50% of the data will be horizontally flipped and added to the dataset
    """
    
    def __init__(self,
                 base_dataset: StainDataset,
                 horizontal_flip_prob: float = 0.0,
                 vertical_flip_prob: float = 0.0,
                 rotation_prob: float = 0.0):
        """
        Initialize augmented dataset
        
        Args:
            base_dataset: Base dataset
            horizontal_flip_prob: Horizontal flip probability (0-1), fraction of data to horizontally flip
            vertical_flip_prob: Vertical flip probability (0-1), fraction of data to vertically flip
            rotation_prob: Rotation probability (0-1), fraction of data to rotate
        """
        self.base_dataset = base_dataset
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.rotation_prob = rotation_prob
        
        # Build augmented sample index list
        # Each element is (base_idx, aug_type)
        # aug_type: 'original', 'h_flip', 'v_flip', 'rot90', 'rot180', 'rot270'
        self.augmented_indices = []
        
        base_size = len(base_dataset)
        
        # 1. Add all original samples
        for i in range(base_size):
            self.augmented_indices.append((i, 'original'))
        
        # 2. Add horizontally flipped samples based on probability
        if horizontal_flip_prob > 0:
            num_h_flip = int(base_size * horizontal_flip_prob)
            # Randomly select sample indices to flip
            np.random.seed(42)  # Use fixed seed for reproducibility
            h_flip_indices = np.random.choice(base_size, size=num_h_flip, replace=False)
            for i in h_flip_indices:
                self.augmented_indices.append((i, 'h_flip'))
        
        # 3. Add vertically flipped samples based on probability
        if vertical_flip_prob > 0:
            num_v_flip = int(base_size * vertical_flip_prob)
            np.random.seed(43)  # Use different seed
            v_flip_indices = np.random.choice(base_size, size=num_v_flip, replace=False)
            for i in v_flip_indices:
                self.augmented_indices.append((i, 'v_flip'))
        
        # 4. Add rotated samples based on probability
        if rotation_prob > 0:
            num_rotation = int(base_size * rotation_prob)
            np.random.seed(44)  # Use different seed
            rotation_indices = np.random.choice(base_size, size=num_rotation, replace=False)
            
            # Randomly assign a rotation angle (90, 180, 270) to each selected sample
            np.random.seed(45)
            rotation_types = np.random.choice(['rot90', 'rot180', 'rot270'], size=num_rotation)
            
            for i, rot_type in zip(rotation_indices, rotation_types):
                self.augmented_indices.append((i, rot_type))
        
        print(f"Data augmentation statistics:")
        print(f"  Original samples: {base_size}")
        print(f"  Horizontal flip samples: {int(base_size * horizontal_flip_prob)} ({horizontal_flip_prob*100:.1f}%)")
        print(f"  Vertical flip samples: {int(base_size * vertical_flip_prob)} ({vertical_flip_prob*100:.1f}%)")
        print(f"  Rotation samples: {int(base_size * rotation_prob)} ({rotation_prob*100:.1f}%)")
        print(f"  Total samples after augmentation: {len(self.augmented_indices)}")
    
    def __len__(self):
        return len(self.augmented_indices)
    
    def __getitem__(self, idx):
        base_idx, aug_type = self.augmented_indices[idx]
        
        sample = self.base_dataset[base_idx]
        
        optical_density = sample['optical_density']
        concentration = sample.get('concentration', None)
        stain_matrix = sample.get('stain_matrix', None)
        file_index = sample.get('file_index', None)
        
        # concentration may be None when use_concentration=False, in which case augmentation only touches OD
        if concentration is not None:
            if aug_type == 'h_flip':
                optical_density, concentration = self._horizontal_flip(optical_density, concentration)
            elif aug_type == 'v_flip':
                optical_density, concentration = self._vertical_flip(optical_density, concentration)
            elif aug_type == 'rot90':
                optical_density, concentration = self._rotate(optical_density, concentration, k=1)
            elif aug_type == 'rot180':
                optical_density, concentration = self._rotate(optical_density, concentration, k=2)
            elif aug_type == 'rot270':
                optical_density, concentration = self._rotate(optical_density, concentration, k=3)
        else:
            # No concentration – augment OD only using a dummy placeholder
            dummy = torch.zeros_like(optical_density) if isinstance(optical_density, torch.Tensor) else \
                    np.zeros_like(optical_density)
            if aug_type == 'h_flip':
                optical_density, _ = self._horizontal_flip(optical_density, dummy)
            elif aug_type == 'v_flip':
                optical_density, _ = self._vertical_flip(optical_density, dummy)
            elif aug_type == 'rot90':
                optical_density, _ = self._rotate(optical_density, dummy, k=1)
            elif aug_type == 'rot180':
                optical_density, _ = self._rotate(optical_density, dummy, k=2)
            elif aug_type == 'rot270':
                optical_density, _ = self._rotate(optical_density, dummy, k=3)
        
        result = {'optical_density': optical_density}
        
        if concentration is not None:
            result['concentration'] = concentration
        
        if stain_matrix is not None:
            result['stain_matrix'] = stain_matrix
        
        if file_index is not None:
            result['file_index'] = file_index
        
        return result
    
    def _horizontal_flip(self, od, conc):
        """Horizontal flip (along width dimension)"""
        # Assumes data is in (C, H, W) format
        if isinstance(od, torch.Tensor):
            od_flipped = torch.flip(od, dims=[2])  # Flip width dimension
            conc_flipped = torch.flip(conc, dims=[2])
        else:
            # numpy format (H, W, C)
            od_flipped = np.flip(od, axis=1).copy()
            conc_flipped = np.flip(conc, axis=1).copy()
        return od_flipped, conc_flipped
    
    def _vertical_flip(self, od, conc):
        """Vertical flip (along height dimension)"""
        if isinstance(od, torch.Tensor):
            od_flipped = torch.flip(od, dims=[1])  # Flip height dimension
            conc_flipped = torch.flip(conc, dims=[1])
        else:
            # numpy format (H, W, C)
            od_flipped = np.flip(od, axis=0).copy()
            conc_flipped = np.flip(conc, axis=0).copy()
        return od_flipped, conc_flipped
    
    def _rotate(self, od, conc, k):
        """Rotate by k*90 degrees"""
        if isinstance(od, torch.Tensor):
            # torch.rot90 requires specifying dimensions
            od_rotated = torch.rot90(od, k=k, dims=[1, 2])  # Rotate H and W dimensions
            conc_rotated = torch.rot90(conc, k=k, dims=[1, 2])
        else:
            # numpy format (H, W, C)
            od_rotated = np.rot90(od, k=k, axes=(0, 1)).copy()
            conc_rotated = np.rot90(conc, k=k, axes=(0, 1)).copy()
        return od_rotated, conc_rotated


def create_data_loaders(data_dir: str,
                       batch_size: int = 4,
                       num_workers: int = 0,
                       validation_split: float = 0.2,
                       random_seed: int = 42,
                       scaler=None,
                       horizontal_flip_prob: float = 0.0,
                       vertical_flip_prob: float = 0.0,
                       rotation_prob: float = 0.0,
                       use_concentration: bool = True,
                       fixed_stain_matrix=None,
                       sample_number: Optional[int] = None) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders
    Uses by_filename mode to split dataset, avoiding data leakage
    
    Args:
        data_dir (str): Data directory
        batch_size (int): Batch size
        num_workers (int): Number of worker processes
        validation_split (float): Validation split ratio (0.0 means no split, all used for training)
        random_seed (int): Random seed
        scaler: Concentration scaler; if provided, scaling is applied
        horizontal_flip_prob (float): Horizontal flip augmentation ratio (0-1), 0 means no augmentation
        vertical_flip_prob (float): Vertical flip augmentation ratio (0-1), 0 means no augmentation
        rotation_prob (float): Rotation augmentation ratio (0-1), 0 means no augmentation
        use_concentration (bool): Whether to load concentration files; if False, only loads OD files
        fixed_stain_matrix: Fixed stain matrix (list/ndarray); when provided, skips per-patch GT stain matrix loading
        sample_number (int, optional): Maximum number of samples to use; None means use all samples
    
    Returns:
        tuple: (train_loader, val_loader, data_info_dict)
        data_info_dict contains: total_samples, train_samples, val_samples
    """
    use_gt_stain_matrix = fixed_stain_matrix is None
    
    full_dataset = StainDataset(data_dir, transform=None, use_gt_stain_matrix=use_gt_stain_matrix, 
                                use_concentration=use_concentration)
    all_indices = full_dataset.file_indices
    
    if len(all_indices) == 0:
        raise ValueError(f"No data files found in directory {data_dir}")
    
    total_samples = len(all_indices)
    
    np.random.seed(random_seed)
    if sample_number is not None and sample_number < total_samples:
        all_indices = list(np.random.choice(all_indices, size=sample_number, replace=False))
        print(f"Sampling {sample_number}/{total_samples} samples")
    else:
        print(f"Using all {total_samples} samples")
    
    print(f"Using by_filename mode to split dataset (grouped by file prefix)")
    
    # 1. Extract prefixes from all files and group them
    prefix_to_files = {}
    for file_idx in all_indices:
        prefix = extract_file_prefix(file_idx)
        if prefix not in prefix_to_files:
            prefix_to_files[prefix] = []
        prefix_to_files[prefix].append(file_idx)
    
    unique_prefixes = list(prefix_to_files.keys())
    print(f"  Found {len(unique_prefixes)} unique file prefixes")
    print(f"  Average {len(all_indices)/len(unique_prefixes):.1f} files per prefix")
    
    # 3. Randomly shuffle prefixes
    shuffled_prefixes = np.random.permutation(unique_prefixes)
    
    val_prefix_count = int(len(shuffled_prefixes) * validation_split)
    val_prefixes = set(shuffled_prefixes[:val_prefix_count])
    train_prefixes = set(shuffled_prefixes[val_prefix_count:])
    
    train_indices = []
    val_indices = []
    for prefix in unique_prefixes:
        files = prefix_to_files[prefix]
        if prefix in val_prefixes:
            val_indices.extend(files)
        else:
            train_indices.extend(files)
    
    print(f"Data split:")
    print(f"  Training set prefixes: {len(train_prefixes)}, files: {len(train_indices)}")
    print(f"  Validation set prefixes: {len(val_prefixes)}, files: {len(val_indices)}")
    
    # Check if data augmentation is needed
    use_augmentation = (horizontal_flip_prob > 0 or vertical_flip_prob > 0 or rotation_prob > 0)
    
    if use_augmentation:
        print(f"\nDeterministic data augmentation enabled:")
        print(f"  Horizontal flip ratio: {horizontal_flip_prob*100:.1f}%")
        print(f"  Vertical flip ratio: {vertical_flip_prob*100:.1f}%")
        print(f"  Rotation ratio: {rotation_prob*100:.1f}%")
        
        base_train_dataset = StainDataset(
            data_dir=data_dir,
            file_indices=train_indices,
            transform=get_val_transforms(scaler=scaler),  # Use validation transform (no random augmentation)
            use_gt_stain_matrix=use_gt_stain_matrix,
            use_concentration=use_concentration
        )
        
        train_dataset = AugmentedStainDataset(
            base_dataset=base_train_dataset,
            horizontal_flip_prob=horizontal_flip_prob,
            vertical_flip_prob=vertical_flip_prob,
            rotation_prob=rotation_prob
        )
        
        base_val_dataset = StainDataset(
            data_dir=data_dir,
            file_indices=val_indices,
            transform=get_val_transforms(scaler=scaler),
            use_gt_stain_matrix=use_gt_stain_matrix,
            use_concentration=use_concentration
        )
        
        val_dataset = AugmentedStainDataset(
            base_dataset=base_val_dataset,
            horizontal_flip_prob=horizontal_flip_prob,
            vertical_flip_prob=vertical_flip_prob,
            rotation_prob=rotation_prob
        )
    else:
        train_dataset = StainDataset(
            data_dir=data_dir,
            file_indices=train_indices,
            transform=get_train_transforms(scaler=scaler),
            use_gt_stain_matrix=use_gt_stain_matrix,
            use_concentration=use_concentration
        )
        
        val_dataset = StainDataset(
            data_dir=data_dir,
            file_indices=val_indices,
            transform=get_val_transforms(scaler=scaler),
            use_gt_stain_matrix=use_gt_stain_matrix,
            use_concentration=use_concentration
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )
    
    # Return data info
    data_info = {
        'total_samples': total_samples,
        'train_samples': len(train_dataset),  # Training samples after augmentation
        'train_samples_original': len(train_indices),  # Original training samples
        'val_samples': len(val_dataset),  # Validation samples after augmentation
        'val_samples_original': len(val_indices)  # Original validation samples
    }
    
    return train_loader, val_loader, data_info


def create_test_loader(data_dir: str,
                      batch_size: int = 1,
                      num_workers: int = 0,
                      scaler=None,
                      use_concentration: bool = True,
                      sample_number: Optional[int] = None,
                      use_gt_stain_matrix: bool = False) -> DataLoader:
    """
    Create test data loader

    Args:
        data_dir (str): Test data directory
        batch_size (int): Batch size
        num_workers (int): Number of worker processes
        scaler: Concentration scaler; if provided, scaling is applied
        use_concentration (bool): Whether to load concentration files; if False, only loads OD files
        sample_number (int, optional): Maximum number of samples to use; None means use all samples
        use_gt_stain_matrix (bool): Whether to load ground-truth stain matrix; default False

    Returns:
        DataLoader: Test data loader
    """
    test_dataset = StainDataset(
        data_dir=data_dir,
        transform=get_val_transforms(scaler=scaler),
        use_concentration=use_concentration,
        use_gt_stain_matrix=use_gt_stain_matrix
    )

    if sample_number is not None and sample_number < len(test_dataset):
        test_dataset = Subset(test_dataset, range(sample_number))

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    return test_loader
