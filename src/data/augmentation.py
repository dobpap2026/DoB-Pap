"""
Data augmentation module
Implements simple flips and 90-degree multiple rotations
"""

import torch
import numpy as np
import random
from typing import Tuple


class StainAugmentation:
    """Stain data augmentation class"""
    
    def __init__(self, 
                 horizontal_flip_prob=0.5,
                 vertical_flip_prob=0.5,
                 rotation_prob=0.5,
                 apply_augmentation=True):
        """
        Initialize data augmentation
        
        Args:
            horizontal_flip_prob (float): Horizontal flip probability
            vertical_flip_prob (float): Vertical flip probability  
            rotation_prob (float): Rotation probability
            apply_augmentation (bool): Whether to apply data augmentation
        """
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.rotation_prob = rotation_prob
        self.apply_augmentation = apply_augmentation
        
        # Possible rotation angles (multiples of 90 degrees)
        self.rotation_angles = [0, 90, 180, 270]
    
    def __call__(self, optical_density, concentration):
        """
        Apply data augmentation
        
        Args:
            optical_density (np.ndarray): Optical density data, shape (H, W, C)
            concentration (np.ndarray): Concentration data, shape (H, W, C)
        
        Returns:
            tuple: Augmented (optical_density, concentration)
        """
        if not self.apply_augmentation:
            return optical_density, concentration
        
        if isinstance(optical_density, torch.Tensor):
            od_np = optical_density.cpu().numpy()
        else:
            od_np = optical_density.copy()
            
        if isinstance(concentration, torch.Tensor):
            conc_np = concentration.cpu().numpy()
        else:
            conc_np = concentration.copy()
        
        od_aug, conc_aug = self._apply_transforms(od_np, conc_np)
        
        return od_aug, conc_aug
    
    def _apply_transforms(self, od_data, conc_data):
        """
        Apply transforms
        Ensures OD and concentration files receive the same augmentation operations
        """
        should_h_flip = random.random() < self.horizontal_flip_prob
        if should_h_flip:
            od_data = np.flip(od_data, axis=1).copy()
            conc_data = np.flip(conc_data, axis=1).copy()
        
        should_v_flip = random.random() < self.vertical_flip_prob
        if should_v_flip:
            od_data = np.flip(od_data, axis=0).copy()
            conc_data = np.flip(conc_data, axis=0).copy()
        
        should_rotate = random.random() < self.rotation_prob
        if should_rotate:
            angle = random.choice(self.rotation_angles)
            if angle != 0:
                k = angle // 90
                od_data = np.rot90(od_data, k=k, axes=(0, 1)).copy()
                conc_data = np.rot90(conc_data, k=k, axes=(0, 1)).copy()
        
        return od_data, conc_data


class ToTensor:
    """Convert numpy arrays to torch tensors"""
    
    def __init__(self, normalize=True):
        self.normalize = normalize
    
    def __call__(self, optical_density, concentration):
        """
        Convert to tensors and rearrange dimension order
        
        Args:
            optical_density (np.ndarray): Shape (H, W, C)
            concentration (np.ndarray): Shape (H, W, C)
        
        Returns:
            tuple: (torch.Tensor, torch.Tensor) with shape (C, H, W)
        """
        od_tensor = torch.from_numpy(optical_density).float()
        conc_tensor = torch.from_numpy(concentration).float()
        
        # Rearrange dimension order: (H, W, C) -> (C, H, W)
        od_tensor = od_tensor.permute(2, 0, 1)
        conc_tensor = conc_tensor.permute(2, 0, 1)
        
        return od_tensor, conc_tensor


class Compose:
    """Compose multiple transforms"""
    
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, optical_density, concentration):
        for transform in self.transforms:
            optical_density, concentration = transform(optical_density, concentration)
        return optical_density, concentration


def get_train_transforms(horizontal_flip_prob=0.5,
                        vertical_flip_prob=0.5,
                        rotation_prob=0.5,
                        scaler=None):
    """
    Get data transforms for training
    
    Args:
        horizontal_flip_prob (float): Horizontal flip probability
        vertical_flip_prob (float): Vertical flip probability
        rotation_prob (float): Rotation probability
        scaler: Concentration scaler; if provided, scaling is applied
    
    Returns:
        Compose: Composed transforms
    """
    if scaler is not None:
        # Use augmentation with scaling
        from ..utils.concentration_scaling import ScaledStainAugmentation
        return Compose([
            ScaledStainAugmentation(
                scaler=scaler,
                horizontal_flip_prob=horizontal_flip_prob,
                vertical_flip_prob=vertical_flip_prob,
                rotation_prob=rotation_prob,
                apply_augmentation=True
            ),
            ToTensor()
        ])
    else:
        return Compose([
            StainAugmentation(
                horizontal_flip_prob=horizontal_flip_prob,
                vertical_flip_prob=vertical_flip_prob,
                rotation_prob=rotation_prob,
                apply_augmentation=True
            ),
            ToTensor()
        ])


def get_val_transforms(scaler=None):
    """
    Get data transforms for validation (without augmentation)
    
    Args:
        scaler: Concentration scaler; if provided, scaling is applied
    
    Returns:
        Compose: Composed transforms
    """
    if scaler is not None:
        # Use transforms with scaling (but without geometric augmentation)
        from ..utils.concentration_scaling import ScaledStainAugmentation
        return Compose([
            ScaledStainAugmentation(
                scaler=scaler,
                apply_augmentation=False
            ),
            ToTensor()
        ])
    else:
        return Compose([
            StainAugmentation(apply_augmentation=False),
            ToTensor()
        ])
