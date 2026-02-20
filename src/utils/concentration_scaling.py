"""
Concentration Data Scaling Module
Computes training set concentration statistics and applies scaling
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import pickle
from typing import Dict, Tuple, Optional


class ConcentrationScaler:
    """Concentration data scaler"""
    
    def __init__(self, channel_names: Optional[list] = None):
        """
        Initialize scaler
        
        Args:
            channel_names (list, optional): List of channel names, e.g. ['EY', 'H', 'LG', 'OG']
        """
        self.channel_names = channel_names or ['Channel_0', 'Channel_1', 'Channel_2', 'Channel_3']
        self.means = None
        self.stds = None
        self.scaling_factors = None
        self.is_fitted = False
    
    def compute_statistics(self, train_loader: DataLoader, save_path: Optional[str] = None) -> Dict:
        """
        Compute mean and standard deviation for each stain concentration in the training set
        
        Args:
            train_loader (DataLoader): Training data loader
            save_path (str, optional): Path to save statistics
        
        Returns:
            dict: Dictionary containing statistics
        """
        print("Computing concentration statistics on training set...")
        
        sum_concentrations = None
        sum_squared_concentrations = None
        total_pixels = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(train_loader, desc="Computing stats")):
                concentration = batch['concentration']  # shape: (batch_size, n_channels, H, W)
                
                if isinstance(concentration, torch.Tensor):
                    conc_np = concentration.cpu().numpy()
                else:
                    conc_np = concentration
                
                conc_np = np.transpose(conc_np, (0, 2, 3, 1))
                
                batch_size, height, width, n_channels = conc_np.shape
                conc_flat = conc_np.reshape(-1, n_channels)
                
                if sum_concentrations is None:
                    sum_concentrations = np.zeros(n_channels, dtype=np.float64)
                    sum_squared_concentrations = np.zeros(n_channels, dtype=np.float64)
                
                sum_concentrations += np.sum(conc_flat, axis=0)
                sum_squared_concentrations += np.sum(conc_flat ** 2, axis=0)
                total_pixels += conc_flat.shape[0]
        
        means = sum_concentrations / total_pixels
        variances = (sum_squared_concentrations / total_pixels) - (means ** 2)
        stds = np.sqrt(variances)
        
        # scaling_factors = mean + 2 * std
        scaling_factors = means + 2 * stds
        
        self.means = means
        self.stds = stds
        self.scaling_factors = scaling_factors
        self.is_fitted = True
        
        stats_dict = {
            'means': means,
            'stds': stds,
            'variances': variances,
            'scaling_factors': scaling_factors,
            'total_pixels': total_pixels,
            'channel_names': self.channel_names
        }
        
        print("\nConcentration Statistics:")
        print("=" * 60)
        for i, channel_name in enumerate(self.channel_names):
            print(f"{channel_name:>8}: Mean={means[i]:.6f}, Std={stds[i]:.6f}, Scale={scaling_factors[i]:.6f}")
        print("=" * 60)
        
        if save_path:
            self.save_statistics(save_path, stats_dict)
        
        return stats_dict
    
    def scale_concentrations(self, concentrations: np.ndarray) -> np.ndarray:
        """
        Scale concentrations using computed scaling factors
        
        Args:
            concentrations (np.ndarray): Original concentration data
        
        Returns:
            np.ndarray: Scaled concentration data
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted yet. Please call compute_statistics first.")
        
        safe_scaling_factors = np.where(self.scaling_factors > 1e-8, self.scaling_factors, 1.0)
        
        scaled_concentrations = concentrations / safe_scaling_factors
        
        return scaled_concentrations
    
    def inverse_scale_concentrations(self, scaled_concentrations: np.ndarray) -> np.ndarray:
        """
        Inverse-scale concentrations back to original scale
        
        Args:
            scaled_concentrations (np.ndarray): Scaled concentration data
        
        Returns:
            np.ndarray: Concentration data in original scale
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted yet. Please call compute_statistics first.")
        
        original_concentrations = scaled_concentrations * self.scaling_factors
        
        return original_concentrations
    
    def save_statistics(self, save_path: str, stats_dict: Optional[Dict] = None):
        """
        Save statistics to file
        
        Args:
            save_path (str): Save path
            stats_dict (dict, optional): Statistics dictionary; if None, uses current scaler statistics
        """
        if stats_dict is None:
            if not self.is_fitted:
                raise ValueError("Scaler not fitted, cannot save statistics.")
            
            stats_dict = {
                'means': self.means,
                'stds': self.stds,
                'variances': self.stds ** 2,
                'scaling_factors': self.scaling_factors,
                'channel_names': self.channel_names
            }
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'wb') as f:
            pickle.dump(stats_dict, f)
        
        print(f"Statistics saved to: {save_path}")
        
        # Also save as text file for easy inspection
        txt_path = save_path.replace('.pkl', '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("Concentration Statistics\n")
            f.write("=" * 60 + "\n")
            
            
            method = stats_dict.get('method', 'normal')
            if method == 'c99_from_predictions':
                f.write(f"Method: c99 (from model predictions)\n")
                f.write(f"Fixed c5: {stats_dict.get('fixed_c5', 0.01):.6f}\n\n")
            else:
                f.write(f"Total pixels: {stats_dict.get('total_pixels', 'N/A')}\n\n")
            
            for i, channel_name in enumerate(stats_dict['channel_names']):
                f.write(f"{channel_name}:\n")
                
                if method == 'c99_from_predictions':
                    c5 = stats_dict.get('c5', [0.01] * len(stats_dict['channel_names']))
                    c99 = stats_dict.get('c99', stats_dict['scaling_factors'])
                    f.write(f"  c5: {c5[i]:.8f}\n")
                    f.write(f"  c99: {c99[i]:.8f}\n")
                    f.write(f"  Scaling factor (c99): {stats_dict['scaling_factors'][i]:.8f}\n\n")
                else:
                    f.write(f"  Mean: {stats_dict.get('means', [0.0] * len(stats_dict['channel_names']))[i]:.8f}\n")
                    f.write(f"  Std: {stats_dict.get('stds', [0.0] * len(stats_dict['channel_names']))[i]:.8f}\n")
                    variances = stats_dict.get('variances')
                    if variances is not None:
                        f.write(f"  Variance: {variances[i]:.8f}\n")
                    else:
                        stds = stats_dict.get('stds', [0.0] * len(stats_dict['channel_names']))
                        f.write(f"  Variance: {(stds[i] ** 2):.8f}\n")
                    f.write(f"  Scaling factor (mean+2*std): {stats_dict['scaling_factors'][i]:.8f}\n\n")
        
        print(f"Statistics text file saved to: {txt_path}")
    
    def load_statistics(self, load_path: str):
        """
        Load statistics from file
        
        Args:
            load_path (str): File path to load from
        """
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Statistics file does not exist: {load_path}")
        
        with open(load_path, 'rb') as f:
            stats_dict = pickle.load(f)
        
        self.means = stats_dict['means']
        self.stds = stats_dict['stds']
        self.scaling_factors = stats_dict['scaling_factors']
        self.channel_names = stats_dict.get('channel_names', self.channel_names)
        self.is_fitted = True
        
        print(f"Statistics loaded from {load_path}")
        print("Loaded scaler - Scale per channel:")
        for i, channel_name in enumerate(self.channel_names):
            print(f"  {channel_name}: {self.scaling_factors[i]:.6f}")


class ScaledStainAugmentation:
    """Stain data augmentation class with scaling"""
    
    def __init__(self, 
                 scaler: ConcentrationScaler,
                 horizontal_flip_prob=0.5,
                 vertical_flip_prob=0.5,
                 rotation_prob=0.5,
                 apply_augmentation=True):
        """
        Initialize augmentation with scaling
        
        Args:
            scaler (ConcentrationScaler): Concentration scaler
            horizontal_flip_prob (float): Horizontal flip probability
            vertical_flip_prob (float): Vertical flip probability  
            rotation_prob (float): Rotation probability
            apply_augmentation (bool): Whether to apply data augmentation
        """
        self.scaler = scaler
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.rotation_prob = rotation_prob
        self.apply_augmentation = apply_augmentation
        
        self.rotation_angles = [0, 90, 180, 270]
    
    def __call__(self, optical_density, concentration):
        """
        Apply data augmentation and concentration scaling
        
        Args:
            optical_density (np.ndarray): Optical density data, shape (H, W, C)
            concentration (np.ndarray): Concentration data, shape (H, W, C)
        
        Returns:
            tuple: Augmented and scaled (optical_density, concentration)
        """
        if isinstance(optical_density, torch.Tensor):
            od_np = optical_density.cpu().numpy()
        else:
            od_np = optical_density.copy()
            
        if isinstance(concentration, torch.Tensor):
            conc_np = concentration.cpu().numpy()
        else:
            conc_np = concentration.copy()
        
        if self.apply_augmentation:
            od_np, conc_np = self._apply_transforms(od_np, conc_np)
        
        if self.scaler.is_fitted:
            conc_np = self.scaler.scale_concentrations(conc_np)
        
        return od_np, conc_np
    
    def _apply_transforms(self, od_data, conc_data):
        """Apply geometric transforms"""
        import random
        
        if random.random() < self.horizontal_flip_prob:
            od_data = np.flip(od_data, axis=1).copy()
            conc_data = np.flip(conc_data, axis=1).copy()
        
        if random.random() < self.vertical_flip_prob:
            od_data = np.flip(od_data, axis=0).copy()
            conc_data = np.flip(conc_data, axis=0).copy()
        
        if random.random() < self.rotation_prob:
            angle = random.choice(self.rotation_angles)
            if angle != 0:
                k = angle // 90
                od_data = np.rot90(od_data, k=k, axes=(0, 1)).copy()
                conc_data = np.rot90(conc_data, k=k, axes=(0, 1)).copy()
        
        return od_data, conc_data


def create_concentration_scaler(train_loader: DataLoader, 
                              channel_names: Optional[list] = None,
                              save_path: Optional[str] = None) -> ConcentrationScaler:
    """
    Convenience function to create and fit a concentration scaler
    
    Args:
        train_loader (DataLoader): Training data loader
        channel_names (list, optional): List of channel names
        save_path (str, optional): Path to save statistics
    
    Returns:
        ConcentrationScaler: Fitted scaler
    """
    scaler = ConcentrationScaler(channel_names=channel_names)
    scaler.compute_statistics(train_loader, save_path=save_path)
    return scaler


def create_concentration_scaler_from_predictions(model,
                                                train_loader: DataLoader,
                                                channel_names: Optional[list] = None,
                                                device: str = 'cuda',
                                                fixed_stain_matrix: Optional[torch.Tensor] = None,
                                                save_path: Optional[str] = None) -> ConcentrationScaler:
    """
    Create and fit concentration scaler from base model predictions (for fine-tuning)
    
    Pipeline:
    1. If the base model was trained with a scaler, first scale the GT concentrations
    2. Model forward pass yields predictions in scaled space
    3. Inverse-scale predictions back to original scale
    4. Compute statistics in original scale
    
    Args:
        model: Base model (weights loaded, includes scaler)
        train_loader (DataLoader): Training data loader (GT concentrations unscaled)
        channel_names (list, optional): List of channel names
        device (str): Compute device
        fixed_stain_matrix (torch.Tensor, optional): Fixed stain matrix, shape (3, 4)
        save_path (str, optional): Path to save statistics
    
    Returns:
        ConcentrationScaler: Fitted scaler
    """
    print("Computing concentration statistics from base model predictions...")
    
    model = model.to(device)
    model.eval()
    
    base_model_scaler = None
    if hasattr(model, 'scaler') and model.scaler is not None:
        base_model_scaler = model.scaler
        print(f"  Base model includes scaler")
        print(f"  Base model scaling factors: {base_model_scaler.scaling_factors}")
        print(f"  Pipeline: OD -> Model -> scaled prediction -> inverse-scale -> original prediction")
    else:
        print(f"  Base model does not include scaler")
        print(f"  Pipeline: OD -> Model -> original prediction")
    
    sum_concentrations = None
    sum_squared_concentrations = None
    total_pixels = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(train_loader, desc="Predicting for stats")):
            optical_density = batch['optical_density'].to(device)  # (B, 3, H, W)
            gt_concentration = batch['concentration']  # (B, 4, H, W) - original scale
            
            if base_model_scaler is not None:
                gt_conc_np = gt_concentration.cpu().numpy()
                gt_conc_np = np.transpose(gt_conc_np, (0, 2, 3, 1))  # (B, C, H, W) -> (B, H, W, C)
                gt_conc_scaled = base_model_scaler.scale_concentrations(gt_conc_np)
                gt_conc_scaled = np.transpose(gt_conc_scaled, (0, 3, 1, 2))
                gt_conc_scaled_tensor = torch.from_numpy(gt_conc_scaled).float().to(device)
            
            outputs = model(optical_density)
            
            if isinstance(outputs, tuple):
                concentration_pred = outputs[1]  # concentration_features: (B, 4, H, W)
            else:
                concentration_pred = outputs
            
            conc_np = concentration_pred.cpu().numpy()
            
            conc_np = np.transpose(conc_np, (0, 2, 3, 1))
            
            if base_model_scaler is not None:
                conc_np = base_model_scaler.inverse_scale_concentrations(conc_np)
            
            batch_size, height, width, n_channels = conc_np.shape
            conc_flat = conc_np.reshape(-1, n_channels)
            
            if sum_concentrations is None:
                sum_concentrations = np.zeros(n_channels, dtype=np.float64)
                sum_squared_concentrations = np.zeros(n_channels, dtype=np.float64)
            
            sum_concentrations += np.sum(conc_flat, axis=0)
            sum_squared_concentrations += np.sum(conc_flat ** 2, axis=0)
            total_pixels += conc_flat.shape[0]
    
    means = sum_concentrations / total_pixels
    variances = (sum_squared_concentrations / total_pixels) - (means ** 2)
    stds = np.sqrt(variances)
    
    # scaling_factors = mean + 2 * std
    scaling_factors = means + 2 * stds
    
    scaler = ConcentrationScaler(channel_names=channel_names)
    scaler.means = means
    scaler.stds = stds
    scaler.scaling_factors = scaling_factors
    scaler.is_fitted = True
    
    stats_dict = {
        'means': means,
        'stds': stds,
        'variances': variances,
        'scaling_factors': scaling_factors,
        'total_pixels': total_pixels,
        'channel_names': scaler.channel_names,
        'computed_from': 'base_model_predictions',
        'base_model_had_scaler': base_model_scaler is not None
    }
    
    print("\nConcentration Statistics (from base model predictions, original scale):")
    print("=" * 60)
    for i, channel_name in enumerate(scaler.channel_names):
        print(f"{channel_name:>8}: Mean={means[i]:.6f}, Std={stds[i]:.6f}, Scale={scaling_factors[i]:.6f}")
    print("=" * 60)
    
    if save_path:
        scaler.save_statistics(save_path, stats_dict)
    
    return scaler


def create_concentration_scaler_c99_from_predictions(model,
                                                     train_loader: DataLoader,
                                                     channel_names: Optional[list] = None,
                                                     device: str = 'cuda',
                                                     fixed_c5: float = 0.01,
                                                     save_path: Optional[str] = None) -> ConcentrationScaler:
    """
    Create c99 scaler from base model predictions (for fine-tuning)
    
    Pipeline:
    1. Use base model to predict concentration maps from OD patches
    2. For each channel, remove values <= fixed_c5, then compute the 99th percentile (c99)
    3. Per-channel scaler is set to its c99 value
    
    Args:
        model: Base model (weights loaded)
        train_loader (DataLoader): Training data loader (only OD data needed)
        channel_names (list, optional): List of channel names
        device (str): Compute device
        fixed_c5 (float): Fixed c5 threshold, default 0.01
        save_path (str, optional): Path to save statistics
    
    Returns:
        ConcentrationScaler: Fitted scaler (using c99 as scaling_factors)
    """
    print(f"Computing c99 statistics from base model predictions (fixed_c5={fixed_c5})...")
    
    model = model.to(device)
    model.eval()
    
    base_model_scaler = None
    if hasattr(model, 'scaler') and model.scaler is not None:
        base_model_scaler = model.scaler
        print(f"  Base model includes scaler")
        print(f"  Base model scaling factors: {base_model_scaler.scaling_factors}")
        print(f"  Pipeline: OD -> Model -> scaled prediction -> inverse-scale -> original prediction -> compute c99")
    else:
        print(f"  Base model does not include scaler")
        print(f"  Pipeline: OD -> Model -> original prediction -> compute c99")
    
    all_predictions = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(train_loader, desc="Predicting for c99")):
            optical_density = batch['optical_density'].to(device)  # (B, 3, H, W)
            
            outputs = model(optical_density)
            
            if isinstance(outputs, tuple):
                concentration_pred = outputs[1]  # concentration_features: (B, 4, H, W)
            else:
                concentration_pred = outputs
            
            conc_np = concentration_pred.cpu().numpy()
            
            conc_np = np.transpose(conc_np, (0, 2, 3, 1))
            
            if base_model_scaler is not None:
                conc_np = base_model_scaler.inverse_scale_concentrations(conc_np)
            
            all_predictions.append(conc_np)
    
    all_predictions = np.concatenate(all_predictions, axis=0)  # (N, H, W, C)
    n_channels = all_predictions.shape[-1]
    
    c5_values = np.full(n_channels, fixed_c5, dtype=np.float32)
    c99_values = np.zeros(n_channels, dtype=np.float32)
    
    print(f"\nComputing c99 statistics (fixed c5={fixed_c5}):")
    for i in range(n_channels):
        channel_data = all_predictions[..., i].flatten()
        
        sorted_data = np.sort(channel_data)
        
        filtered_data = sorted_data[sorted_data > fixed_c5]
        
        if len(filtered_data) > 0:
            idx_99 = int(len(filtered_data) * 0.99)
            c99 = filtered_data[idx_99]
        else:
            c99 = sorted_data[-1]
            print(f"  WARNING: Channel {i}: no data after filtering, using max value as c99")
        
        c99_values[i] = c99
        
        channel_name = channel_names[i] if channel_names and i < len(channel_names) else f"Channel_{i}"
        print(f"  {channel_name}: c5={fixed_c5:.6f} (fixed), c99={c99:.6f}, "
              f"range=[{channel_data.min():.6f}, {channel_data.max():.6f}], "
              f"filtered_count={len(filtered_data)}/{len(channel_data)}")
    
    scaler = ConcentrationScaler(channel_names=channel_names)
    scaler.means = np.zeros(n_channels, dtype=np.float32)
    scaler.stds = np.zeros(n_channels, dtype=np.float32)
    scaler.scaling_factors = c99_values
    scaler.is_fitted = True
    
    stats_dict = {
        'method': 'c99_from_predictions',
        'fixed_c5': fixed_c5,
        'c5': c5_values,
        'c99': c99_values,
        'scaling_factors': c99_values,
        'means': scaler.means,
        'stds': scaler.stds,
        'variances': scaler.stds ** 2,
        'channel_names': scaler.channel_names,
        'computed_from': 'base_model_predictions',
        'base_model_had_scaler': base_model_scaler is not None
    }
    
    print("\nFinal Scaling Factors (c99):")
    print("=" * 60)
    for i, channel_name in enumerate(scaler.channel_names):
        print(f"{channel_name:>8}: {c99_values[i]:.6f}")
    print("=" * 60)
    
    if save_path:
        scaler.save_statistics(save_path, stats_dict)
    
    return scaler


def load_scaler_from_model(model_path: str) -> Optional[ConcentrationScaler]:
    """
    Load scaler from saved model file
    
    Args:
        model_path (str): Model file path
    
    Returns:
        ConcentrationScaler or None: Loaded scaler, or None if the model contains no scaler info
    """
    import torch
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    
    if 'scaler' not in checkpoint or checkpoint['scaler'] is None:
        print("No scaler information found in the model file")
        return None
    
    scaler_info = checkpoint['scaler']
    
    scaler = ConcentrationScaler(channel_names=scaler_info['channel_names'])
    scaler.means = scaler_info['means']
    scaler.stds = scaler_info['stds']
    scaler.scaling_factors = scaler_info['scaling_factors']
    scaler.is_fitted = scaler_info['is_fitted']
    
    print(f"Successfully loaded scaler from model: {model_path}")
    print("Scaler scale per channel:")
    for i, channel_name in enumerate(scaler.channel_names):
        print(f"  {channel_name}: {scaler.scaling_factors[i]:.6f}")
    return scaler


def evaluate_with_scaler(predictions_scaled, targets_scaled, scaler=None):
    """
    Compute evaluation metrics at both original and scaled scales using scaler
    
    Args:
        predictions_scaled (torch.Tensor): Scaled predictions, shape (B, C, H, W)
        targets_scaled (torch.Tensor): Scaled targets, shape (B, C, H, W)
        scaler (ConcentrationScaler, optional): Scaler; if None, only scaled metrics are computed
    
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    import torch
    
    results = {}
    
    mse_scaled = torch.mean((predictions_scaled - targets_scaled) ** 2)
    rmse_scaled = torch.sqrt(mse_scaled)
    results['rmse_scaled'] = rmse_scaled.item()
    
    if scaler is not None:
        batch_size = predictions_scaled.shape[0]
        total_mse_original = 0.0
        
        for i in range(batch_size):
            pred_np = predictions_scaled[i].cpu().numpy().transpose(1, 2, 0)  # (C, H, W) -> (H, W, C)
            target_np = targets_scaled[i].cpu().numpy().transpose(1, 2, 0)  # (C, H, W) -> (H, W, C)
            
            pred_original_np = scaler.inverse_scale_concentrations(pred_np)
            target_original_np = scaler.inverse_scale_concentrations(target_np)
            
            mse_sample = np.mean((pred_original_np - target_original_np) ** 2)
            total_mse_original += mse_sample
        
        mse_original = total_mse_original / batch_size
        rmse_original = np.sqrt(mse_original)
        results['rmse_original'] = rmse_original
    else:
        results['rmse_original'] = results['rmse_scaled']
    
    return results
