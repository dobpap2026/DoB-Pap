"""
Evaluation metrics implementation
Contains RMSE, SRE, and SSIM metrics
"""

import torch
import numpy as np
from skimage.metrics import structural_similarity


def rmse(predictions, targets, reduction='patch_mean'):
    """
    Compute Root Mean Square Error (RMSE) - averaged over patches
    
    Args:
        predictions (torch.Tensor): Predictions, shape (B, C, H, W) or (B, C*H*W)
        targets (torch.Tensor): Ground truth, same shape as predictions
        reduction (str): 'mean', 'channel_mean', 'patch_mean'
    
    Returns:
        torch.Tensor: RMSE value
    """
    squared_diff = (predictions - targets) ** 2
    
    if reduction == 'mean':
        mse = torch.mean(squared_diff)
        rmse_val = torch.sqrt(mse)
    elif reduction == 'patch_mean':
        # (B, C, H, W) -> (B,) RMSE per sample, then average
        mse_per_patch = torch.mean(squared_diff, dim=[1, 2, 3])  # Average over C,H,W
        rmse_per_patch = torch.sqrt(mse_per_patch)  # (B,)
        rmse_val = torch.mean(rmse_per_patch)  # Average over patches
    elif reduction == 'channel_mean':
        # Per-channel patch average, (B, C, H, W) -> (C,)
        mse_per_patch_per_channel = torch.mean(squared_diff, dim=[2, 3])  # (B, C) MSE per patch per channel
        rmse_per_patch_per_channel = torch.sqrt(mse_per_patch_per_channel)  # (B, C) RMSE per patch per channel
        rmse_val = torch.mean(rmse_per_patch_per_channel, dim=0)  # Average over patches -> (C,) mean RMSE per channel
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")

    return rmse_val


def sre(predictions, targets, reduction='patch_mean', eps=1e-8):
    """
    Compute Signal to Reconstruction Error (SRE) - averaged over patches
    SRE = 10 * log10(signal_power / error_power)
    
    Args:
        predictions (torch.Tensor): Predictions, shape (B, C, H, W)
        targets (torch.Tensor): Ground truth, same shape as predictions
        reduction (str): 'mean', 'channel_mean', 'patch_mean'
        eps (float): Small constant to prevent division by zero
    
    Returns:
        torch.Tensor: SRE value (in dB)
    """
    if reduction == 'mean':
        signal_power = torch.mean(targets ** 2)
        error_power = torch.mean((predictions - targets) ** 2)
        sre_val = 10 * torch.log10((signal_power + eps) / (error_power + eps))
    elif reduction == 'patch_mean':
        # (B, C, H, W) -> (B,) SRE per sample, then average
        signal_power_per_patch = torch.mean(targets ** 2, dim=[1, 2, 3])  # Average over C,H,W
        error_power_per_patch = torch.mean((predictions - targets) ** 2, dim=[1, 2, 3])
        sre_per_patch = 10 * torch.log10((signal_power_per_patch + eps) / (error_power_per_patch + eps))  # (B,)
        sre_val = torch.mean(sre_per_patch)  # Average over patches
    elif reduction == 'channel_mean':
        # Per-channel patch average, (B, C, H, W) -> (C,)
        signal_power_per_patch_per_channel = torch.mean(targets ** 2, dim=[2, 3])  # (B, C) signal power per patch per channel
        error_power_per_patch_per_channel = torch.mean((predictions - targets) ** 2, dim=[2, 3])  # (B, C) error power per patch per channel
        sre_per_patch_per_channel = 10 * torch.log10((signal_power_per_patch_per_channel + eps) / (error_power_per_patch_per_channel + eps))  # (B, C)
        sre_val = torch.mean(sre_per_patch_per_channel, dim=0)  # Average over patches -> (C,) mean SRE per channel
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")
    
    return sre_val


def ssim(predictions, targets, reduction='patch_mean', data_range=1.0, data_range_per_channel=None):
    """
    Calculate Structural Similarity Index (SSIM)
    Uses 11x11 Gaussian window (sigma=1.5), reflection padding
    
    Args:
        predictions (torch.Tensor): Predictions, shape (B, C, H, W)
        targets (torch.Tensor): Ground truth, same shape as predictions
        reduction (str): 'mean', 'channel_mean', 'patch_mean'
        data_range (float): Dynamic range L, default 1.0 (suitable for [0,1] normalized data)
        data_range_per_channel (np.ndarray or torch.Tensor): Per-channel dynamic ranges, shape (C,), overrides data_range if provided
    
    Returns:
        torch.Tensor: SSIM value, typically in range [0, 1]
    """
    pred_np = predictions.cpu().numpy()
    target_np = targets.cpu().numpy()
    
    # Handle data_range_per_channel
    if data_range_per_channel is not None:
        if isinstance(data_range_per_channel, torch.Tensor):
            data_range_per_channel = data_range_per_channel.cpu().numpy()
        data_range_per_channel = np.asarray(data_range_per_channel)
    
    if reduction in ('mean', 'patch_mean'):
        batch_size, n_channels = pred_np.shape[0], pred_np.shape[1]
        ssim_per_patch = []
        
        for b in range(batch_size):
            channel_ssim_list = []
            for c in range(n_channels):
                pred_channel = pred_np[b, c, :, :]
                target_channel = target_np[b, c, :, :]
                
                if data_range_per_channel is not None:
                    current_data_range = data_range_per_channel[c]
                else:
                    current_data_range = data_range
                
                ssim_val = structural_similarity(
                    target_channel, 
                    pred_channel, 
                    data_range=current_data_range,
                    gaussian_weights=True,
                    sigma=1.5,
                    win_size=11,
                    K1=0.01,
                    K2=0.03
                )
                channel_ssim_list.append(ssim_val)
            
            ssim_per_patch.append(np.mean(channel_ssim_list))
        
        ssim_val = torch.tensor(np.mean(ssim_per_patch), dtype=predictions.dtype, device=predictions.device)
        
    elif reduction == 'channel_mean':
        # Per-channel SSIM, averaged across patches for each channel
        # (B, C, H, W) -> (C,) mean SSIM per channel
        batch_size, n_channels = pred_np.shape[0], pred_np.shape[1]
        channel_ssim_list = []
        
        for c in range(n_channels):
            ssim_per_patch = []
            for b in range(batch_size):
                pred_channel = pred_np[b, c, :, :]  # (H, W)
                target_channel = target_np[b, c, :, :]  # (H, W)
                
                # Determine data_range for current channel
                if data_range_per_channel is not None:
                    current_data_range = data_range_per_channel[c]
                else:
                    current_data_range = data_range
                
                ssim_val = structural_similarity(
                    target_channel, 
                    pred_channel, 
                    data_range=current_data_range,
                    gaussian_weights=True,
                    sigma=1.5,
                    win_size=11,
                    K1=0.01,
                    K2=0.03
                )
                ssim_per_patch.append(ssim_val)
            
            # Average SSIM for this channel
            channel_ssim = np.mean(ssim_per_patch)
            channel_ssim_list.append(channel_ssim)
        
        ssim_val = torch.tensor(channel_ssim_list, dtype=predictions.dtype, device=predictions.device)  # (C,)
        
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")
    
    return ssim_val


def calculate_metrics(predictions, targets, use_patch_mean=True, data_range_per_channel=None):
    """
    Compute all evaluation metrics - supports patch-wise averaging
    
    Args:
        predictions (torch.Tensor): Predictions, shape (B, C, H, W)
        targets (torch.Tensor): Ground truth, same shape as predictions
        use_patch_mean (bool): Whether to use patch-wise averaging
        data_range_per_channel (np.ndarray or torch.Tensor): Per-channel dynamic ranges, shape (C,), for SSIM computation
    
    Returns:
        dict: Dictionary containing various metrics
    """
    with torch.no_grad():
        reduction_type = 'patch_mean' if use_patch_mean else 'mean'
        
        # Overall metrics - using patch average
        overall_rmse = rmse(predictions, targets, reduction=reduction_type)
        overall_sre = sre(predictions, targets, reduction=reduction_type)
        
        # Per-channel metrics - using patch-wise averaging
        if use_patch_mean:
            # Use reduction='channel_mean' for per-channel patch-wise averaging
            channel_rmse = rmse(predictions, targets, reduction='channel_mean')  # (C,) patch-averaged RMSE per channel
            channel_sre = sre(predictions, targets, reduction='channel_mean')    # (C,) patch-averaged SRE per channel
            channel_ssim = ssim(predictions, targets, reduction='channel_mean', data_range_per_channel=data_range_per_channel)  # (C,) patch-averaged SSIM per channel
            
            mean_channel_rmse = channel_rmse.cpu().numpy()
            mean_channel_sre = channel_sre.cpu().numpy()
            mean_channel_ssim = channel_ssim.cpu().numpy()
        else:
            # Global average computation
            channel_rmse = rmse(predictions, targets, reduction='mean')  # scalar
            channel_sre = sre(predictions, targets, reduction='mean')    # scalar
            channel_ssim = ssim(predictions, targets, reduction='mean')   # scalar
            
            # Expand scalar to per-channel values for interface consistency
            num_channels = predictions.shape[1]
            mean_channel_rmse = np.full(num_channels, channel_rmse.item())
            mean_channel_sre = np.full(num_channels, channel_sre.item())
            mean_channel_ssim = np.full(num_channels, channel_ssim.item())
        
        overall_ssim = ssim(predictions, targets, reduction='patch_mean' if use_patch_mean else 'mean', data_range_per_channel=data_range_per_channel)
        
        if use_patch_mean:
            squared_diff = (predictions - targets) ** 2
            abs_diff = torch.abs(predictions - targets)
            
            mse_per_patch = torch.mean(squared_diff, dim=[1, 2, 3])
            mae_per_patch = torch.mean(abs_diff, dim=[1, 2, 3])
            
            mse_val = torch.mean(mse_per_patch)
            mae_val = torch.mean(mae_per_patch)
        else:
            mse_val = torch.mean((predictions - targets) ** 2)
            mae_val = torch.mean(torch.abs(predictions - targets))
        
        metrics = {
            'rmse': overall_rmse.item(),
            'sre': overall_sre.item(),
            'ssim': overall_ssim.item(),
            'mse': mse_val.item(),
            'mae': mae_val.item(),
            'channel_rmse': mean_channel_rmse,
            'channel_sre': mean_channel_sre,
            'channel_ssim': mean_channel_ssim
        }
        
        return metrics


def metrics_to_string(metrics, channel_names=None):
    """
    Convert metrics to a readable string, including standard deviation
    
    Args:
        metrics (dict): Metrics dictionary
        channel_names (list): Channel names, default ['EY', 'H', 'LG', 'OG']
    
    Returns:
        str: Formatted metrics string
    """
    if channel_names is None:
        channel_names = ['EY', 'H', 'LG', 'OG']
    
    lines = []
    lines.append(f"Overall metrics:")
    
    # Check if standard deviation info is available
    has_std = 'rmse_std' in metrics
    
    if has_std:
        lines.append(f"  RMSE: {metrics['rmse']:.6f} ± {metrics['rmse_std']:.6f}")
        lines.append(f"  SRE:  {metrics['sre']:.2f} ± {metrics['sre_std']:.2f} dB")
        if 'ssim' in metrics:
            ssim_std = metrics.get('ssim_std', 0.0)
            lines.append(f"  SSIM: {metrics['ssim']:.6f} ± {ssim_std:.6f}")
        lines.append(f"  MSE:  {metrics['mse']:.6f} ± {metrics['mse_std']:.6f}")
        lines.append(f"  MAE:  {metrics['mae']:.6f} ± {metrics['mae_std']:.6f}")
    else:
        lines.append(f"  RMSE: {metrics['rmse']:.6f}")
        lines.append(f"  SRE:  {metrics['sre']:.2f} dB")
        if 'ssim' in metrics:
            lines.append(f"  SSIM: {metrics['ssim']:.6f}")
        lines.append(f"  MSE:  {metrics['mse']:.6f}")
        lines.append(f"  MAE:  {metrics['mae']:.6f}")
    
    lines.append(f"\nPer-channel metrics:")
    for i, name in enumerate(channel_names):
        if i < len(metrics['channel_rmse']):
            if has_std and i < len(metrics.get('channel_rmse_std', [])):
                ssim_str = ""
                if 'channel_ssim' in metrics and i < len(metrics['channel_ssim']):
                    channel_ssim_std = metrics.get('channel_ssim_std', [])
                    if len(channel_ssim_std) > i:
                        ssim_str = f", SSIM={metrics['channel_ssim'][i]:.6f}±{channel_ssim_std[i]:.6f}"
                    else:
                        ssim_str = f", SSIM={metrics['channel_ssim'][i]:.6f}"
                lines.append(f"  {name}: RMSE={metrics['channel_rmse'][i]:.6f}±{metrics['channel_rmse_std'][i]:.6f}, SRE={metrics['channel_sre'][i]:.2f}±{metrics['channel_sre_std'][i]:.2f}dB{ssim_str}")
            else:
                ssim_str = ""
                if 'channel_ssim' in metrics and i < len(metrics['channel_ssim']):
                    ssim_str = f", SSIM={metrics['channel_ssim'][i]:.6f}"
                lines.append(f"  {name}: RMSE={metrics['channel_rmse'][i]:.6f}, SRE={metrics['channel_sre'][i]:.2f}dB{ssim_str}")
    
    return '\n'.join(lines)


class MetricsTracker:
    """Metrics tracker for recording metrics during training
    
    Modified version: collects all predictions and targets, then computes global metrics at the end
    Supports computing standard deviation of metrics
    """
    
    def __init__(self, channel_names=None):
        self.channel_names = channel_names or ['EY', 'H', 'LG', 'OG']
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        # Batch average computation
        self.rmse_sum = 0.0
        self.sre_sum = 0.0
        self.ssim_sum = 0.0
        self.mse_sum = 0.0
        self.mae_sum = 0.0
        self.count = 0
        self.channel_rmse_sum = np.zeros(4)
        self.channel_sre_sum = np.zeros(4)
        self.channel_ssim_sum = np.zeros(4)
        
        # Lists for standard deviation computation
        self.rmse_list = []
        self.sre_list = []
        self.ssim_list = []
        self.mse_list = []
        self.mae_list = []
        self.channel_rmse_list = []
        self.channel_sre_list = []
        self.channel_ssim_list = []
    
    def update(self, predictions, targets, data_range_per_channel=None):
        """
        Update metrics - batch average computation
        
        Args:
            predictions: Predictions
            targets: Ground truth
            data_range_per_channel: Per-channel dynamic ranges for SSIM computation
        """
        metrics = calculate_metrics(predictions, targets, use_patch_mean=True, data_range_per_channel=data_range_per_channel)
        self.rmse_sum += metrics['rmse']
        self.sre_sum += metrics['sre']
        if 'ssim' in metrics:
            self.ssim_sum += metrics['ssim']
        self.mse_sum += metrics['mse']
        self.mae_sum += metrics['mae']
        self.channel_rmse_sum += metrics['channel_rmse']
        self.channel_sre_sum += metrics['channel_sre']
        if 'channel_ssim' in metrics:
            self.channel_ssim_sum += metrics['channel_ssim']
        self.count += 1
        
        self.rmse_list.append(metrics['rmse'])
        self.sre_list.append(metrics['sre'])
        if 'ssim' in metrics:
            self.ssim_list.append(metrics['ssim'])
        self.mse_list.append(metrics['mse'])
        self.mae_list.append(metrics['mae'])
        self.channel_rmse_list.append(metrics['channel_rmse'])
        self.channel_sre_list.append(metrics['channel_sre'])
        if 'channel_ssim' in metrics:
            self.channel_ssim_list.append(metrics['channel_ssim'])
    
    def get_average_metrics(self):
        """Get batch-averaged metrics and standard deviations"""
        if self.count == 0:
            return None
        
        rmse_mean = self.rmse_sum / self.count
        sre_mean = self.sre_sum / self.count
        ssim_mean = self.ssim_sum / self.count if len(self.ssim_list) > 0 else 0.0
        mse_mean = self.mse_sum / self.count
        mae_mean = self.mae_sum / self.count
        channel_rmse_mean = self.channel_rmse_sum / self.count
        channel_sre_mean = self.channel_sre_sum / self.count
        channel_ssim_mean = self.channel_ssim_sum / self.count if len(self.channel_ssim_list) > 0 else np.zeros_like(channel_rmse_mean)
        
        rmse_std = np.std(self.rmse_list) if len(self.rmse_list) > 1 else 0.0
        sre_std = np.std(self.sre_list) if len(self.sre_list) > 1 else 0.0
        ssim_std = np.std(self.ssim_list) if len(self.ssim_list) > 1 else 0.0
        mse_std = np.std(self.mse_list) if len(self.mse_list) > 1 else 0.0
        mae_std = np.std(self.mae_list) if len(self.mae_list) > 1 else 0.0
        
        channel_rmse_array = np.array(self.channel_rmse_list)  # (batch_count, n_channels)
        channel_sre_array = np.array(self.channel_sre_list)    # (batch_count, n_channels)
        channel_ssim_array = np.array(self.channel_ssim_list) if len(self.channel_ssim_list) > 0 else np.zeros((self.count, len(channel_rmse_mean)))  # (batch_count, n_channels)
        channel_rmse_std = np.std(channel_rmse_array, axis=0) if len(self.channel_rmse_list) > 1 else np.zeros_like(channel_rmse_mean)
        channel_sre_std = np.std(channel_sre_array, axis=0) if len(self.channel_sre_list) > 1 else np.zeros_like(channel_sre_mean)
        channel_ssim_std = np.std(channel_ssim_array, axis=0) if len(self.channel_ssim_list) > 1 else np.zeros_like(channel_ssim_mean)
        
        result = {
            'rmse': rmse_mean,
            'sre': sre_mean,
            'mse': mse_mean,
            'mae': mae_mean,
            'channel_rmse': channel_rmse_mean,
            'channel_sre': channel_sre_mean,
            'rmse_std': rmse_std,
            'sre_std': sre_std,
            'mse_std': mse_std,
            'mae_std': mae_std,
            'channel_rmse_std': channel_rmse_std,
            'channel_sre_std': channel_sre_std,
            'total_samples': self.count,  # batch count
            'batch_count': self.count
        }
        
        # Add SSIM-related metrics (if available)
        if len(self.ssim_list) > 0:
            result['ssim'] = ssim_mean
            result['ssim_std'] = ssim_std
            result['channel_ssim'] = channel_ssim_mean
            result['channel_ssim_std'] = channel_ssim_std
        
        return result
