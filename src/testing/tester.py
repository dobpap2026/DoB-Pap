"""
Tester module
Implements model testing and result visualization
"""

import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2

from ..utils.metrics import MetricsTracker, calculate_metrics, metrics_to_string
from ..data.data_loader import create_test_loader


class Tester:
    """Tester class"""
    
    def __init__(self,
                 model,
                 test_loader,
                 device='cuda',
                 save_dir='./results',
                 channel_names=None,
                 scaler=None):
        """
        Initialize tester
        
        Args:
            model: Trained U-Net model
            test_loader: Test data loader
            device (str): Device
            save_dir (str): Directory for saving results
            channel_names (list): Channel names
            scaler: Concentration scaler for inverse scaling predictions
        """
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.save_dir = save_dir
        self.channel_names = channel_names or ['EY', 'H', 'LG', 'OG']
        self.scaler = scaler
        self.dynamic_range = '1'  # Fixed 1.0 as SSIM dynamic range
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'predictions'), exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'visualizations'), exist_ok=True)
        
        print(f"Tester initialized")
        print(f"Device: {device}")
        print(f"Test samples: {len(test_loader.dataset)}")
        print(f"Results save directory: {save_dir}")
    
    def load_model(self, checkpoint_path):
        """Load model checkpoint"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model file not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Store model info for report generation
        self._model_path = checkpoint_path
        if 'best_val_loss' in checkpoint:
            self._best_val_loss = checkpoint['best_val_loss']
        if 'best_epoch' in checkpoint:
            self._best_epoch = checkpoint['best_epoch'] + 1
        
        print(f"Model loaded successfully: {checkpoint_path}")
        if hasattr(self, '_best_val_loss'):
            print(f"Best validation loss: {self._best_val_loss:.6f}")
        if hasattr(self, '_best_epoch'):
            print(f"Best epoch: {self._best_epoch}")
    
    def test(self, save_predictions=True, save_visualizations=True):
        """
        Run testing
        Uses fixed DynamicRange=1.0 for SSIM calculation
        
        Args:
            save_predictions (bool): Whether to save prediction results
            save_visualizations (bool): Whether to save visualization results
        
        Returns:
            dict: Test results
        """
        print("Starting testing...")
        print("Using fixed DynamicRange=1.0 for SSIM calculation")
        
        self.model.eval()
        test_start_time = time.time()
        
        # Fixed 1.0 as dynamic range
        percentile_99 = None
        
        test_tracker = MetricsTracker(self.channel_names)
        
        all_predictions = []
        all_targets = []
        all_file_indices = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(self.test_loader, desc='Testing')):
                optical_density = batch['optical_density'].to(self.device)
                concentration = batch['concentration'].to(self.device)
                file_indices = batch['file_index']
                
                stain_matrix = batch.get('stain_matrix', None)
                if stain_matrix is not None:
                    stain_matrix = stain_matrix.to(self.device)
                
                # Forward pass (pass stain_matrix if model supports it)
                if hasattr(self.model, 'forward') and 'stain_matrix' in self.model.forward.__code__.co_varnames:
                    model_output = self.model(optical_density, stain_matrix=stain_matrix)
                else:
                    model_output = self.model(optical_density)
                
                # Handle different model output formats
                if isinstance(model_output, tuple):
                    # Autoencoder output: (reconstructed_od, concentration_features, concentration_flattened, stain_matrix)
                    predictions = model_output[1]  # Use stain concentration features
                else:
                    # U-Net output: predictions
                    predictions = model_output
                
                # If scaler was used, inverse scale predictions back to original scale
                if self.scaler is not None:
                    predictions_original = self._inverse_scale_predictions(predictions)
                    concentration_original = self._inverse_scale_predictions(concentration)
                    
                    # Update metrics with original scale data, passing 99th percentile
                    test_tracker.update(predictions_original, concentration_original, data_range_per_channel=percentile_99)
                    
                    predictions_to_save = predictions_original
                    targets_to_save = concentration_original
                else:
                    # No scaler, use data as-is
                    test_tracker.update(predictions, concentration, data_range_per_channel=percentile_99)
                    predictions_to_save = predictions
                    targets_to_save = concentration
                
                if save_predictions or save_visualizations:
                    all_predictions.append(predictions_to_save.cpu().numpy())
                    all_targets.append(targets_to_save.cpu().numpy())
                    all_file_indices.extend(file_indices)
        
        test_time = time.time() - test_start_time
        
        test_metrics = test_tracker.get_average_metrics()
        
        print(f"\nTesting complete! Time: {test_time:.2f}s")
        print("Test results:")
        print(metrics_to_string(test_metrics, self.channel_names))
        
        if all_predictions:
            all_predictions = np.concatenate(all_predictions, axis=0)
            all_targets = np.concatenate(all_targets, axis=0)
        
        if save_predictions and all_predictions is not None:
            self._save_predictions(all_predictions, all_targets, all_file_indices)
        
        if save_visualizations and all_predictions is not None:
            self._save_visualizations(all_predictions, all_targets, all_file_indices)
        
        self._save_test_report(test_metrics, test_time)
        
        return {
            'metrics': test_metrics,
            'test_time': test_time,
            'predictions': all_predictions,
            'targets': all_targets,
            'file_indices': all_file_indices
        }
    
    def _save_predictions(self, predictions, targets, file_indices):
        """Save prediction results"""
        print("Saving predictions...")
        
        pred_dir = os.path.join(self.save_dir, 'predictions')
        
        for i in range(len(predictions)):
            file_index = file_indices[i]
            
            pred_path = os.path.join(pred_dir, f'{file_index}_pred.npy')
            np.save(pred_path, predictions[i])
            
            target_path = os.path.join(pred_dir, f'{file_index}_target.npy')
            np.save(target_path, targets[i])
        
        print(f"Predictions saved to: {pred_dir}")
    
    def _save_visualizations(self, predictions, targets, file_indices, max_samples=10):
        """Save visualization results"""
        print("Generating visualizations...")
        
        vis_dir = os.path.join(self.save_dir, 'visualizations')
        
        # Limit number of visualization samples
        n_samples = min(len(predictions), max_samples)
        
        for i in range(n_samples):
            self._create_sample_visualization(
                predictions[i], targets[i], file_indices[i], vis_dir
            )
        
        self._create_overall_comparison(predictions[:n_samples], targets[:n_samples], vis_dir)
        
        print(f"Visualizations saved to: {vis_dir}")
    
    def _create_sample_visualization(self, prediction, target, file_index, save_dir):
        """Create visualization for a single sample"""
        n_channels = prediction.shape[0]
        
        fig, axes = plt.subplots(3, n_channels, figsize=(4*n_channels, 12))
        if n_channels == 1:
            axes = axes.reshape(3, 1)
        
        for c in range(n_channels):
            channel_name = self.channel_names[c] if c < len(self.channel_names) else f'Ch{c}'
            
            # Ground truth
            im1 = axes[0, c].imshow(target[c], cmap='viridis', vmin=0, vmax=1)
            axes[0, c].set_title(f'Ground Truth - {channel_name}')
            axes[0, c].axis('off')
            plt.colorbar(im1, ax=axes[0, c], fraction=0.046, pad=0.04)
            
            # Prediction
            im2 = axes[1, c].imshow(prediction[c], cmap='viridis', vmin=0, vmax=1)
            axes[1, c].set_title(f'Prediction - {channel_name}')
            axes[1, c].axis('off')
            plt.colorbar(im2, ax=axes[1, c], fraction=0.046, pad=0.04)
            
            # Difference map
            diff = np.abs(prediction[c] - target[c])
            im3 = axes[2, c].imshow(diff, cmap='hot', vmin=0, vmax=0.5)
            axes[2, c].set_title(f'Absolute Difference - {channel_name}')
            axes[2, c].axis('off')
            plt.colorbar(im3, ax=axes[2, c], fraction=0.046, pad=0.04)
        
        plt.suptitle(f'Sample: {file_index}', fontsize=16)
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, f'{file_index}_comparison.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _create_overall_comparison(self, predictions, targets, save_dir):
        """Create overall comparison plot"""
        n_samples = len(predictions)
        n_channels = predictions[0].shape[0]
        
        channel_stats = []
        for c in range(n_channels):
            pred_vals = [predictions[i][c].flatten() for i in range(n_samples)]
            target_vals = [targets[i][c].flatten() for i in range(n_samples)]
            
            pred_all = np.concatenate(pred_vals)
            target_all = np.concatenate(target_vals)
            
            channel_stats.append({
                'pred': pred_all,
                'target': target_all,
                'name': self.channel_names[c] if c < len(self.channel_names) else f'Ch{c}'
            })
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for c in range(min(n_channels, 4)):
            stats = channel_stats[c]
            
            # Scatter plot
            axes[c].scatter(stats['target'], stats['pred'], alpha=0.5, s=1)
            
            # Ideal line (y=x)
            min_val = min(stats['target'].min(), stats['pred'].min())
            max_val = max(stats['target'].max(), stats['pred'].max())
            axes[c].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
            
            axes[c].set_xlabel('Ground Truth')
            axes[c].set_ylabel('Prediction')
            axes[c].set_title(f'{stats["name"]} - Prediction vs Ground Truth')
            axes[c].grid(True, alpha=0.3)
            axes[c].set_aspect('equal')
        
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, 'overall_comparison.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for c in range(min(n_channels, 4)):
            stats = channel_stats[c]
            
            axes[c].hist(stats['target'], bins=50, alpha=0.7, label='Ground Truth', density=True)
            axes[c].hist(stats['pred'], bins=50, alpha=0.7, label='Prediction', density=True)
            axes[c].set_xlabel('Concentration')
            axes[c].set_ylabel('Density')
            axes[c].set_title(f'{stats["name"]} - Distribution Comparison')
            axes[c].legend()
            axes[c].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        hist_save_path = os.path.join(save_dir, 'distribution_comparison.png')
        plt.savefig(hist_save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _save_test_report(self, test_metrics, test_time):
        """Save test report"""
        report_path = os.path.join(self.save_dir, 'test_report.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Model Test Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Test time: {test_time:.2f}s\n")
            f.write(f"Test samples: {len(self.test_loader.dataset)}\n")
            
            # Display computation method info
            if 'total_samples' in test_metrics:
                f.write(f"Total samples: {test_metrics['total_samples']}\n")
                f.write(f"Batch count: {test_metrics['batch_count']}\n")
            f.write("\n")
            
            # SSIM computation parameters
            f.write("SSIM computation parameters:\n")
            f.write("-" * 30 + "\n")
            f.write("DynamicRange: fixed value 1.0 (all channels)\n")
            f.write("\n")
            
            f.write("Test metrics:\n")
            f.write("-" * 20 + "\n")
            f.write(metrics_to_string(test_metrics, self.channel_names))
            f.write("\n\n")
            
            f.write("Per-channel detailed metrics:\n")
            f.write("-" * 30 + "\n")
            has_std = 'channel_rmse_std' in test_metrics
            for i, channel_name in enumerate(self.channel_names):
                if i < len(test_metrics['channel_rmse']):
                    f.write(f"{channel_name}:\n")
                    if has_std and i < len(test_metrics.get('channel_rmse_std', [])):
                        f.write(f"  RMSE: {test_metrics['channel_rmse'][i]:.6f} ± {test_metrics['channel_rmse_std'][i]:.6f}\n")
                        f.write(f"  SRE:  {test_metrics['channel_sre'][i]:.2f} ± {test_metrics['channel_sre_std'][i]:.2f} dB\n")
                        if 'channel_ssim' in test_metrics and i < len(test_metrics['channel_ssim']):
                            channel_ssim_std = test_metrics.get('channel_ssim_std', [])
                            if len(channel_ssim_std) > i:
                                f.write(f"  SSIM: {test_metrics['channel_ssim'][i]:.6f} ± {channel_ssim_std[i]:.6f}\n")
                            else:
                                f.write(f"  SSIM: {test_metrics['channel_ssim'][i]:.6f}\n")
                    else:
                        f.write(f"  RMSE: {test_metrics['channel_rmse'][i]:.6f}\n")
                        f.write(f"  SRE:  {test_metrics['channel_sre'][i]:.2f} dB\n")
                        if 'channel_ssim' in test_metrics and i < len(test_metrics['channel_ssim']):
                            f.write(f"  SSIM: {test_metrics['channel_ssim'][i]:.6f}\n")
                    f.write("\n")
            
            # Model information section
            f.write("Model information:\n")
            f.write("-" * 20 + "\n")
            
            # Detect model type
            model_type = "Unknown"
            if hasattr(self.model, '__class__'):
                model_type = self.model.__class__.__name__
            f.write(f"Model type: {model_type}\n")
            
            if hasattr(self.model, 'get_model_info'):
                model_info = self.model.get_model_info()
                if 'total_parameters' in model_info:
                    f.write(f"Total parameters: {model_info['total_parameters']:,}\n")
            
            if hasattr(self, '_model_path'):
                f.write(f"Model path: {self._model_path}\n")
            if hasattr(self, '_best_val_loss'):
                f.write(f"Best validation loss: {self._best_val_loss:.6f}\n")
            if hasattr(self, '_best_epoch'):
                f.write(f"Best epoch: {self._best_epoch}\n")
            
            # Test data information
            f.write(f"\nTest data information:\n")
            f.write("-" * 20 + "\n")
            if hasattr(self.test_loader.dataset, 'data_dir'):
                f.write(f"Test data directory: {self.test_loader.dataset.data_dir}\n")
            
            if len(self.test_loader.dataset) > 0:
                sample_info = self.test_loader.dataset.get_sample_info(0)
                if sample_info and 'error' not in sample_info:
                    f.write(f"Optical density range: [{sample_info['od_range'][0]:.3f}, {sample_info['od_range'][1]:.3f}]\n")
                    f.write(f"Concentration range: [{sample_info['conc_range'][0]:.3f}, {sample_info['conc_range'][1]:.3f}]\n")
                    f.write(f"Sample data shapes:\n")
                    f.write(f"  Optical density: {sample_info['od_shape']}\n")
                    f.write(f"  Concentration: {sample_info['conc_shape']}\n")
            
            # Notes
            f.write(f"\nNotes:\n")
            f.write("-" * 20 + "\n")
            f.write("1. Batch averaging: metric values are averaged across batches\n")
            f.write("2. RMSE: computed per batch then averaged across all batches\n")
            f.write("3. SRE: computed per batch then averaged across all batches\n")
            f.write("4. SSIM: computed per patch then averaged across all patches\n")
        
        print(f"Test report saved to: {report_path}")
    
    def _inverse_scale_predictions(self, predictions):
        """
        Inverse scale predictions back to original scale
        
        Args:
            predictions (torch.Tensor): Scaled predictions (B, C, H, W)
        
        Returns:
            torch.Tensor: Original scale predictions
        """
        import numpy as np
        
        batch_size, n_channels, height, width = predictions.shape
        predictions_np = predictions.detach().cpu().numpy()
        
        predictions_original = torch.zeros_like(predictions)
        
        for b in range(batch_size):
            # Inverse scale each sample
            pred_sample = predictions_np[b].transpose(1, 2, 0)  # (H, W, C)
            pred_unscaled_sample = self.scaler.inverse_scale_concentrations(pred_sample)
            pred_unscaled_tensor = torch.from_numpy(pred_unscaled_sample.transpose(2, 0, 1)).to(predictions.device)  # (C, H, W)
            predictions_original[b] = pred_unscaled_tensor
        
        return predictions_original
