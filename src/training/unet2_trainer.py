"""
UNet2 Trainer Module
Specialized for training MultiplexAutoencoder model
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm

from ..utils.metrics import MetricsTracker
from ..utils.unet2_loss import get_unet2_loss


class UNet2Trainer:
    """UNet2 Trainer class"""
    
    def __init__(self,
                 model,
                 train_loader,
                 val_loader,
                 loss_type='basic',
                 reconstruction_weight=1.0,
                 concentration_weight=0.1,
                 learning_rate=1e-4,
                 weight_decay=1e-5,
                 optimizer_type='adam',
                 scheduler_patience=10,
                 scheduler_factor=0.5,
                 min_lr=1e-7,
                 device='cuda',
                 save_dir='./models/saved_models',
                 model_name='unet2_stain',
                 scaler=None,
                 train_eval=True,
                 fixed_stain_matrix=None,
                 use_multi_gpu=False,
                 gpu_ids=None,
                 best_epoch_metric='val_total_loss',
                 **loss_kwargs):
        """
        Initialize UNet2 Trainer
        
        Args:
            model: MultiplexAutoencoder model
            train_loader: Training data loader
            val_loader: Validation data loader
            loss_type (str): Loss function type
            reconstruction_weight (float): Reconstruction loss weight
            concentration_weight (float): Concentration loss weight
            learning_rate (float): Learning rate
            weight_decay (float): Weight decay
            optimizer_type (str): Optimizer type ('adam', 'adamw')
            scheduler_patience (int): Learning rate scheduler patience
            scheduler_factor (float): Learning rate scheduler decay factor
            min_lr (float): Minimum learning rate
            device (str): Device
            save_dir (str): Model save directory
            model_name (str): Model name
            scaler: Concentration scaler
            train_eval (bool): Whether to evaluate training set in eval mode
            fixed_stain_matrix (torch.Tensor): Fixed stain matrix
            use_multi_gpu (bool): Whether to use multi-GPU training
            gpu_ids (list): List of GPU IDs to use
            best_epoch_metric (str): Best model selection metric
            **loss_kwargs: Additional loss function parameters
        """
        self.use_multi_gpu = use_multi_gpu
        self.gpu_ids = gpu_ids
        
        # Multi-GPU setup
        if use_multi_gpu and gpu_ids is not None and len(gpu_ids) > 1:
            self.device = f'cuda:{gpu_ids[0]}'
            model = model.to(self.device)
            print(f"   Using DataParallel to train on {len(gpu_ids)} GPUs: {gpu_ids}")
            print(f"   Primary device: cuda:{gpu_ids[0]}")
            model = nn.DataParallel(model, device_ids=gpu_ids)
            self.is_data_parallel = True
        else:
            self.device = device
            model = model.to(device)
            self.is_data_parallel = False
            if use_multi_gpu and gpu_ids is not None and len(gpu_ids) == 1:
                print(f"   Only 1 GPU specified ({gpu_ids[0]}), using single-GPU mode")
            
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.save_dir = save_dir
        self.model_name = model_name
        self.scaler = scaler
        self.train_eval = train_eval
        
        # Fixed stain matrix
        if fixed_stain_matrix is not None:
            self.fixed_stain_matrix = fixed_stain_matrix.to(device)
        else:
            self.fixed_stain_matrix = None
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Loss function
        self.criterion = get_unet2_loss(
            loss_type=loss_type,
            reconstruction_weight=reconstruction_weight,
            concentration_weight=concentration_weight,
            scaler=scaler,
            **loss_kwargs
        )
        
        # Optimizer
        optimizer_type_lower = optimizer_type.lower()
        if optimizer_type_lower == 'adam':
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_type_lower == 'adamw':
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}. Supported types: adam, adamw")
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=scheduler_factor,
            patience=scheduler_patience,
            verbose=True,
            min_lr=min_lr
        )
        
        # Training history
        self.history = {
            'train_total_loss': [],
            'val_total_loss': [],
            'train_reconstruction_loss': [],
            'val_reconstruction_loss': [],
            'train_concentration_loss': [],
            'val_concentration_loss': [],
            'train_rmse': [],
            'val_rmse': [],
            'train_sre': [],
            'val_sre': [],
            'learning_rates': []
        }
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_val_reconstruction_loss = float('inf')
        self.best_val_rmse = float('inf')
        self.best_val_sre = float('-inf')
        self.best_epoch = 0
        self.best_epoch_metric = best_epoch_metric
        
        # Validate whether metric is valid
        valid_metrics = ['val_total_loss', 'val_reconstruction_loss', 'val_rmse', 'val_sre']
        if self.best_epoch_metric not in valid_metrics:
            print(f"Warning: Invalid best_epoch_metric '{self.best_epoch_metric}', using default 'val_total_loss'")
            self.best_epoch_metric = 'val_total_loss'
        
        print(f"UNet2 Trainer initialization complete")
        print(f"Device: {device}")
        print(f"Optimizer: {optimizer_type_lower.upper()}")
        print(f"Loss function type: {loss_type}")
        print(f"Reconstruction loss weight: {reconstruction_weight}")
        print(f"Concentration loss weight: {concentration_weight}")
        print(f"Learning rate: {learning_rate}")
        print(f"Scheduler patience: {scheduler_patience}")
        print(f"Best model selection metric: {self.best_epoch_metric}")
        print(f"Training set evaluation mode: {'Eval mode' if train_eval else 'Train mode (faster)'}")
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
    
    def _is_better_model(self, val_results):
        """Determine whether this is a better model based on the configured metric"""
        if self.best_epoch_metric == 'val_total_loss':
            return val_results['total_loss'] < self.best_val_loss
        elif self.best_epoch_metric == 'val_reconstruction_loss':
            return val_results['reconstruction_loss'] < self.best_val_reconstruction_loss
        elif self.best_epoch_metric == 'val_rmse':
            return val_results['metrics']['rmse'] < self.best_val_rmse
        elif self.best_epoch_metric == 'val_sre':
            return val_results['metrics']['sre'] > self.best_val_sre
        else:
            return val_results['total_loss'] < self.best_val_loss
    
    def _inverse_scale_concentration(self, concentration):
        """Inverse-scale concentration tensor back to original scale"""
        if self.scaler is None:
            return concentration
        
        batch_size, n_channels, height, width = concentration.shape
        concentration_np = concentration.detach().cpu().numpy()
        concentration_unscaled = np.zeros_like(concentration_np)
        
        for b in range(batch_size):
            sample = concentration_np[b].transpose(1, 2, 0)
            sample_unscaled = self.scaler.inverse_scale_concentrations(sample)
            concentration_unscaled[b] = sample_unscaled.transpose(2, 0, 1)
        
        return torch.from_numpy(concentration_unscaled).to(concentration.device)
    
    def _get_stain_matrix(self, batch, batch_size):
        """Get stain matrix (fixed or per-patch)"""
        if self.fixed_stain_matrix is not None:
            return self.fixed_stain_matrix.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            stain_matrix = batch.get('stain_matrix', None)
            if stain_matrix is not None:
                return stain_matrix.to(self.device)
            return None
    
    def _build_targets(self, batch, optical_density):
        """Build targets dict; concentration is optional (absent when use_concentration=False)."""
        targets = {'optical_density': optical_density}
        if 'concentration' in batch:
            targets['concentration'] = batch['concentration'].to(self.device)
        return targets

    def train_epoch(self):
        """Train one epoch"""
        self.model.train()
        
        # Ensure frozen BatchNorm layers remain in eval mode
        for module in self.model.modules():
            if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
        
        pbar = tqdm(self.train_loader, desc='Training')
        
        has_concentration = 'concentration' in next(iter(self.train_loader))
        train_tracker = None if (self.train_eval or not has_concentration) else MetricsTracker()
        running_total_loss = 0.0
        running_reconstruction_loss = 0.0
        running_concentration_loss = 0.0
        
        for batch in pbar:
            optical_density = batch['optical_density'].to(self.device)
            stain_matrix = self._get_stain_matrix(batch, optical_density.size(0))
            targets = self._build_targets(batch, optical_density)
            
            model_outputs = self.model(optical_density, stain_matrix=stain_matrix)
            
            loss_dict = self.criterion(model_outputs, targets)
            total_loss = loss_dict['total_loss']
            
            if not self.train_eval:
                display_loss_dict = self.criterion.compute_display_losses(model_outputs, targets)
                running_total_loss += display_loss_dict['total_loss'].item()
                running_reconstruction_loss += display_loss_dict['reconstruction_loss'].item()
                running_concentration_loss += display_loss_dict['concentration_loss'].item()
                
                if has_concentration and train_tracker is not None:
                    concentration_features = model_outputs[1] if len(model_outputs) == 4 else model_outputs[0]
                    concentration_features_unscaled = self._inverse_scale_concentration(concentration_features)
                    concentration_unscaled = self._inverse_scale_concentration(targets['concentration'])
                    train_tracker.update(concentration_features_unscaled, concentration_unscaled)
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.optimizer.zero_grad()
            
            pbar.set_postfix({'Loss': f'{total_loss.item():.6f}'})
        
        if self.train_eval:
            self.model.eval()
            train_tracker = MetricsTracker() if has_concentration else None
            running_total_loss = 0.0
            running_reconstruction_loss = 0.0
            running_concentration_loss = 0.0
            
            with torch.no_grad():
                pbar_eval = tqdm(self.train_loader, desc='Evaluating train set (Eval mode)')
                for batch in pbar_eval:
                    optical_density = batch['optical_density'].to(self.device)
                    stain_matrix = self._get_stain_matrix(batch, optical_density.size(0))
                    targets = self._build_targets(batch, optical_density)
                    
                    model_outputs = self.model(optical_density, stain_matrix=stain_matrix)
                    
                    loss_dict = self.criterion.compute_display_losses(model_outputs, targets)
                    running_total_loss += loss_dict['total_loss'].item()
                    running_reconstruction_loss += loss_dict['reconstruction_loss'].item()
                    running_concentration_loss += loss_dict['concentration_loss'].item()
                    
                    if has_concentration and train_tracker is not None:
                        concentration_features = model_outputs[1] if len(model_outputs) == 4 else model_outputs[0]
                        concentration_features_unscaled = self._inverse_scale_concentration(concentration_features)
                        concentration_unscaled = self._inverse_scale_concentration(targets['concentration'])
                        train_tracker.update(concentration_features_unscaled, concentration_unscaled)
        
        avg_total_loss = running_total_loss / len(self.train_loader)
        avg_reconstruction_loss = running_reconstruction_loss / len(self.train_loader)
        avg_concentration_loss = running_concentration_loss / len(self.train_loader)
        train_metrics = train_tracker.get_average_metrics() if train_tracker is not None else {'rmse': 0.0, 'sre': 0.0}
        
        result = {
            'total_loss': avg_total_loss,
            'reconstruction_loss': avg_reconstruction_loss,
            'concentration_loss': avg_concentration_loss,
            'has_concentration': has_concentration,
            'metrics': train_metrics
        }
        
        return result
    
    def validate_epoch(self):
        """Validate one epoch"""
        self.model.eval()
        
        has_concentration = 'concentration' in next(iter(self.val_loader))
        val_tracker = MetricsTracker() if has_concentration else None
        running_total_loss = 0.0
        running_reconstruction_loss = 0.0
        running_concentration_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validating'):
                optical_density = batch['optical_density'].to(self.device)
                stain_matrix = self._get_stain_matrix(batch, optical_density.size(0))
                targets = self._build_targets(batch, optical_density)
                
                model_outputs = self.model(optical_density, stain_matrix=stain_matrix)
                
                loss_dict = self.criterion.compute_display_losses(model_outputs, targets)
                running_total_loss += loss_dict['total_loss'].item()
                running_reconstruction_loss += loss_dict['reconstruction_loss'].item()
                running_concentration_loss += loss_dict['concentration_loss'].item()
                
                if has_concentration and val_tracker is not None:
                    concentration_features = model_outputs[1] if len(model_outputs) == 4 else model_outputs[0]
                    concentration_features_unscaled = self._inverse_scale_concentration(concentration_features)
                    concentration_unscaled = self._inverse_scale_concentration(targets['concentration'])
                    val_tracker.update(concentration_features_unscaled, concentration_unscaled)
        
        avg_total_loss = running_total_loss / len(self.val_loader)
        avg_reconstruction_loss = running_reconstruction_loss / len(self.val_loader)
        avg_concentration_loss = running_concentration_loss / len(self.val_loader)
        val_metrics = val_tracker.get_average_metrics() if val_tracker is not None else {'rmse': 0.0, 'sre': 0.0}
        
        result = {
            'total_loss': avg_total_loss,
            'reconstruction_loss': avg_reconstruction_loss,
            'concentration_loss': avg_concentration_loss,
            'has_concentration': has_concentration,
            'metrics': val_metrics
        }
        
        return result
    
    def save_model(self, epoch, is_best=False, suffix=''):
        """Save model"""
        if self.is_data_parallel:
            model_state_dict = self.model.module.state_dict()
        else:
            model_state_dict = self.model.state_dict()
            
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_state_dict,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_reconstruction_loss': self.best_val_reconstruction_loss,
            'best_val_rmse': self.best_val_rmse,
            'best_val_sre': self.best_val_sre,
            'best_epoch': self.best_epoch,
            'best_epoch_metric': self.best_epoch_metric,
            'history': self.history
        }
        
        # Save scaler info
        if self.scaler is not None:
            scaler_info = {
                'means': self.scaler.means,
                'stds': self.scaler.stds,
                'scaling_factors': self.scaler.scaling_factors,
                'channel_names': self.scaler.channel_names,
                'is_fitted': self.scaler.is_fitted
            }
            checkpoint['scaler'] = scaler_info
            print(f"Saving scaler info with scaling factors: {self.scaler.scaling_factors}")
        else:
            checkpoint['scaler'] = None
        
        if is_best:
            best_filename = f'{self.model_name}_best.pth'
            best_filepath = os.path.join(self.save_dir, best_filename)
            torch.save(checkpoint, best_filepath)
            print(f'Saved best model: {best_filepath}')
            return best_filepath
        
        if suffix:
            filename = f'{self.model_name}_{suffix}_epoch_{epoch:03d}.pth'
        else:
            filename = f'{self.model_name}_epoch_{epoch:03d}.pth'
        
        filepath = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, filepath)
        
        return filepath
    
    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.best_val_reconstruction_loss = checkpoint.get('best_val_reconstruction_loss', float('inf'))
        self.best_val_rmse = checkpoint.get('best_val_rmse', float('inf'))
        self.best_val_sre = checkpoint.get('best_val_sre', float('-inf'))
        self.best_epoch = checkpoint.get('best_epoch', 0)
        
        if 'best_epoch_metric' in checkpoint:
            loaded_metric = checkpoint['best_epoch_metric']
            if loaded_metric != self.best_epoch_metric:
                print(f"Note: Checkpoint used metric '{loaded_metric}', current config uses '{self.best_epoch_metric}'")
                print(f"   Will continue using the current configured metric: '{self.best_epoch_metric}'")
        
        self.history = checkpoint.get('history', {
            'train_total_loss': [], 'val_total_loss': [],
            'train_reconstruction_loss': [], 'val_reconstruction_loss': [],
            'train_concentration_loss': [], 'val_concentration_loss': [],
            'train_rmse': [], 'val_rmse': [], 'train_sre': [], 'val_sre': [],
            'learning_rates': []
        })
        
        # Load scaler info
        if 'scaler' in checkpoint and checkpoint['scaler'] is not None:
            from ..utils.concentration_scaling import ConcentrationScaler
            scaler_info = checkpoint['scaler']
            
            self.scaler = ConcentrationScaler(channel_names=scaler_info['channel_names'])
            self.scaler.means = scaler_info['means']
            self.scaler.stds = scaler_info['stds']
            self.scaler.scaling_factors = scaler_info['scaling_factors']
            self.scaler.is_fitted = scaler_info['is_fitted']
            
            print(f"Loaded scaler info with scaling factors: {self.scaler.scaling_factors}")
        else:
            print("No scaler information found in checkpoint")
        
        start_epoch = checkpoint['epoch'] + 1
        print(f'Resuming training from epoch {start_epoch}, best validation loss: {self.best_val_loss:.6f}')
        
        return start_epoch
    
    def train(self, 
              num_epochs, 
              early_stopping_patience,
              save_every,
              resume_from=None):
        """Train model"""
        start_epoch = 0
        
        if resume_from:
            start_epoch = self.load_checkpoint(resume_from)
        
        print(f"Starting UNet2 training for {num_epochs} epochs")
        
        patience_counter = 0
        
        for epoch in range(start_epoch, num_epochs):
            print(f'\nEpoch {epoch+1}/{num_epochs}')
            print('-' * 50)
            
            epoch_start_time = time.time()
            
            train_results = self.train_epoch()
            val_results = self.validate_epoch()
            
            self.scheduler.step(val_results['total_loss'])
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record history
            self.history['train_total_loss'].append(train_results['total_loss'])
            self.history['val_total_loss'].append(val_results['total_loss'])
            self.history['train_reconstruction_loss'].append(train_results['reconstruction_loss'])
            self.history['val_reconstruction_loss'].append(val_results['reconstruction_loss'])
            self.history['train_concentration_loss'].append(train_results['concentration_loss'])
            self.history['val_concentration_loss'].append(val_results['concentration_loss'])
            
            self.history['train_rmse'].append(train_results['metrics']['rmse'])
            self.history['val_rmse'].append(val_results['metrics']['rmse'])
            self.history['train_sre'].append(train_results['metrics']['sre'])
            self.history['val_sre'].append(val_results['metrics']['sre'])
            self.history['learning_rates'].append(current_lr)
            
            # Check if this is the best model
            is_best = self._is_better_model(val_results)
            if is_best:
                self.best_val_loss = val_results['total_loss']
                self.best_val_reconstruction_loss = val_results['reconstruction_loss']
                self.best_val_rmse = val_results['metrics']['rmse']
                self.best_val_sre = val_results['metrics']['sre']
                self.best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Print results
            epoch_time = time.time() - epoch_start_time
            print(f'Time: {epoch_time:.1f}s, Learning rate: {current_lr:.2e}')
            
            loss_scale_note = " (original scale)" if self.scaler is not None else ""
            has_concentration = train_results.get('has_concentration', True)
            
            print(f'Train - Total loss: {train_results["total_loss"]:.6f}, '
                  f'Reconstruction: {train_results["reconstruction_loss"]:.6f}')
            print(f'Val - Total loss: {val_results["total_loss"]:.6f}, '
                  f'Reconstruction: {val_results["reconstruction_loss"]:.6f}')
            
            if has_concentration:
                print(f'Train - Concentration: {train_results["concentration_loss"]:.6f}, '
                      f'RMSE: {train_results["metrics"]["rmse"]:.6f}, '
                      f'SRE: {train_results["metrics"]["sre"]:.2f}dB{loss_scale_note}')
                print(f'Val - Concentration: {val_results["concentration_loss"]:.6f}, '
                      f'RMSE: {val_results["metrics"]["rmse"]:.6f}, '
                      f'SRE: {val_results["metrics"]["sre"]:.2f}dB{loss_scale_note}')
            
            if is_best:
                print('New best model!')
            
            # Save model
            if is_best:
                self.save_model(epoch, is_best=True)
            elif (epoch + 1) % save_every == 0:
                self.save_model(epoch, is_best=False)
            
            # Early stopping check
            if patience_counter >= early_stopping_patience:
                print(f'\nEarly stopping triggered! No improvement for {early_stopping_patience} epochs')
                break
        
        print(f'\nTraining complete!')
        print(f'Best epoch: {self.best_epoch+1}')
        print(f'Best model selection metric: {self.best_epoch_metric}')
        
        print(f'\nBest metrics (epoch {self.best_epoch+1}):')
        print(f'  Val total loss: {self.best_val_loss:.6f}')
        print(f'  Val reconstruction loss: {self.best_val_reconstruction_loss:.6f}')
        if self.best_val_rmse < float('inf'):
            print(f'  Val RMSE: {self.best_val_rmse:.6f}')
        if self.best_val_sre > float('-inf'):
            print(f'  Val SRE: {self.best_val_sre:.2f}dB')
        
        self.save_model(epoch, suffix='final')
        
        return self.history

    def save_training_summary(self, config, save_path):
        """
        Save a human-readable training summary to a text file.

        Args:
            config (dict): Full config dict (as returned by ConfigParser.get_all_config()).
            save_path (str): Destination file path.
        """
        import json

        lines = []
        lines.append("=" * 60)
        lines.append("UNet2 Fine-tune Training Summary")
        lines.append("=" * 60)

        # --- Config snapshot ---
        lines.append("\n[Configuration]")
        for section, values in config.items():
            if isinstance(values, dict):
                for k, v in values.items():
                    lines.append(f"  {section}.{k} = {v}")
            else:
                lines.append(f"  {section} = {values}")

        # --- Best model metrics ---
        lines.append("\n[Best Model]")
        lines.append(f"  Best epoch          : {self.best_epoch + 1}")
        lines.append(f"  Selection metric    : {self.best_epoch_metric}")
        lines.append(f"  Val total loss      : {self.best_val_loss:.6f}")
        lines.append(f"  Val reconstruction  : {self.best_val_reconstruction_loss:.6f}")
        if self.best_val_rmse < float('inf'):
            lines.append(f"  Val RMSE            : {self.best_val_rmse:.6f}")
        if self.best_val_sre > float('-inf'):
            lines.append(f"  Val SRE             : {self.best_val_sre:.2f} dB")

        # --- Training history (last epoch) ---
        lines.append("\n[Final Epoch Metrics]")
        if self.history.get('train_total_loss'):
            lines.append(f"  Train total loss    : {self.history['train_total_loss'][-1]:.6f}")
            lines.append(f"  Val total loss      : {self.history['val_total_loss'][-1]:.6f}")
            lines.append(f"  Train reconstruction: {self.history['train_reconstruction_loss'][-1]:.6f}")
            lines.append(f"  Val reconstruction  : {self.history['val_reconstruction_loss'][-1]:.6f}")
            lines.append(f"  Learning rate       : {self.history['learning_rates'][-1]:.2e}")
            lines.append(f"  Total epochs run    : {len(self.history['train_total_loss'])}")

        lines.append("\n" + "=" * 60)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        print(f"Training summary saved to: {save_path}")
