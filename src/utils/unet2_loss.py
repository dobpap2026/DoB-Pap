"""
UNet2 Loss Functions
Reconstruction loss and concentration loss
"""

import torch
import torch.nn as nn
import numpy as np


class UNet2Loss(nn.Module):
    """
    Unified UNet2 loss function combining reconstruction loss and concentration prediction loss.
    
    Note: Loss is computed in scaled space (for gradient backpropagation).
    To display losses in original scale, use the compute_display_losses method.
    """
    
    def __init__(self, 
                 reconstruction_weight=1.0, 
                 concentration_weight=0.1,
                 reduction='mean',
                 scaler=None):
        """
        Initialize loss function
        
        Args:
            reconstruction_weight (float): Reconstruction loss weight
            concentration_weight (float): Concentration loss weight
            reduction (str): Loss reduction mode ('mean', 'sum', 'none')
            scaler: Concentration scaler for inverse-scaling during display (no effect on backpropagation)
        """
        super(UNet2Loss, self).__init__()
        
        self.reconstruction_weight = reconstruction_weight
        self.concentration_weight = concentration_weight
        self.reduction = reduction
        self.scaler = scaler
        
        self.mse_loss = nn.MSELoss(reduction=reduction)
        
        print(f"UNet2Loss initialized:")
        print(f"  Reconstruction weight: {reconstruction_weight}")
        print(f"  Concentration weight: {concentration_weight}")
        print(f"  Loss type: MSE")
        print(f"  Reduction: {reduction}")
        if scaler is not None:
            print(f"  Scaler: configured (for display losses only, no effect on backpropagation)")
    
    def forward(self, model_outputs, targets):
        """
        Compute total loss (in scaled space)
        
        Args:
            model_outputs (tuple): Model outputs
                - reconstructed_od: (B, 3, H, W) reconstructed optical density
                - concentration_features: (B, 4, H, W) stain concentration features (scaled)
                - concentration_flattened: (B, 4, H*W) flattened stain concentrations (scaled)
                - stain_matrix: (B, 3, 4) GT stain matrix (batch dimension)
            targets (dict): Target data
                - 'optical_density': (B, 3, H, W) ground-truth optical density
                - 'concentration': (B, 4, H, W) ground-truth concentration (scaled)
        
        Returns:
            dict: Dictionary of losses (computed in scaled space)
        """
        if len(model_outputs) == 4:
            _, concentration_features, concentration_flattened, stain_matrix = model_outputs
        else:
            concentration_features, concentration_flattened, stain_matrix = model_outputs
        
        target_od = targets['optical_density']
        target_concentration = targets.get('concentration', None)
        batch_size, n_stains, height, width = concentration_features.shape
        
        
        if self.scaler is not None:
            scaling_factors = torch.from_numpy(self.scaler.scaling_factors).float().to(stain_matrix.device)
            scaling_factors = scaling_factors.view(1, 1, n_stains)
            stain_matrix_scaled = stain_matrix * scaling_factors
        else:
            stain_matrix_scaled = stain_matrix
        
        reconstructed_od_flat = torch.bmm(stain_matrix_scaled, concentration_flattened)
        reconstructed_od = reconstructed_od_flat.view(batch_size, 3, height, width)
        
        reconstruction_loss = self.mse_loss(reconstructed_od, target_od)
            
        if target_concentration is not None and self.concentration_weight > 0:
            concentration_loss = self.mse_loss(concentration_features, target_concentration)
        else:
            concentration_loss = torch.tensor(0.0, device=target_od.device)
        
        total_loss = (self.reconstruction_weight * reconstruction_loss + 
                     self.concentration_weight * concentration_loss)
        
        loss_dict = {
            'total_loss': total_loss,
            'reconstruction_loss': reconstruction_loss,
            'concentration_loss': concentration_loss,
            'reconstruction_weight': self.reconstruction_weight,
            'concentration_weight': self.concentration_weight
        }
        
        return loss_dict
    
    def compute_display_losses(self, model_outputs, targets):
        """
        Compute display losses (in original scale)
        
        Only returns values different from forward() when a concentration scaler is used.
        These losses are not used for backpropagation, only for monitoring true errors during training.
        """
        if self.scaler is None:
            return self.forward(model_outputs, targets)
        
        with torch.no_grad():
            if len(model_outputs) == 4:
                _, concentration_features, concentration_flattened, stain_matrix = model_outputs
            else:
                concentration_features, concentration_flattened, stain_matrix = model_outputs
            
            target_od = targets['optical_density']
            target_concentration = targets.get('concentration', None)
            batch_size, n_stains, height, width = concentration_features.shape
            
            
            concentration_features_np = concentration_features.cpu().numpy()
            concentration_unscaled = np.zeros_like(concentration_features_np)
            
            for b in range(batch_size):
                conc_sample = concentration_features_np[b].transpose(1, 2, 0)
                conc_unscaled_sample = self.scaler.inverse_scale_concentrations(conc_sample)
                concentration_unscaled[b] = conc_unscaled_sample.transpose(2, 0, 1)
            
            concentration_unscaled = torch.from_numpy(concentration_unscaled).to(concentration_features.device)
            
            
            concentration_unscaled_flat = concentration_unscaled.view(batch_size, n_stains, height * width)
            reconstructed_od_corrected_flat = torch.bmm(stain_matrix, concentration_unscaled_flat)
            reconstructed_od_corrected = reconstructed_od_corrected_flat.view(batch_size, 3, height, width)
            
            reconstruction_loss = self.mse_loss(reconstructed_od_corrected, target_od)
            
            
            if target_concentration is not None and self.concentration_weight > 0:
                target_concentration_np = target_concentration.cpu().numpy()
                target_concentration_unscaled = np.zeros_like(target_concentration_np)
                for b in range(batch_size):
                    target_sample = target_concentration_np[b].transpose(1, 2, 0)
                    target_unscaled_sample = self.scaler.inverse_scale_concentrations(target_sample)
                    target_concentration_unscaled[b] = target_unscaled_sample.transpose(2, 0, 1)
                target_concentration_unscaled = torch.from_numpy(target_concentration_unscaled).to(target_concentration.device)
                concentration_loss = self.mse_loss(concentration_unscaled, target_concentration_unscaled)
            else:
                concentration_loss = torch.tensor(0.0, device=target_od.device)
            
            total_loss = (self.reconstruction_weight * reconstruction_loss + 
                         self.concentration_weight * concentration_loss)
            
            loss_dict = {
                'total_loss': total_loss,
                'reconstruction_loss': reconstruction_loss,
                'concentration_loss': concentration_loss,
                'reconstruction_weight': self.reconstruction_weight,
                'concentration_weight': self.concentration_weight
            }
            
            return loss_dict
    
    def update_weights(self, reconstruction_weight=None, concentration_weight=None):
        """Update loss weights"""
        if reconstruction_weight is not None:
            self.reconstruction_weight = reconstruction_weight
        if concentration_weight is not None:
            self.concentration_weight = concentration_weight


def get_unet2_loss(loss_type='basic', scaler=None, **kwargs):
    """
    Get UNet2 loss function
    
    Args:
        loss_type (str): Loss type ('basic', 'with_constraints')
        scaler: Concentration scaler for computing original-scale losses during display (no effect on backpropagation)
        **kwargs: Loss function arguments
    
    Returns:
        nn.Module: Loss function
    """
    kwargs['scaler'] = scaler
    
    if loss_type in ['basic', 'with_constraints']:
        return UNet2Loss(**kwargs)
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")
