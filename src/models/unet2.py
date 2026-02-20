"""
U-Net2 model for predicting stain concentrations from optical density images.
Input: 256x256x3 optical density data
Output: 256x256x4 stain concentration predictions (EY, H, LG, OG), non-negative values
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class Conv2dWithReflectionPad(nn.Module):
    """
    Convolution layer with reflection padding
    Uses reflection padding instead of zero padding to better preserve boundary information
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super(Conv2dWithReflectionPad, self).__init__()
        self.padding = padding
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=bias)
    
    def forward(self, x):
        if self.padding > 0:
            # Reflection padding on all sides
            x = F.pad(x, (self.padding, self.padding, self.padding, self.padding), mode='reflect')
        return self.conv(x)


class DoubleConv(nn.Module):
    """Double convolution block: Conv2d with reflection padding -> BatchNorm -> ReLU -> Dropout -> Conv2d -> BatchNorm -> ReLU -> Dropout"""
    
    def __init__(self, in_channels, out_channels, mid_channels=None, dropout_p=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            Conv2dWithReflectionPad(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p),
            Conv2dWithReflectionPad(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downsampling: MaxPool2d -> DoubleConv"""

    def __init__(self, in_channels, out_channels, dropout_p=None):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout_p=dropout_p)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsampling: ConvTranspose2d -> concat -> DoubleConv"""

    def __init__(self, in_channels, out_channels, bilinear=True, dropout_p=None):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2, dropout_p=dropout_p)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, dropout_p=dropout_p)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Output convolution layer - with reflection padding"""

    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = Conv2dWithReflectionPad(in_channels, out_channels, kernel_size=1, padding=0)

    def forward(self, x):
        return self.conv(x)


class UNet2(nn.Module):
    """
    U-Net2 model - modified version using the same loss computation as autoencoder
    
    Args:
        n_channels (int): Number of input channels, default 3 (optical density RGB)
        n_classes (int): Number of output channels, default 4 (4 stain concentrations)
        bilinear (bool): Whether to use bilinear interpolation for upsampling, default True
        dropout_keep_prob (float): Dropout keep probability, default 0.95
        scaler: Concentration scaler (optional)
    """
    
    def __init__(self, n_channels=3, n_classes=4, bilinear=True, dropout_keep_prob=None, scaler=None):
        super(UNet2, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.n_stains = n_classes
        self.bilinear = bilinear
        self.dropout_keep_prob = dropout_keep_prob
        self.scaler = scaler
        
        if dropout_keep_prob is None:
            dropout_keep_prob = 0.95
        dropout_p = 1.0 - dropout_keep_prob

        self.inc = DoubleConv(n_channels, 64, dropout_p=dropout_p)
        self.down1 = Down(64, 128, dropout_p=dropout_p)
        self.down2 = Down(128, 256, dropout_p=dropout_p)
        self.down3 = Down(256, 512, dropout_p=dropout_p)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor, dropout_p=dropout_p)

        self.up1 = Up(1024, 512 // factor, bilinear, dropout_p=dropout_p)
        self.up2 = Up(512, 256 // factor, bilinear, dropout_p=dropout_p)
        self.up3 = Up(256, 128 // factor, bilinear, dropout_p=dropout_p)
        self.up4 = Up(128, 64, bilinear, dropout_p=dropout_p)
        self.outc = OutConv(64, n_classes)
        
        # ReLU activation to ensure non-negative output
        self.relu = nn.ReLU()
        
        print(f"UNet2 model initialized:")
        print(f"  Input channels: {self.n_channels}")
        print(f"  Output channels: {self.n_classes}")
        print(f"  Number of stains: {self.n_stains}")
        print(f"  Bilinear upsampling: {self.bilinear}")
        print(f"  Dropout keep probability: {self.dropout_keep_prob}")
        print(f"  Padding method: Reflection Padding")

    def forward(self, x, stain_matrix=None):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input optical density image, shape (B, 3, 256, 256)
            stain_matrix (torch.Tensor, optional): GT stain matrix, shape (B, 3, 4)
                If provided, uses GT stain matrix to compute reconstruction
                If not provided, returns None
            
        Returns:
            tuple: (reconstructed_od, concentration_features, concentration_flattened, stain_matrix)
                - reconstructed_od: (B, 3, 256, 256) reconstructed optical density, None if stain_matrix not provided
                - concentration_features: (B, 4, 256, 256) stain concentration features (after ReLU)
                - concentration_flattened: (B, 4, 256*256) flattened stain concentrations
                - stain_matrix: (B, 3, 4) input stain matrix, None if not provided
        """
        # Encoder forward pass
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder forward pass
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        
        concentration_features = self.relu(logits)
        
        # Flatten for matrix operations
        batch_size, n_stains, height, width = concentration_features.shape
        concentration_flattened = concentration_features.view(batch_size, n_stains, height * width)
        
        reconstructed_od = None
        if stain_matrix is not None:
            # stain_matrix: (B, 3, 4), concentration_flattened: (B, 4, H*W)
            # Output: (B, 3, H*W)
            reconstructed_od_flat = torch.bmm(stain_matrix, concentration_flattened)
            reconstructed_od = reconstructed_od_flat.view(batch_size, 3, height, width)
        
        # Return 4 values: (reconstructed_od, concentration_features, concentration_flattened, stain_matrix)
        return reconstructed_od, concentration_features, concentration_flattened, stain_matrix

    def get_model_info(self):
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        info = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'input_channels': self.n_channels,
            'output_channels': self.n_classes,
            'stain_count': self.n_stains,
            'bilinear_upsampling': self.bilinear,
            'dropout_keep_prob': self.dropout_keep_prob,
            'input_size': '256x256',
            'output_size': '256x256'
        }
        return info
