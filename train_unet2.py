#!/usr/bin/env python3
"""
UNet2 Training Script
Train UNet2 stain separation model
python train_unet2.py --config config/train_unet2_config.ini
"""

import os
import sys
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import argparse

# Add src to path
sys.path.append('src')

from src.models.unet2 import UNet2
from src.training.unet2_trainer import UNet2Trainer
from src.data.data_loader import create_data_loaders
from src.utils.config_parser import ConfigParser
from src.utils.concentration_scaling import create_concentration_scaler


def setup_directories(config):
    """Create necessary directories."""
    paths = config['paths']
    
    os.makedirs(paths['model_save_dir'], exist_ok=True)
    os.makedirs(paths['results_dir'], exist_ok=True)
    
    if config['logging']['save_logs']:
        os.makedirs(paths['log_dir'], exist_ok=True)
    
    print(f"Directory setup complete:")
    print(f"  Model save directory: {paths['model_save_dir']}")
    print(f"  Results directory: {paths['results_dir']}")
    print(f"  Log directory: {paths['log_dir']}")


def create_model(config, scaler=None):
    """Create UNet2 model."""
    model_config = config['model']
    
    model = UNet2(
        n_channels=model_config['n_channels'],
        n_classes=model_config['n_classes'],
        bilinear=model_config.get('bilinear', True),
        dropout_keep_prob=model_config.get('dropout_keep_prob', 0.95),
        scaler=scaler
    )
    
    model_info = model.get_model_info()
    print(f"\nModel info:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    return model


def create_trainer(model, train_loader, val_loader, config, scaler=None):
    """Create trainer."""
    training_config = config['training']
    paths_config = config['paths']
    device = config['device']
    
    reconstruction_weight = training_config['reconstruction_weight']
    concentration_weight = training_config['concentration_weight']
    learning_rate = training_config['learning_rate']
    weight_decay = training_config['weight_decay']
    
    optimizer_type = training_config.get('optimizer', 'adamw')
    
    device_config = config.get('device_config', {})
    use_multi_gpu = device_config.get('use_multi_gpu', False)
    gpu_ids_str = device_config.get('gpu_ids', '0')
    
    if isinstance(use_multi_gpu, str):
        use_multi_gpu = use_multi_gpu.lower() in ('true', '1', 'yes', 'on')
    
    gpu_ids = None
    if use_multi_gpu:
        try:
            gpu_ids = [int(x.strip()) for x in gpu_ids_str.split(',')]
        except:
            print(f"Warning: Cannot parse GPU ID list '{gpu_ids_str}', falling back to single GPU")
            use_multi_gpu = False
    
    trainer = UNet2Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_type='basic',
        reconstruction_weight=reconstruction_weight,
        concentration_weight=concentration_weight,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        optimizer_type=optimizer_type,
        scheduler_patience=training_config['scheduler_patience'],
        scheduler_factor=training_config['scheduler_factor'],
        min_lr=training_config['min_lr'],
        device=device,
        save_dir=paths_config['model_save_dir'],
        model_name='unet2_stain',
        scaler=scaler,
        train_eval=False,
        fixed_stain_matrix=None,
        use_multi_gpu=use_multi_gpu,
        gpu_ids=gpu_ids,
        best_epoch_metric='val_total_loss'
    )
    
    return trainer


def plot_training_history(history, save_path):
    """Plot training history."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('UNet2 Training History', fontsize=16)
    
    epochs = range(1, len(history['train_total_loss']) + 1)
    
    # Total loss
    axes[0, 0].plot(epochs, history['train_total_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, history['val_total_loss'], 'r-', label='Validation', linewidth=2)
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Reconstruction loss
    axes[0, 1].plot(epochs, history['train_reconstruction_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, history['val_reconstruction_loss'], 'r-', label='Validation', linewidth=2)
    axes[0, 1].set_title('Reconstruction Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Concentration loss
    axes[0, 2].plot(epochs, history['train_concentration_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 2].plot(epochs, history['val_concentration_loss'], 'r-', label='Validation', linewidth=2)
    axes[0, 2].set_title('Concentration Loss')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Loss')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # RMSE
    axes[1, 0].plot(epochs, history['train_rmse'], 'b-', label='Train', linewidth=2)
    axes[1, 0].plot(epochs, history['val_rmse'], 'r-', label='Validation', linewidth=2)
    axes[1, 0].set_title('RMSE')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('RMSE')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # SRE
    axes[1, 1].plot(epochs, history['train_sre'], 'b-', label='Train', linewidth=2)
    axes[1, 1].plot(epochs, history['val_sre'], 'r-', label='Validation', linewidth=2)
    axes[1, 1].set_title('SRE (dB)')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('SRE (dB)')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # Learning rate
    axes[1, 2].plot(epochs, history['learning_rates'], 'g-', linewidth=2)
    axes[1, 2].set_title('Learning Rate')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Learning Rate')
    axes[1, 2].set_yscale('log')
    axes[1, 2].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training history plot saved to: {save_path}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train UNet2 model')
    parser.add_argument('--config', type=str, default='config/train_unet2_config.ini',
                       help='Configuration file path')
    parser.add_argument('--resume', type=str, default=None,
                       help='Checkpoint path to resume training')
    
    args = parser.parse_args()
    
    print("UNet2 model training started")
    print("=" * 60)
    
    print("Loading configuration file...")
    if not os.path.exists(args.config):
        print(f"Configuration file does not exist: {args.config}")
        return
    
    config_parser = ConfigParser(args.config)
    config = config_parser.get_all_config()
    
    print(f"   Epochs: {config['training']['num_epochs']}")
    print(f"   Batch size: {config['data']['batch_size']}")
    print(f"   Learning rate: {config['training']['learning_rate']}")
    print(f"   Device: {config['device']}")
    
    print("\nSetting up directories...")
    setup_directories(config)
    
    print(f"\nChecking device...")
    device = config['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
        print("   CUDA not available, switching to CPU")
    else:
        print(f"   Using device: {device}")
    
    config['device'] = device
    
    use_scaling = config['data'].get('use_concentration_scaling', False)
    
    scaler = None
    data_info = None
    channel_names = ['EY', 'H', 'LG', 'OG']
    
    if use_scaling:
        print("\nCreating initial data loader (for computing statistics)...")
        try:
            initial_train_loader, initial_val_loader, data_info = create_data_loaders(
                data_dir=config['data']['train_data_dir'],
                batch_size=config['data']['batch_size'],
                num_workers=config['data']['num_workers'],
                validation_split=config['data']['validation_split'],
                random_seed=config['data']['random_seed'],
                scaler=None,
                horizontal_flip_prob=config['data'].get('horizontal_flip_prob', 0.0),
                vertical_flip_prob=config['data'].get('vertical_flip_prob', 0.0),
                rotation_prob=config['data'].get('rotation_prob', 0.0)
            )
            print(f"   Training samples: {data_info['train_samples']}")
            print(f"   Validation samples: {data_info['val_samples']}")
        except Exception as e:
            print(f"Initial data loader creation failed: {e}")
            return
        
        print("\nComputing concentration statistics...")
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            stats_save_path = os.path.join(config['paths']['model_save_dir'], f'concentration_stats_{timestamp}.pkl')
            
            scaler = create_concentration_scaler(
                train_loader=initial_train_loader,
                channel_names=channel_names,
                save_path=stats_save_path
            )
            
            print("   Preprocessing scaling factors computed:")
            for i, name in enumerate(channel_names):
                print(f"      {name}: {scaler.scaling_factors[i]:.4f}")
        except Exception as e:
            print(f"Concentration statistics computation failed: {e}")
            return
        
        print("\nRecreating data loaders with scaler...")
        try:
            train_loader, val_loader, data_info = create_data_loaders(
                data_dir=config['data']['train_data_dir'],
                batch_size=config['data']['batch_size'],
                num_workers=config['data']['num_workers'],
                validation_split=config['data']['validation_split'],
                random_seed=config['data']['random_seed'],
                scaler=scaler,
                horizontal_flip_prob=config['data'].get('horizontal_flip_prob', 0.0),
                vertical_flip_prob=config['data'].get('vertical_flip_prob', 0.0),
                rotation_prob=config['data'].get('rotation_prob', 0.0)
            )
            print(f"   Training samples: {data_info['train_samples']}")
            print(f"   Validation samples: {data_info['val_samples']}")
        except Exception as e:
            print(f"Data loader creation failed: {e}")
            return
    else:
        print("\nCreating data loaders...")
        try:
            train_loader, val_loader, data_info = create_data_loaders(
                data_dir=config['data']['train_data_dir'],
                batch_size=config['data']['batch_size'],
                num_workers=config['data']['num_workers'],
                validation_split=config['data']['validation_split'],
                random_seed=config['data']['random_seed'],
                scaler=None,
                horizontal_flip_prob=config['data'].get('horizontal_flip_prob', 0.0),
                vertical_flip_prob=config['data'].get('vertical_flip_prob', 0.0),
                rotation_prob=config['data'].get('rotation_prob', 0.0)
            )
            print(f"   Training samples: {data_info['train_samples']}")
            print(f"   Validation samples: {data_info['val_samples']}")
        except Exception as e:
            print(f"Data loader creation failed: {e}")
            return
    
    print(f"\nCreating model...")
    try:
        model = create_model(config, scaler=scaler)
    except Exception as e:
        print(f"Model creation failed: {e}")
        return
    
    print(f"\nCreating trainer...")
    try:
        trainer = create_trainer(model, train_loader, val_loader, config, scaler=scaler)
    except Exception as e:
        print(f"Trainer creation failed: {e}")
        return
    
    print(f"\nStarting training...")
    start_time = time.time()
    
    try:
        history = trainer.train(
            num_epochs=config['training']['num_epochs'],
            early_stopping_patience=config['training']['early_stopping_patience'],
            save_every=config['training']['save_every'],
            resume_from=args.resume
        )
        
        training_time = time.time() - start_time
        print(f"\nTraining complete! Total time: {training_time:.1f}s ({training_time/60:.1f}min)")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\nSaving training results...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    history_plot_path = os.path.join(config['paths']['results_dir'], 
                                   f'unet2_training_history_{timestamp}.png')
    plot_training_history(history, history_plot_path)
    
    summary_path = os.path.join(config['paths']['results_dir'], 
                               f'unet2_training_summary_{timestamp}.txt')
    trainer.save_training_summary(config, summary_path)
    
    print(f"\nUNet2 training fully complete!")
    print("=" * 60)
    print(f"Best model saved at: {config['paths']['model_save_dir']}")
    print(f"Training results saved at: {config['paths']['results_dir']}")


if __name__ == "__main__":
    main()
