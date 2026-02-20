"""
Visualization utility module
Provides training curve visualization functionality
"""

import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10


def plot_training_curves(history, save_path=None):
    """
    Plot training curves
    
    Args:
        history (dict): Training history
        save_path (str): Save path
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curve
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0, 0].set_title('Loss Curve', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].legend(fontsize=11, frameon=True, fancybox=True, shadow=True)
    axes[0, 0].grid(True, alpha=0.3)
    
    # RMSE curve
    axes[0, 1].plot(epochs, history['train_rmse'], 'b-', label='Train RMSE', linewidth=2)
    axes[0, 1].plot(epochs, history['val_rmse'], 'r-', label='Val RMSE', linewidth=2)
    axes[0, 1].set_title('RMSE Curve', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('RMSE', fontsize=12)
    axes[0, 1].legend(fontsize=11, frameon=True, fancybox=True, shadow=True)
    axes[0, 1].grid(True, alpha=0.3)
    
    # SRE curve
    axes[1, 0].plot(epochs, history['train_sre'], 'b-', label='Train SRE', linewidth=2)
    axes[1, 0].plot(epochs, history['val_sre'], 'r-', label='Val SRE', linewidth=2)
    axes[1, 0].set_title('SRE Curve', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('SRE (dB)', fontsize=12)
    axes[1, 0].legend(fontsize=11, frameon=True, fancybox=True, shadow=True)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Learning rate schedule
    axes[1, 1].plot(epochs, history['learning_rates'], 'g-', linewidth=2, label='Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Learning Rate', fontsize=12)
    axes[1, 1].set_yscale('log')
    axes[1, 1].legend(fontsize=11, frameon=True, fancybox=True, shadow=True)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout(pad=2.0)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()
