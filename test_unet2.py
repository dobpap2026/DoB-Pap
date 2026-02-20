"""
Model Testing Script
Stain concentration prediction using trained UNet2 model
"""

import os
import sys
import torch
import argparse
import warnings
warnings.filterwarnings('ignore')

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.models.unet2 import UNet2
from src.testing.tester import Tester
from src.data.data_loader import create_test_loader
from src.utils.config_parser import load_test_config
from src.utils.concentration_scaling import load_scaler_from_model


def main():
    parser = argparse.ArgumentParser(description='UNet2 Stain Concentration Prediction - Model Testing')
    parser.add_argument('--config', type=str, default='./config/test_unet2_config.ini',
                       help='Configuration file path')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Model file path (overrides config file setting)')
    parser.add_argument('--data_dir', type=str, default=None,
                       help='Test data directory (overrides config file setting)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu, overrides config file setting)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (overrides config file setting)')
    parser.add_argument('--no_visualization', action='store_true',
                       help='Do not generate visualization results')
    parser.add_argument('--no_predictions', action='store_true',
                       help='Do not save prediction results')
    
    args = parser.parse_args()
    
    try:
        config = load_test_config(args.config)
        print("Configuration loaded successfully")
    except Exception as e:
        print(f"Config loading failed: {e}")
        return
    
    if args.model_path:
        config['testing']['model_path'] = args.model_path
    if args.data_dir:
        config['data']['test_data_dir'] = args.data_dir
    if args.device:
        config['device'] = args.device
    if args.output_dir:
        config['paths']['results_dir'] = args.output_dir
    if args.no_visualization:
        config['testing']['save_visualizations'] = False
    if args.no_predictions:
        config['testing']['save_predictions'] = False
    
    device = config['device']
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, switching to CPU")
        device = 'cpu'
    
    print(f"Using device: {device}")
    print(f"Model path: {config['testing']['model_path']}")
    print(f"Test data directory: {config['data']['test_data_dir']}")
    print(f"Results directory: {config['paths']['results_dir']}")
    
    model_path = config['testing']['model_path']
    if not os.path.exists(model_path):
        print(f"Error: Model file does not exist - {model_path}")
        print("Please ensure the model file exists, or use --model_path to specify the correct path")
        return
    
    data_dir = config['data']['test_data_dir']
    if not os.path.exists(data_dir):
        print(f"Error: Test data directory does not exist - {data_dir}")
        print("Please ensure the data directory exists and contains files like '001_OD.npy' and '001_Con.npy'")
        return
    
    results_dir = config['paths']['results_dir']
    os.makedirs(results_dir, exist_ok=True)
    
    use_scaling = config['data'].get('use_concentration_scaling', 'auto')
    scaler = None
    
    if use_scaling == 'auto':
        try:
            scaler = load_scaler_from_model(model_path)
            if scaler:
                print("Automatically loaded concentration scaler from model file")
            else:
                print("No concentration scaler found in model file, using raw data")
        except Exception as e:
            print(f"Error loading scaler: {e}")
            print("Using raw data for testing")
    elif use_scaling == 'true':
        scaler = load_scaler_from_model(model_path)
        if not scaler:
            print("Error: Config requires scaling but no scaler found in model file")
            return
        print("Forced use of concentration scaler")
    else:
        print("Config set to not use concentration scaling")
    
    try:
        print("Creating test data loader...")
        test_loader = create_test_loader(
            data_dir=data_dir,
            batch_size=config['data']['batch_size'],
            num_workers=config['data']['num_workers'],
            scaler=scaler
        )
        
        print(f"Test samples: {len(test_loader.dataset)}")
        
        dataset = test_loader.dataset
        if len(dataset) > 0:
            sample_info = dataset.get_sample_info(0)
            if sample_info and 'error' not in sample_info:
                print(f"Sample data shapes:")
                print(f"  Optical density: {sample_info['od_shape']}")
                print(f"  Concentration: {sample_info['conc_shape']}")
                print(f"  Optical density range: [{sample_info['od_range'][0]:.3f}, {sample_info['od_range'][1]:.3f}]")
                print(f"  Concentration range: [{sample_info['conc_range'][0]:.3f}, {sample_info['conc_range'][1]:.3f}]")
        
    except Exception as e:
        print(f"Test data loader creation failed: {e}")
        return
    
    try:
        print("Creating UNet2 model...")
        model = UNet2(
            n_channels=config['model']['n_channels'],
            n_classes=config['model']['n_classes']
        )
        
        model_info = model.get_model_info()
        print(f"Total model parameters: {model_info['total_parameters']:,}")
        
    except Exception as e:
        print(f"Model creation failed: {e}")
        return
    
    try:
        print("Creating tester...")
        tester = Tester(
            model=model,
            test_loader=test_loader,
            device=device,
            save_dir=results_dir,
            channel_names=config['visualization']['channel_names'],
            scaler=scaler
        )
        
    except Exception as e:
        print(f"Tester creation failed: {e}")
        return
    
    try:
        print("Loading trained model...")
        tester.load_model(model_path)
        
    except Exception as e:
        print(f"Model loading failed: {e}")
        return
    
    try:
        print(f"\nStarting test...")
        print("=" * 60)
        
        test_results = tester.test(
            save_predictions=config['testing']['save_predictions'],
            save_visualizations=config['testing']['save_visualizations']
        )
        
        print("\nTesting complete!")
        
        metrics = test_results['metrics']
        print("\nDetailed test results:")
        print("=" * 50)
        print(f"Test time: {test_results['test_time']:.2f}s")
        print(f"Average processing time: {test_results['test_time']/len(test_loader.dataset):.3f}s/sample")
        
        has_std = 'rmse_std' in metrics
        
        print(f"\nOverall metrics:")
        if has_std:
            print(f"  RMSE: {metrics['rmse']:.6f} ± {metrics['rmse_std']:.6f}")
            print(f"  SRE:  {metrics['sre']:.2f} ± {metrics['sre_std']:.2f} dB")
            if 'ssim' in metrics:
                ssim_std = metrics.get('ssim_std', 0.0)
                print(f"  SSIM: {metrics['ssim']:.6f} ± {ssim_std:.6f}")
            print(f"  MSE:  {metrics['mse']:.6f} ± {metrics['mse_std']:.6f}")
            print(f"  MAE:  {metrics['mae']:.6f} ± {metrics['mae_std']:.6f}")
        else:
            print(f"  RMSE: {metrics['rmse']:.6f}")
            print(f"  SRE:  {metrics['sre']:.2f} dB")
            if 'ssim' in metrics:
                print(f"  SSIM: {metrics['ssim']:.6f}")
            print(f"  MSE:  {metrics['mse']:.6f}")
            print(f"  MAE:  {metrics['mae']:.6f}")
        
        print(f"\nPer-channel metrics:")
        channel_names = config['visualization']['channel_names']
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
                    print(f"  {name}: RMSE={metrics['channel_rmse'][i]:.6f}±{metrics['channel_rmse_std'][i]:.6f}, SRE={metrics['channel_sre'][i]:.2f}±{metrics['channel_sre_std'][i]:.2f}dB{ssim_str}")
                else:
                    ssim_str = ""
                    if 'channel_ssim' in metrics and i < len(metrics['channel_ssim']):
                        ssim_str = f", SSIM={metrics['channel_ssim'][i]:.6f}"
                    print(f"  {name}: RMSE={metrics['channel_rmse'][i]:.6f}, SRE={metrics['channel_sre'][i]:.2f}dB{ssim_str}")
        
        print(f"\nResults saved to:")
        print(f"  Test report: {os.path.join(results_dir, 'test_report.txt')}")
        
        if config['testing']['save_predictions']:
            print(f"  Predictions: {os.path.join(results_dir, 'predictions/')}")
        
        if config['testing']['save_visualizations']:
            print(f"  Visualizations: {os.path.join(results_dir, 'visualizations/')}")
        
    except Exception as e:
        print(f"Testing failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\nModel testing complete!")


if __name__ == "__main__":
    main()
