"""
Configuration file parser
For parsing training, fine-tuning, and testing configuration files
"""

import configparser
import os
from typing import Dict, Any


def str_to_bool(value: str) -> bool:
    """Convert string to boolean"""
    return value.lower() in ('true', '1', 'yes', 'on')


def parse_list(value: str, dtype=str):
    """Parse list string"""
    if not value.strip():
        return []
    items = [item.strip() for item in value.split(',')]
    if dtype != str:
        items = [dtype(item) for item in items]
    return items


class ConfigParser:
    """Configuration file parser"""
    
    def __init__(self, config_path: str):
        """
        Initialize config parser
        
        Args:
            config_path (str): Path to configuration file
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        self.config_path = config_path
        self.config = configparser.ConfigParser()
        self.config.read(config_path, encoding='utf-8')
        
        print(f"Config file loaded successfully: {config_path}")
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration"""
        model_section = self.config['MODEL']
        
        config = {
            'model_type': model_section.get('model_type', 'unet2'),
            'n_channels': model_section.getint('n_channels', 3),
            'n_classes': model_section.getint('n_classes', 4)
        }
        
        return config
    
    def get_data_config(self) -> Dict[str, Any]:
        """Get data configuration"""
        data_section = self.config['DATA']
        
        config = {
            'batch_size': data_section.getint('batch_size', 32),
            'num_workers': data_section.getint('num_workers', 0),
            'random_seed': data_section.getint('random_seed', 42)
        }
        
        # Training data configuration
        if 'train_data_dir' in data_section:
            config['train_data_dir'] = data_section.get('train_data_dir', './data/train')
            config['validation_split'] = data_section.getfloat('validation_split', 0.2)
            config['use_concentration'] = data_section.getboolean('use_concentration', True)
            config['sample_number'] = data_section.get('sample_number', 'all')
            config['use_concentration_scaling'] = data_section.getboolean('use_concentration_scaling', False)
            config['compute_scaler'] = data_section.getboolean('compute_scaler', False)
            config['compute_scaler_mode'] = data_section.get('compute_scaler_mode', 'normal')
            config['horizontal_flip_prob'] = data_section.getfloat('horizontal_flip_prob', 0.0)
            config['vertical_flip_prob'] = data_section.getfloat('vertical_flip_prob', 0.0)
            config['rotation_prob'] = data_section.getfloat('rotation_prob', 0.0)
        
        # Test data configuration
        if 'test_data_dir' in data_section:
            config['test_data_dir'] = data_section.get('test_data_dir', './data/test')
            if 'use_concentration_scaling' in data_section:
                config['use_concentration_scaling'] = data_section.get('use_concentration_scaling', 'auto')
        
        return config
    
    def get_training_config(self) -> Dict[str, Any]:
        """Get training configuration"""
        if 'TRAINING' not in self.config:
            return {}
        
        training_section = self.config['TRAINING']
        
        config = {
            'num_epochs': training_section.getint('num_epochs'),
            'learning_rate': training_section.getfloat('learning_rate', 1e-4),
            'weight_decay': training_section.getfloat('weight_decay', 1e-5),
            'early_stopping_patience': training_section.getint('early_stopping_patience', 20),
            'save_every': training_section.getint('save_every', 10),
            'optimizer': training_section.get('optimizer', 'adam'),
            'scheduler_patience': training_section.getint('scheduler_patience', 10),
            'scheduler_factor': training_section.getfloat('scheduler_factor', 0.5),
            'min_lr': training_section.getfloat('min_lr', 1e-7),
            'reconstruction_weight': training_section.getfloat('reconstruction_weight', 1.0),
            'concentration_weight': training_section.getfloat('concentration_weight', 0.1),
            'best_epoch_metric': training_section.get('best_epoch_metric', 'val_total_loss')
        }
        
        # Pre-trained model path (optional)
        if 'base_model_path' in training_section:
            base_model_path = training_section.get('base_model_path', '').strip()
            config['base_model_path'] = base_model_path if base_model_path else ''
        
        # Fixed Stain Matrix (optional)
        if 'fixed_stain_matrix' in training_section:
            fixed_sm_str = training_section.get('fixed_stain_matrix', '').strip()
            if fixed_sm_str:
                import ast
                try:
                    fixed_sm = ast.literal_eval(fixed_sm_str)
                    if isinstance(fixed_sm, list) and len(fixed_sm) == 3:
                        config['fixed_stain_matrix'] = fixed_sm
                    else:
                        raise ValueError("fixed_stain_matrix must be a 3x4 matrix")
                except Exception as e:
                    raise ValueError(f"Invalid fixed_stain_matrix format: {e}")
            else:
                config['fixed_stain_matrix'] = None
        else:
            config['fixed_stain_matrix'] = None
        
        return config
    
    def get_testing_config(self) -> Dict[str, Any]:
        """Get testing configuration"""
        if 'TESTING' not in self.config:
            return {}
        
        testing_section = self.config['TESTING']
        
        config = {
            'model_path': testing_section.get('model_path', './models/saved_models/unet2_stain_best.pth'),
            'save_predictions': str_to_bool(testing_section.get('save_predictions', 'true')),
            'save_visualizations': str_to_bool(testing_section.get('save_visualizations', 'false'))
        }
        
        # Optional parameters
        if 'max_visualization_samples' in testing_section:
            config['max_visualization_samples'] = testing_section.getint('max_visualization_samples', 10)
        
        return config
    
    def get_device_config(self) -> Dict[str, Any]:
        """Get device configuration"""
        if 'DEVICE' not in self.config:
            return {'device': 'cuda'}
        
        device_section = self.config['DEVICE']
        
        config = {
            'device': device_section.get('device', 'cuda')
        }
        
        # GPU ID configuration (optional)
        if 'gpu_id' in device_section:
            gpu_id_str = device_section.get('gpu_id', '').strip()
            if gpu_id_str:
                try:
                    config['gpu_id'] = int(gpu_id_str)
                except ValueError:
                    config['gpu_id'] = None
            else:
                config['gpu_id'] = None
        
        # Multi-GPU configuration (optional)
        if 'use_multi_gpu' in device_section:
            config['use_multi_gpu'] = str_to_bool(device_section.get('use_multi_gpu', 'false'))
        if 'gpu_ids' in device_section:
            config['gpu_ids'] = device_section.get('gpu_ids', '0')
        
        return config
    
    def get_paths_config(self) -> Dict[str, str]:
        """Get paths configuration"""
        if 'PATHS' not in self.config:
            return {
                'model_save_dir': './models/saved_models',
                'results_dir': './results',
                'log_dir': './logs',
                'predictions_dir': './results/test_results/predictions',
                'visualizations_dir': './results/test_results/visualizations'
            }
        
        paths_section = self.config['PATHS']
        
        config = {}
        
        # Training-related paths
        if 'model_save_dir' in paths_section:
            config['model_save_dir'] = paths_section.get('model_save_dir', './models/saved_models')
        if 'results_dir' in paths_section:
            config['results_dir'] = paths_section.get('results_dir', './results')
        if 'log_dir' in paths_section:
            config['log_dir'] = paths_section.get('log_dir', './logs')
        
        # Testing-related paths
        if 'predictions_dir' in paths_section:
            config['predictions_dir'] = paths_section.get('predictions_dir', './results/test_results/predictions')
        if 'visualizations_dir' in paths_section:
            config['visualizations_dir'] = paths_section.get('visualizations_dir', './results/test_results/visualizations')
        
        return config
    
    def get_visualization_config(self) -> Dict[str, Any]:
        """Get visualization configuration"""
        if 'VISUALIZATION' not in self.config:
            return {
                'channel_names': ['EY', 'H', 'LG', 'OG'],
                'save_format': 'png',
                'dpi': 150
            }
        
        vis_section = self.config['VISUALIZATION']
        
        return {
            'channel_names': parse_list(vis_section.get('channel_names', 'EY,H,LG,OG')),
            'save_format': vis_section.get('save_format', 'png'),
            'dpi': vis_section.getint('dpi', 150)
        }
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration"""
        if 'LOGGING' not in self.config:
            return {
                'log_level': 'INFO',
                'save_logs': True
            }
        
        logging_section = self.config['LOGGING']
        
        return {
            'log_level': logging_section.get('log_level', 'INFO'),
            'save_logs': str_to_bool(logging_section.get('save_logs', 'true'))
        }
    
    
    def get_all_config(self) -> Dict[str, Any]:
        """Get all configurations"""
        device_config = self.get_device_config()
        
        config = {
            'model': self.get_model_config(),
            'data': self.get_data_config(),
            'device': device_config['device'],
            'device_config': device_config,
            'paths': self.get_paths_config(),
            'visualization': self.get_visualization_config(),
            'logging': self.get_logging_config()
        }
        
        # Add training-specific configuration
        if 'TRAINING' in self.config:
            config['training'] = self.get_training_config()
        
        # Add testing-specific configuration
        if 'TESTING' in self.config:
            config['testing'] = self.get_testing_config()
        
        return config
    
def load_train_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load training configuration
    
    Args:
        config_path (str): Path to config file, defaults to ./config/train_config.ini
    
    Returns:
        Dict[str, Any]: Configuration dictionary
    """
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), '../../config/train_config.ini')
    
    parser = ConfigParser(config_path)
    return parser.get_all_config()


def load_test_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load testing configuration
    
    Args:
        config_path (str): Path to config file, defaults to ./config/test_config.ini
    
    Returns:
        Dict[str, Any]: Configuration dictionary
    """
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), '../../config/test_config.ini')
    
    parser = ConfigParser(config_path)
    return parser.get_all_config()
