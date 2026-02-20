# DoB-Pap: Deep Learning-Based Stain Unmixing for Pap Smear Images

A U-Net-based deep learning framework for stain unmixing in Papanicolaou RGB images. The model predicts per-pixel stain concentrations from optical density (OD) images and supports domain adaptation to new staining conditions.

## Overview

This repository provides:

1. **Synthetic Data Generation** — Generate synthetic training data by combining ground-truth concentration patches with randomly sampled and perturbed stain matrices.
2. **Model Training** — Train a U-Net2 model on synthetic OD-concentration-stain matrix triplets to learn the mapping from optical density to stain concentrations.
3. **Model Testing** — Evaluate trained models on held-out test data with RMSE, SRE, and SSIM metrics.
4. **Domain Adaptation** — A three-step pipeline to adapt a pre-trained model to a new target domain without ground-truth annotations:
   - Step 1: Stain unmixing inference on target-domain images
   - Step 2: Domain-specific stain matrix estimation
   - Step 3: Model fine-tuning with the estimated stain matrix
5. **Inference** — Run stain unmixing on RGB images: compute OD, predict concentrations, and optionally reconstruct per-stain RGB images.

**Note:** 
The pre-trained global concentration estimation U-Net model is available in DoB-Pap/models/unet2_synthetic_50000/.
The original dataset is not included in this repository. Instead, a real-world Papanicolaou image sample collected from a public dataset is provided. Domain adaptation and inference can be performed using this sample.

## Project Structure

```
DoB-Pap/
├── train_unet2.py                  # Training script
├── test_unet2.py                   # Testing script
├── inference.py                    # RGB image inference script
├── Domain_adaptation.py            # Domain adaptation pipeline
├── Synthetic_data_generation.py    # Synthetic data generation (reference)
├── requirements.txt                # Dependencies
├── config/
│   ├── train_unet2_config.ini
│   ├── test_unet2_config.ini
│   ├── inference_config.ini
│   ├── domain_adaptation_config.ini
│   └── synthetic_data_generation_config.ini
├── data/
│   ├── train/                      # Training data (OD, concentration and stain matrix)
│   ├── test/                       # Test data
│   ├── GT/                         # Ground-truth concentrations & stain matrices
│   └── sample/                     # Sample RGB images for domain adaptation / inference
├── models/
│   └── unet2_synthetic_50000/      # Pre-trained global concentration estimator
│       └── unet2_stain_best.pth
└── src/
    ├── models/
    │   └── unet2.py                # U-Net2 model
    ├── training/
    │   └── unet2_trainer.py        # Training loop and utilities
    ├── testing/
    │   └── tester.py               # Testing and visualization
    ├── data/
    │   ├── data_loader.py          # Dataset and data loaders
    │   └── augmentation.py         # Data augmentation
    └── utils/
        ├── config_parser.py        # Configuration parser
        ├── concentration_scaling.py # Concentration scaling
        ├── metrics.py              # Evaluation metrics (RMSE, SRE, SSIM)
        ├── unet2_loss.py           # Loss functions
        └── visualization.py        # Visualization utilities
```

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Synthetic Data Generation (for reference)

Generate synthetic OD maps from ground-truth concentration patches and stain vector databases:

```bash
python Synthetic_data_generation.py --config config/synthetic_data_generation_config.ini
```

### 2. Training (for reference)

Train a U-Net2 model on synthetic data:

```bash
python train_unet2.py --config config/train_unet2_config.ini
```

Key configuration options (in `config/train_unet2_config.ini`):
- `train_data_dir`: Path to training data (OD and concentration `.npy` files)
- `num_epochs`: Number of training epochs
- `batch_size`: Training batch size
- `learning_rate`: Initial learning rate
- `use_concentration_scaling`: Whether to apply concentration scaling
- `reconstruction_weight` / `concentration_weight`: Loss function weights

The best model checkpoint is saved automatically based on validation loss.

### 3. Testing (for reference)

Evaluate a trained model on test data:

```bash
python test_unet2.py --config config/test_unet2_config.ini
```

Outputs include:
- Per-channel RMSE, SRE, SSIM metrics
- Prediction `.npy` files
- Visualization comparisons (scatter plots, distribution plots)

### 4. Domain Adaptation

Adapt a pre-trained model to a new target domain:

```bash
python Domain_adaptation.py --config config/domain_adaptation_config.ini
```

Key configuration options (in `config/domain_adaptation_config.ini`):
- `input_dir`: Directory containing target-domain RGB images
- `model_path`: Path to the pre-trained source model
- `output_base_dir`: Output directory for all results

The pipeline produces:
- Concentration by global estimator and OD patches from target-domain images
- An estimated domain-specific stain matrix
- A fine-tuned model adapted to the target domain

### 5. Inference on RGB Images

Run stain unmixing on arbitrary RGB images:

```bash
python inference.py --config config/inference_config.ini
```

The script:
1. Reads RGB images from the specified directory
2. Computes background masks and optical density
3. Splits OD images into 256x256 patches
4. Predicts stain concentrations using the trained model
5. Stitches patches into full concentration maps
6. Optionally reconstructs per-stain RGB images using a fixed stain matrix

## Data Format

### Training/Testing Data
- **OD files**: Optical density patches, shape `(256, 256, 3)`, float32
- **Concentration files**: Concentration patches, shape `(256, 256, 4)`, float32

### Inference Input
- Standard image formats: PNG, JPG, JPEG, BMP, TIF, TIFF

## Model Architecture

U-Net2 is a modified U-Net architecture with:
- **Reflection padding** instead of zero padding for better boundary handling
- **ReLU output activation** to enforce non-negative concentration predictions
- **Dual loss**: Reconstruction loss (OD reconstruction via stain matrix) + concentration prediction loss
- **Dropout** for regularization
- Support for bilinear upsampling or transposed convolution

## Evaluation Metrics

- **RMSE** (Root Mean Square Error): Computed per-patch, then averaged
- **SRE** (Signal-to-Reconstruction Error): Reported in dB
- **SSIM** (Structural Similarity Index): Uses 11x11 Gaussian window (sigma=1.5)

## License

This code is released for academic research purposes.
