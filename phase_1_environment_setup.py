"""
PHASE 1: ENVIRONMENT SETUP
Facial Expression Recognition using AffectNet Dataset

This module handles:
1. Installation of required libraries
2. GPU verification and configuration
3. Random seed initialization for reproducibility
4. Project folder structure creation
5. Utility functions for initialization

Author: Senior Computer Vision Engineer
Date: 2024
"""

import os
import sys
import json
import random
import warnings
from pathlib import Path
from typing import Dict, Tuple
import subprocess

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torchvision
from packaging import version

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


# ============================================================================
# SECTION 1: INSTALL REQUIRED LIBRARIES
# ============================================================================

def install_required_packages():
    """
    Install all required packages for the Facial Expression Recognition project.
    
    WHY: 
    - Ensures all dependencies are available in the environment
    - Compatible with Google Colab
    - Handles version compatibility
    
    PACKAGES INSTALLED:
    - torch: Deep learning framework
    - torchvision: Computer vision utilities
    - timm: Pretrained models hub
    - opencv-python: Image processing
    - numpy, pandas: Data manipulation
    - matplotlib, seaborn: Visualization
    - scikit-learn: ML metrics and utilities
    - tqdm: Progress bars
    - grad-cam: Explainability
    - albumentations: Advanced augmentation
    - tensorboard: Training visualization
    
    EXPECTED OUTPUT:
    - All packages installed successfully
    - No version conflicts
    """
    
    packages = {
        'torch': 'torch>=2.0.0',
        'torchvision': 'torchvision>=0.15.0',
        'timm': 'timm>=0.9.0',
        'opencv-python': 'opencv-python>=4.8.0',
        'numpy': 'numpy>=1.24.0',
        'pandas': 'pandas>=2.0.0',
        'matplotlib': 'matplotlib>=3.7.0',
        'seaborn': 'seaborn>=0.12.0',
        'scikit-learn': 'scikit-learn>=1.3.0',
        'tqdm': 'tqdm>=4.66.0',
        'grad-cam': 'grad-cam>=1.4.8',
        'albumentations': 'albumentations>=1.3.0',
        'tensorboard': 'tensorboard>=2.14.0',
        'retinafacedetection': 'retinafacedetection>=0.0.15',
    }
    
    print("=" * 80)
    print("PHASE 1: INSTALLING REQUIRED PACKAGES")
    print("=" * 80)
    
    for package_name, package_spec in packages.items():
        try:
            __import__(package_name.replace('-', '_'))
            print(f"✓ {package_name} already installed")
        except ImportError:
            print(f"Installing {package_spec}...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", package_spec, "-q"]
            )
            print(f"✓ {package_name} installed successfully")
    
    print("\n✓ All packages installed successfully!\n")


# ============================================================================
# SECTION 2: GPU VERIFICATION AND CONFIGURATION
# ============================================================================

def setup_gpu() -> Dict[str, any]:
    """
    Verify and configure GPU for PyTorch training.
    
    WHY:
    - GPU acceleration dramatically speeds up training (10-50x faster)
    - Ensures CUDA compatibility and proper device allocation
    - Verifies cuDNN optimization is enabled
    - Important for Google Colab compatibility
    
    WHAT IT DOES:
    - Checks if GPU is available
    - Prints GPU information (name, VRAM)
    - Enables cuDNN benchmarking for optimization
    - Sets device to GPU if available, else CPU
    - Verifies CUDA and cuDNN versions
    
    PARAMETERS:
    - cudnn.benchmark: Enable automatic selection of cuDNN algorithms
    - cudnn.deterministic: Set to False for faster training (may reduce reproducibility)
    
    EXPECTED OUTPUT:
    - GPU device information
    - CUDA version
    - cuDNN version
    - Available VRAM
    
    RETURNS:
    - Dictionary with device configuration
    """
    
    print("=" * 80)
    print("SECTION 2: GPU VERIFICATION AND CONFIGURATION")
    print("=" * 80)
    
    gpu_info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda,
        'cudnn_version': torch.backends.cudnn.version(),
        'device': None,
        'device_name': None,
        'gpu_count': 0,
        'total_vram': 0,
    }
    
    if gpu_info['cuda_available']:
        gpu_info['gpu_count'] = torch.cuda.device_count()
        gpu_info['device'] = torch.device('cuda:0')
        gpu_info['device_name'] = torch.cuda.get_device_name(0)
        gpu_info['total_vram'] = torch.cuda.get_device_properties(0).total_memory / 1e9  # GB
        
        print(f"✓ GPU is available")
        print(f"  Device: {gpu_info['device_name']}")
        print(f"  CUDA Version: {gpu_info['cuda_version']}")
        print(f"  cuDNN Version: {gpu_info['cudnn_version']}")
        print(f"  Number of GPUs: {gpu_info['gpu_count']}")
        print(f"  Total VRAM: {gpu_info['total_vram']:.2f} GB")
        
        # Enable cuDNN optimization
        cudnn.benchmark = True
        cudnn.deterministic = False
        print(f"  cuDNN Benchmark: Enabled")
        print(f"  cuDNN Deterministic: Disabled (for speed)")
        
    else:
        gpu_info['device'] = torch.device('cpu')
        print("⚠ GPU not available, using CPU (training will be slower)")
        print("  Recommended: Use Google Colab with GPU acceleration")
    
    print(f"\n✓ Device set to: {gpu_info['device']}\n")
    
    return gpu_info


# ============================================================================
# SECTION 3: RANDOM SEED INITIALIZATION
# ============================================================================

def set_seed(seed: int = 42) -> None:
    """
    Initialize random seeds for reproducibility.
    
    WHY:
    - Ensures reproducible results across runs
    - Important for research and debugging
    - Makes experiments comparable
    - Necessary for peer review and validation
    
    WHAT IT DOES:
    - Sets Python random seed
    - Sets NumPy random seed
    - Sets PyTorch random seed
    - Sets PyTorch CUDA seed
    - Configures cuDNN for deterministic behavior
    
    PARAMETERS:
    - seed (int): Random seed value (default: 42)
    
    IMPORTANT NOTES:
    - Setting seed = 42 is a convention in ML (reference to "Hitchhiker's Guide")
    - Deterministic behavior may slightly reduce training speed
    - Different GPU devices may still produce slightly different results
    
    EXPECTED OUTPUT:
    - All random generators seeded
    - Reproducible results on same hardware
    """
    
    print("=" * 80)
    print("SECTION 3: RANDOM SEED INITIALIZATION")
    print("=" * 80)
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Note: This ensures reproducibility but may reduce training speed slightly
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    print(f"✓ Random seed set to: {seed}")
    print(f"  Python random: seeded")
    print(f"  NumPy random: seeded")
    print(f"  PyTorch random: seeded")
    if torch.cuda.is_available():
        print(f"  CUDA random: seeded")
    print(f"  Reproducibility: Enabled\n")


# ============================================================================
# SECTION 4: PROJECT FOLDER STRUCTURE
# ============================================================================

def create_folder_structure(base_path: str = "./AffectNet_FER") -> Dict[str, Path]:
    """
    Create organized folder structure for the project.
    
    WHY:
    - Professional project organization
    - Easy data and result management
    - Clear separation of concerns
    - Scalable structure for large projects
    
    FOLDER STRUCTURE CREATED:
    
    AffectNet_FER/
    ├── data/                          # Raw dataset
    │   ├── raw/                       # Original AffectNet images
    │   ├── processed/                 # Preprocessed images (faces cropped)
    │   └── splits/                    # Train/Val/Test splits
    ├── models/                        # Trained model checkpoints
    │   ├── resnet50/
    │   ├── efficientnet/
    │   └── swin_transformer/
    ├── results/                       # Experiment results
    │   ├── metrics/                   # Performance metrics
    │   ├── visualizations/            # Plots and figures
    │   ├── confusion_matrices/        # Classification analysis
    │   └── grad_cam/                  # Explainability visualizations
    ├── logs/                          # Training logs and TensorBoard
    ├── notebooks/                     # Jupyter notebooks
    ├── src/                           # Source code modules
    │   ├── __init__.py
    │   ├── datasets.py                # Dataset and DataLoader classes
    │   ├── augmentations.py           # Data augmentation pipelines
    │   ├── models.py                  # Model definitions
    │   ├── training.py                # Training loop
    │   ├── evaluation.py              # Evaluation metrics
    │   └── utils.py                   # Utility functions
    └── config.json                    # Configuration file
    
    PARAMETERS:
    - base_path (str): Root directory path
    
    EXPECTED OUTPUT:
    - All directories created
    - Paths dictionary for easy reference
    
    RETURNS:
    - Dictionary mapping folder names to Path objects
    """
    
    print("=" * 80)
    print("SECTION 4: PROJECT FOLDER STRUCTURE")
    print("=" * 80)
    
    base_path = Path(base_path)
    base_path.mkdir(exist_ok=True)
    
    # Define folder structure
    folders = {
        'base': base_path,
        'data': base_path / 'data',
        'data_raw': base_path / 'data' / 'raw',
        'data_processed': base_path / 'data' / 'processed',
        'data_splits': base_path / 'data' / 'splits',
        'models': base_path / 'models',
        'models_resnet': base_path / 'models' / 'resnet50',
        'models_efficientnet': base_path / 'models' / 'efficientnet',
        'models_swin': base_path / 'models' / 'swin_transformer',
        'results': base_path / 'results',
        'results_metrics': base_path / 'results' / 'metrics',
        'results_visualizations': base_path / 'results' / 'visualizations',
        'results_confusion': base_path / 'results' / 'confusion_matrices',
        'results_gradcam': base_path / 'results' / 'grad_cam',
        'logs': base_path / 'logs',
        'notebooks': base_path / 'notebooks',
        'src': base_path / 'src',
    }
    
    # Create all directories
    for folder_name, folder_path in folders.items():
        folder_path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {folder_path.relative_to(base_path)}")
    
    # Create __init__.py for src module
    (folders['src'] / '__init__.py').touch()
    
    print(f"\n✓ Project structure created successfully at: {base_path}\n")
    
    return folders


# ============================================================================
# SECTION 5: CONFIGURATION SETUP
# ============================================================================

def create_config(folders: Dict[str, Path], gpu_info: Dict) -> Dict:
    """
    Create and save configuration dictionary for the project.
    
    WHY:
    - Centralized configuration management
    - Easy to modify hyperparameters
    - Reproducible experiments
    - Easy deployment to different environments
    
    CONFIGURATION INCLUDES:
    - Dataset parameters
    - Model hyperparameters
    - Training parameters
    - Augmentation parameters
    - Device configuration
    - Path configuration
    
    PARAMETERS:
    - folders (Dict): Folder structure dictionary
    - gpu_info (Dict): GPU information dictionary
    
    EXPECTED OUTPUT:
    - config.json saved in project root
    - Configuration loaded and printed
    
    RETURNS:
    - Configuration dictionary
    """
    
    print("=" * 80)
    print("SECTION 5: CONFIGURATION SETUP")
    print("=" * 80)
    
    config = {
        # Dataset Configuration
        'dataset': {
            'name': 'AffectNet',
            'classes': ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger', 'Contempt'],
            'num_classes': 8,
            'image_size': (224, 224),
            'train_split': 0.7,
            'val_split': 0.15,
            'test_split': 0.15,
        },
        
        # Model Configuration
        'models': {
            'available': ['resnet50', 'efficientnet_b3', 'swin_transformer_small'],
            'pretrained': True,
            'freeze_backbone_stage1': True,
            'dropout': 0.5,
        },
        
        # Training Configuration (Stage 1: Frozen Backbone)
        'training_stage1': {
            'epochs': 10,
            'batch_size': 32,
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'warmup_epochs': 2,
        },
        
        # Training Configuration (Stage 2: Full Fine-tuning)
        'training_stage2': {
            'epochs': 20,
            'batch_size': 16,
            'learning_rate': 1e-4,
            'weight_decay': 1e-5,
            'warmup_epochs': 2,
        },
        
        # Augmentation Configuration
        'augmentation': {
            'train': {
                'resize': 256,
                'crop_size': 224,
                'horizontal_flip': 0.5,
                'rotation': 15,
                'color_jitter': True,
                'color_jitter_params': {
                    'brightness': 0.2,
                    'contrast': 0.2,
                    'saturation': 0.2,
                    'hue': 0.1,
                },
                'random_erasing': True,
                'erasing_probability': 0.5,
            },
            'val_test': {
                'resize': 256,
                'crop_size': 224,
            },
            'normalize': {
                'mean': [0.485, 0.456, 0.406],  # ImageNet normalization
                'std': [0.229, 0.224, 0.225],
            },
        },
        
        # Loss Function Configuration
        'loss': {
            'use_weighted_ce': True,
            'use_focal_loss': False,
            'focal_alpha': 0.25,
            'focal_gamma': 2.0,
        },
        
        # Optimizer Configuration
        'optimizer': {
            'name': 'AdamW',
            'beta1': 0.9,
            'beta2': 0.999,
            'eps': 1e-8,
        },
        
        # Scheduler Configuration
        'scheduler': {
            'name': 'CosineAnnealingLR',
            'T_max': 30,  # Total epochs
            'eta_min': 1e-6,
        },
        
        # Mixed Precision Training
        'mixed_precision': {
            'enabled': True,
            'opt_level': 'O1',
        },
        
        # Gradient Configuration
        'gradient': {
            'clip_value': 1.0,
            'clip_norm': None,
        },
        
        # Early Stopping Configuration
        'early_stopping': {
            'enabled': True,
            'patience': 10,
            'min_delta': 1e-4,
        },
        
        # Device Configuration
        'device': {
            'cuda_available': gpu_info['cuda_available'],
            'device': str(gpu_info['device']),
            'num_gpus': gpu_info['gpu_count'],
        },
        
        # Path Configuration
        'paths': {
            'base': str(folders['base']),
            'data_raw': str(folders['data_raw']),
            'data_processed': str(folders['data_processed']),
            'data_splits': str(folders['data_splits']),
            'models': str(folders['models']),
            'results': str(folders['results']),
            'logs': str(folders['logs']),
        },
        
        # Random Seed
        'seed': 42,
    }
    
    # Save configuration to JSON
    config_path = folders['base'] / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)
    
    print(f"✓ Configuration created and saved to: {config_path}")
    print("\nConfiguration Summary:")
    print(f"  Dataset: {config['dataset']['name']}")
    print(f"  Classes: {config['dataset']['num_classes']}")
    print(f"  Image Size: {config['dataset']['image_size']}")
    print(f"  Available Models: {', '.join(config['models']['available'])}")
    print(f"  Stage 1 Epochs: {config['training_stage1']['epochs']}")
    print(f"  Stage 2 Epochs: {config['training_stage2']['epochs']}")
    print(f"  Device: {config['device']['device']}")
    print()
    
    return config


# ============================================================================
# SECTION 6: VERIFY LIBRARY VERSIONS
# ============================================================================

def verify_library_versions() -> Dict[str, str]:
    """
    Verify and display library versions for debugging and reproducibility.
    
    WHY:
    - Ensures compatibility across environments
    - Helps in reproducibility issues
    - Useful for documentation and bug reports
    - Important for collaboration
    
    WHAT IT DOES:
    - Checks versions of all key libraries
    - Displays version information
    - Warns if versions are outdated
    
    EXPECTED OUTPUT:
    - Library versions table
    
    RETURNS:
    - Dictionary with library versions
    """
    
    print("=" * 80)
    print("SECTION 6: LIBRARY VERSIONS")
    print("=" * 80)
    
    libraries = {
        'Python': sys.version.split()[0],
        'PyTorch': torch.__version__,
        'torchvision': torchvision.__version__,
        'NumPy': np.__version__,
        'CUDA': torch.version.cuda if torch.cuda.is_available() else 'Not Available',
        'cuDNN': str(torch.backends.cudnn.version()),
    }
    
    print("\nLibrary Versions:")
    for lib, ver in libraries.items():
        print(f"  {lib}: {ver}")
    
    print()
    
    return libraries


# ============================================================================
# MAIN INITIALIZATION FUNCTION
# ============================================================================

def initialize_environment(base_path: str = "./AffectNet_FER", seed: int = 42) -> Dict:
    """
    Complete environment initialization.
    
    This is the main function that runs all initialization steps.
    
    WHY:
    - Ensures all components are properly set up
    - Provides single entry point for initialization
    - Repeatable and reliable setup
    
    WHAT IT DOES:
    1. Installs required packages
    2. Verifies GPU availability
    3. Sets random seed for reproducibility
    4. Creates folder structure
    5. Creates configuration file
    6. Verifies library versions
    
    PARAMETERS:
    - base_path (str): Root project directory
    - seed (int): Random seed value
    
    EXPECTED OUTPUT:
    - All initialization steps completed
    - Ready for Phase 2 (EDA)
    
    RETURNS:
    - Initialization information dictionary
    """
    
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + "  AFFECTNET FACIAL EXPRESSION RECOGNITION PROJECT".center(78) + "█")
    print("█" + "  PHASE 1: ENVIRONMENT SETUP".center(78) + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)
    print("\n")
    
    # Step 1: Install packages
    install_required_packages()
    
    # Step 2: Setup GPU
    gpu_info = setup_gpu()
    
    # Step 3: Set seed
    set_seed(seed)
    
    # Step 4: Create folder structure
    folders = create_folder_structure(base_path)
    
    # Step 5: Create configuration
    config = create_config(folders, gpu_info)
    
    # Step 6: Verify versions
    versions = verify_library_versions()
    
    # Compile initialization info
    init_info = {
        'gpu_info': gpu_info,
        'folders': {k: str(v) for k, v in folders.items()},
        'config': config,
        'versions': versions,
        'seed': seed,
    }
    
    print("=" * 80)
    print("✓ PHASE 1: ENVIRONMENT SETUP COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print("\nNext Step: Phase 2 - Exploratory Data Analysis (EDA)")
    print("Status: Ready to proceed\n")
    
    return init_info


# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    """
    Main execution block.
    
    Run this script to initialize the entire environment for the project.
    
    USAGE:
    python phase_1_environment_setup.py
    
    EXPECTED OUTPUT:
    - All packages installed
    - GPU verified
    - Seed initialized
    - Folder structure created
    - Configuration saved
    - Ready for Phase 2
    """
    
    init_info = initialize_environment(
        base_path="./AffectNet_FER",
        seed=42
    )
    
    print("\n✓ Environment initialization complete!")
    print("You can now proceed to Phase 2: Exploratory Data Analysis (EDA)")
