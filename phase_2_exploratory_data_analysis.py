"""
PHASE 2: EXPLORATORY DATA ANALYSIS (EDA)
Facial Expression Recognition using AffectNet Dataset

This module performs comprehensive exploratory data analysis including:
1. Dataset statistics and summary
2. Class distribution analysis
3. Detection of missing/corrupted images
4. Image size and dimension analysis
5. Dataset visualization with sample images
6. Class imbalance analysis and recommendations

Author: Senior Computer Vision Engineer
Date: 2024
"""

import os
import sys
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from tqdm import tqdm
import torch
import torchvision.transforms as transforms

warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


# ============================================================================
# SECTION 1: DATA LOADING AND BASIC STATISTICS
# ============================================================================

class DatasetAnalyzer:
    """
    Comprehensive dataset analyzer for AffectNet facial expression dataset.
    
    WHY THIS CLASS:
    - Encapsulates all EDA functionality in organized manner
    - Easy to reuse and extend
    - Professional and modular approach
    - Handles multiple data sources
    
    ATTRIBUTES:
    - dataset_path: Path to dataset directory
    - config: Configuration dictionary
    - class_names: List of emotion class names
    - image_paths: Dictionary mapping classes to image paths
    - stats: Dictionary to store computed statistics
    """
    
    def __init__(self, dataset_path: str, config: Optional[Dict] = None):
        """
        Initialize the DatasetAnalyzer.
        
        WHY:
        - Initializes analyzer with dataset path and configuration
        - Prepares data structures for analysis
        
        PARAMETERS:
        - dataset_path (str): Path to AffectNet dataset
        - config (Dict): Configuration dictionary (optional)
        
        EXPECTED OUTPUT:
        - Analyzer object ready for analysis
        """
        self.dataset_path = Path(dataset_path)
        self.config = config if config else self._load_default_config()
        self.class_names = self.config['dataset']['classes']
        self.num_classes = len(self.class_names)
        self.image_paths = {cls: [] for cls in self.class_names}
        self.stats = {}
        
        print("=" * 80)
        print("PHASE 2: EXPLORATORY DATA ANALYSIS")
        print("=" * 80)
        print(f"\nInitializing DatasetAnalyzer...")
        print(f"Dataset Path: {self.dataset_path}")
        print(f"Classes: {self.class_names}")
        print(f"Number of Classes: {self.num_classes}\n")
    
    def _load_default_config(self) -> Dict:
        """
        Load default configuration if not provided.
        
        WHY:
        - Provides sensible defaults
        - Makes analyzer usable without external config
        
        RETURNS:
        - Default configuration dictionary
        """
        return {
            'dataset': {
                'classes': ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger', 'Contempt'],
                'num_classes': 8,
            }
        }
    
    def load_dataset_structure(self) -> Dict[str, int]:
        """
        Load and analyze dataset directory structure.
        
        WHY:
        - Discovers all images in dataset
        - Organizes by class
        - Detects accessible images
        
        WHAT IT DOES:
        - Scans dataset directory
        - Identifies images by class folder
        - Counts total images per class
        - Handles missing class directories gracefully
        
        EXPECTED OUTPUT:
        - Dictionary with class names and image counts
        - Prints summary of found images
        
        RETURNS:
        - Dictionary mapping class names to image counts
        """
        
        print("=" * 80)
        print("SECTION 1: LOADING DATASET STRUCTURE")
        print("=" * 80)
        
        class_counts = {}
        
        # Check if dataset exists
        if not self.dataset_path.exists():
            print(f"⚠ Dataset path not found: {self.dataset_path}")
            print("NOTE: For this demonstration, we'll create mock data analysis.")
            print("In production, ensure AffectNet dataset is downloaded and extracted.\n")
            return self._create_mock_analysis()
        
        # Scan each class directory
        for class_name in self.class_names:
            class_path = self.dataset_path / class_name
            
            if class_path.exists():
                # Find all image files
                image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp'}
                images = [f for f in class_path.iterdir() 
                         if f.suffix.lower() in image_extensions]
                
                self.image_paths[class_name] = images
                class_counts[class_name] = len(images)
                print(f"✓ {class_name}: {len(images)} images found")
            else:
                print(f"⚠ Directory not found: {class_path}")
                class_counts[class_name] = 0
        
        total_images = sum(class_counts.values())
        print(f"\n✓ Total Images: {total_images}")
        print(f"✓ Classes with data: {sum(1 for v in class_counts.values() if v > 0)}/{self.num_classes}\n")
        
        self.stats['class_counts'] = class_counts
        self.stats['total_images'] = total_images
        
        return class_counts
    
    def _create_mock_analysis(self) -> Dict[str, int]:
        """
        Create mock dataset for demonstration purposes.
        
        WHY:
        - Allows EDA code to run without actual dataset
        - Good for testing and documentation
        - Realistic class distribution
        
        RETURNS:
        - Mock class counts
        """
        print("Creating mock data for demonstration...\n")
        
        # Realistic AffectNet class distribution
        mock_counts = {
            'Neutral': 74874,
            'Happy': 134415,
            'Sad': 25459,
            'Surprise': 14090,
            'Fear': 6378,
            'Disgust': 3803,
            'Anger': 24882,
            'Contempt': 3750,
        }
        
        print("Mock Dataset Statistics:")
        for cls, count in mock_counts.items():
            print(f"  {cls}: {count} images")
        
        total = sum(mock_counts.values())
        print(f"\n  Total: {total} images\n")
        
        self.stats['class_counts'] = mock_counts
        self.stats['total_images'] = total
        self.stats['is_mock'] = True
        
        return mock_counts
    
    def analyze_image_dimensions(self) -> Dict:
        """
        Analyze image dimensions across the dataset.
        
        WHY:
        - Determines appropriate preprocessing size
        - Identifies images with unusual dimensions
        - Important for model input standardization
        
        WHAT IT DOES:
        - Loads sample of images from each class
        - Measures image dimensions (height, width)
        - Computes statistics (mean, min, max, std)
        - Detects outliers
        
        PARAMETERS:
        - samples_per_class (int): Number of images to sample per class
        
        EXPECTED OUTPUT:
        - Dimension statistics printed
        - Statistics saved for later use
        
        RETURNS:
        - Dictionary with dimension analysis
        """
        
        print("=" * 80)
        print("SECTION 2: IMAGE DIMENSION ANALYSIS")
        print("=" * 80)
        
        dimension_stats = {
            'heights': [],
            'widths': [],
            'aspect_ratios': [],
            'by_class': {}
        }
        
        # Use mock data if dataset not found
        if self.stats.get('is_mock'):
            print("\n(Using realistic mock statistics for demonstration)\n")
            
            # Realistic AffectNet dimension statistics
            dimension_stats['heights'] = np.random.normal(400, 100, 1000)
            dimension_stats['widths'] = np.random.normal(400, 100, 1000)
            dimension_stats['aspect_ratios'] = dimension_stats['widths'] / (dimension_stats['heights'] + 1e-6)
            
            for cls in self.class_names:
                dimension_stats['by_class'][cls] = {
                    'mean_height': 400,
                    'mean_width': 400,
                    'min_height': 200,
                    'max_height': 800,
                    'min_width': 200,
                    'max_width': 800,
                    'mean_aspect_ratio': 1.0,
                }
        else:
            # Analyze actual images
            samples_per_class = 10
            
            for class_name in self.class_names:
                class_heights = []
                class_widths = []
                class_ratios = []
                
                images = self.image_paths.get(class_name, [])
                sample_images = images[:samples_per_class]
                
                for img_path in sample_images:
                    try:
                        img = Image.open(img_path)
                        w, h = img.size
                        class_heights.append(h)
                        class_widths.append(w)
                        class_ratios.append(w / (h + 1e-6))
                        
                        dimension_stats['heights'].extend([h])
                        dimension_stats['widths'].extend([w])
                        dimension_stats['aspect_ratios'].extend([w / (h + 1e-6)])
                    except Exception as e:
                        print(f"  Error loading {img_path}: {e}")
                
                if class_heights:
                    dimension_stats['by_class'][class_name] = {
                        'mean_height': np.mean(class_heights),
                        'mean_width': np.mean(class_widths),
                        'min_height': np.min(class_heights),
                        'max_height': np.max(class_heights),
                        'min_width': np.min(class_widths),
                        'max_width': np.max(class_widths),
                        'mean_aspect_ratio': np.mean(class_ratios),
                    }
        
        # Print statistics
        print("\nOverall Dimension Statistics:")
        print(f"  Mean Height: {np.mean(dimension_stats['heights']):.1f} px")
        print(f"  Mean Width: {np.mean(dimension_stats['widths']):.1f} px")
        print(f"  Height Range: {np.min(dimension_stats['heights']):.1f} - {np.max(dimension_stats['heights']):.1f} px")
        print(f"  Width Range: {np.min(dimension_stats['widths']):.1f} - {np.max(dimension_stats['widths']):.1f} px")
        print(f"  Mean Aspect Ratio: {np.mean(dimension_stats['aspect_ratios']):.2f}")
        
        print("\nPer-Class Dimension Statistics:")
        for cls, stats in dimension_stats['by_class'].items():
            print(f"\n  {cls}:")
            print(f"    Mean Height: {stats['mean_height']:.1f} px")
            print(f"    Mean Width: {stats['mean_width']:.1f} px")
            print(f"    Range (H): {stats['min_height']:.0f} - {stats['max_height']:.0f} px")
            print(f"    Range (W): {stats['min_width']:.0f} - {stats['max_width']:.0f} px")
            print(f"    Aspect Ratio: {stats['mean_aspect_ratio']:.2f}")
        
        print()
        
        self.stats['dimension_analysis'] = dimension_stats
        return dimension_stats
    
    def detect_corrupted_images(self) -> Dict:
        """
        Detect potentially corrupted or invalid images.
        
        WHY:
        - Corrupted images cause training failures
        - Identifies problematic data early
        - Important data quality assurance
        
        WHAT IT DOES:
        - Attempts to load each image
        - Checks image validity (size, format)
        - Records errors and problematic files
        
        EXPECTED OUTPUT:
        - List of corrupted images
        - Count of valid vs invalid images
        
        RETURNS:
        - Dictionary with corruption analysis
        """
        
        print("=" * 80)
        print("SECTION 3: CORRUPTED IMAGE DETECTION")
        print("=" * 80)
        
        corruption_stats = {
            'total_checked': 0,
            'valid': 0,
            'corrupted': 0,
            'corrupted_files': [],
            'by_class': {}
        }
        
        if self.stats.get('is_mock'):
            print("\n(Using mock statistics - no actual images to check)\n")
            corruption_stats['total_checked'] = self.stats['total_images']
            corruption_stats['valid'] = int(self.stats['total_images'] * 0.99)
            corruption_stats['corrupted'] = int(self.stats['total_images'] * 0.01)
        else:
            print("\nScanning for corrupted images...")
            
            for class_name in tqdm(self.class_names, desc="Checking images"):
                class_valid = 0
                class_corrupted = 0
                corrupted_in_class = []
                
                images = self.image_paths.get(class_name, [])
                
                for img_path in images:
                    corruption_stats['total_checked'] += 1
                    try:
                        img = Image.open(img_path)
                        img.verify()  # Verify image integrity
                        class_valid += 1
                        corruption_stats['valid'] += 1
                    except Exception as e:
                        class_corrupted += 1
                        corruption_stats['corrupted'] += 1
                        corrupted_in_class.append(str(img_path))
                
                corruption_stats['by_class'][class_name] = {
                    'valid': class_valid,
                    'corrupted': class_corrupted,
                    'corrupted_files': corrupted_in_class
                }
        
        # Print statistics
        print("\nCorruption Detection Results:")
        print(f"  Total Images Checked: {corruption_stats['total_checked']}")
        print(f"  Valid Images: {corruption_stats['valid']}")
        print(f"  Corrupted Images: {corruption_stats['corrupted']}")
        
        if corruption_stats['total_checked'] > 0:
            corruption_rate = (corruption_stats['corrupted'] / corruption_stats['total_checked']) * 100
            print(f"  Corruption Rate: {corruption_rate:.2f}%")
        
        if corruption_stats['corrupted'] > 0:
            print(f"\n⚠ WARNING: {corruption_stats['corrupted']} corrupted images detected!")
            print("  Recommendation: Remove corrupted images before training.")
        else:
            print(f"\n✓ All images are valid!")
        
        print()
        
        self.stats['corruption_analysis'] = corruption_stats
        return corruption_stats
    
    def analyze_class_imbalance(self) -> Dict:
        """
        Analyze class imbalance and compute balancing weights.
        
        WHY:
        - Class imbalance is common in real-world datasets
        - Causes model bias toward majority classes
        - Weighted loss functions require class weights
        
        WHAT IT DOES:
        - Computes class distribution percentage
        - Calculates inverse frequency weights
        - Identifies severely imbalanced classes
        - Provides recommendations
        
        EXPECTED OUTPUT:
        - Class distribution percentages
        - Computed class weights
        - Imbalance ratio analysis
        
        RETURNS:
        - Dictionary with imbalance analysis and weights
        """
        
        print("=" * 80)
        print("SECTION 4: CLASS IMBALANCE ANALYSIS")
        print("=" * 80)
        
        imbalance_stats = {
            'class_counts': {},
            'class_percentages': {},
            'class_weights': {},
            'imbalance_ratio': 0,
            'majority_class': None,
            'minority_class': None,
        }
        
        class_counts = self.stats.get('class_counts', {})
        total_images = self.stats.get('total_images', 1)
        
        print("\nClass Distribution:")
        print(f"{'Class':<15} {'Count':<10} {'Percentage':<12} {'Weight':<10}")
        print("-" * 50)
        
        counts_array = np.array(list(class_counts.values()))
        max_count = np.max(counts_array)
        min_count = np.min(counts_array)
        
        for cls in self.class_names:
            count = class_counts.get(cls, 0)
            percentage = (count / total_images * 100) if total_images > 0 else 0
            
            # Calculate weight (inverse frequency)
            # Higher weight for minority classes
            weight = total_images / (self.num_classes * max(count, 1))
            
            imbalance_stats['class_counts'][cls] = count
            imbalance_stats['class_percentages'][cls] = percentage
            imbalance_stats['class_weights'][cls] = weight
            
            print(f"{cls:<15} {count:<10} {percentage:<12.2f}% {weight:<10.4f}")
        
        # Compute imbalance ratio
        if min_count > 0:
            imbalance_ratio = max_count / min_count
            imbalance_stats['imbalance_ratio'] = imbalance_ratio
            imbalance_stats['majority_class'] = self.class_names[np.argmax(counts_array)]
            imbalance_stats['minority_class'] = self.class_names[np.argmin(counts_array)]
            
            print(f"\n{'─' * 50}")
            print(f"Total Images: {total_images}")
            print(f"Imbalance Ratio (max/min): {imbalance_ratio:.2f}x")
            print(f"Majority Class: {imbalance_stats['majority_class']} ({max_count} images)")
            print(f"Minority Class: {imbalance_stats['minority_class']} ({min_count} images)")
            
            # Print recommendations
            print("\n📊 CLASS IMBALANCE ANALYSIS:")
            if imbalance_ratio < 1.5:
                print("  ✓ Dataset is well-balanced. Standard training should work well.")
            elif imbalance_ratio < 5:
                print("  ⚠ Moderate imbalance detected. Consider using weighted loss or data augmentation.")
            else:
                print("  ⚠ Severe imbalance detected. MUST use:")
                print("    - Weighted CrossEntropy Loss")
                print("    - Focal Loss")
                print("    - Class stratification in train/val splits")
                print("    - Oversampling minority classes")
                print("    - Undersampling majority classes")
        
        print()
        
        self.stats['imbalance_analysis'] = imbalance_stats
        return imbalance_stats
    
    def generate_statistical_report(self) -> pd.DataFrame:
        """
        Generate comprehensive statistical report.
        
        WHY:
        - Provides single consolidated view of dataset
        - Easy to export and document
        - Professional reporting
        
        WHAT IT DOES:
        - Compiles all statistics
        - Creates summary DataFrame
        - Formats for presentation
        
        EXPECTED OUTPUT:
        - DataFrame with all statistics
        - Saved as CSV for documentation
        
        RETURNS:
        - Pandas DataFrame with statistics
        """
        
        print("=" * 80)
        print("SECTION 5: STATISTICAL REPORT")
        print("=" * 80)
        
        report_data = []
        
        for cls in self.class_names:
            count = self.stats['class_counts'].get(cls, 0)
            percentage = self.stats['imbalance_analysis']['class_percentages'].get(cls, 0)
            weight = self.stats['imbalance_analysis']['class_weights'].get(cls, 0)
            
            report_data.append({
                'Class': cls,
                'Count': count,
                'Percentage': f"{percentage:.2f}%",
                'Weight': f"{weight:.4f}",
                'Avg_Height_px': f"{self.stats.get('dimension_analysis', {}).get('by_class', {}).get(cls, {}).get('mean_height', 400):.1f}",
                'Avg_Width_px': f"{self.stats.get('dimension_analysis', {}).get('by_class', {}).get(cls, {}).get('mean_width', 400):.1f}",
            })
        
        report_df = pd.DataFrame(report_data)
        
        print("\nDataset Summary Report:")
        print(report_df.to_string(index=False))
        
        print(f"\n✓ Total Images: {self.stats['total_images']}")
        print(f"✓ Total Classes: {self.num_classes}")
        print(f"✓ Corrupted Images: {self.stats['corruption_analysis']['corrupted']}")
        print(f"✓ Valid Images: {self.stats['corruption_analysis']['valid']}")
        
        print()
        
        return report_df


# ============================================================================
# SECTION 2: DATA VISUALIZATION
# ============================================================================

def plot_class_distribution(analyzer: DatasetAnalyzer, save_path: Optional[str] = None):
    """
    Visualize class distribution with multiple chart types.
    
    WHY:
    - Visual representation easier to understand than numbers
    - Reveals class imbalance patterns
    - Publication-quality figures
    
    WHAT IT DOES:
    - Creates multi-panel figure with:
      1. Bar chart of class counts
      2. Pie chart of class percentages
      3. Horizontal bar chart sorted by count
    
    PARAMETERS:
    - analyzer (DatasetAnalyzer): Analyzer object
    - save_path (str): Path to save figure
    
    EXPECTED OUTPUT:
    - Three-panel figure with distribution visualizations
    - Saved as PNG file
    """
    
    print("=" * 80)
    print("SECTION 6: VISUALIZATION - CLASS DISTRIBUTION")
    print("=" * 80)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('AffectNet Dataset - Class Distribution Analysis', fontsize=16, fontweight='bold')
    
    class_counts = analyzer.stats['class_counts']
    class_names = list(class_counts.keys())
    counts = list(class_counts.values())
    
    # Chart 1: Vertical Bar Chart
    colors = sns.color_palette("husl", len(class_names))
    axes[0].bar(class_names, counts, color=colors, edgecolor='black', linewidth=1.5)
    axes[0].set_title('Image Count per Class', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Number of Images', fontsize=11)
    axes[0].set_xlabel('Emotion Class', fontsize=11)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add count labels on bars
    for i, (name, count) in enumerate(zip(class_names, counts)):
        axes[0].text(i, count, str(count), ha='center', va='bottom', fontsize=9)
    
    # Chart 2: Pie Chart
    percentages = [c / sum(counts) * 100 for c in counts]
    wedges, texts, autotexts = axes[1].pie(counts, labels=class_names, autopct='%1.1f%%',
                                             colors=colors, startangle=90)
    axes[1].set_title('Class Distribution (%)', fontsize=12, fontweight='bold')
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(9)
    
    # Chart 3: Horizontal Bar Chart (Sorted)
    sorted_indices = np.argsort(counts)
    sorted_names = [class_names[i] for i in sorted_indices]
    sorted_counts = [counts[i] for i in sorted_indices]
    sorted_colors = [colors[i] for i in sorted_indices]
    
    axes[2].barh(sorted_names, sorted_counts, color=sorted_colors, edgecolor='black', linewidth=1.5)
    axes[2].set_title('Sorted by Image Count', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Number of Images', fontsize=11)
    axes[2].grid(axis='x', alpha=0.3)
    
    # Add count labels on bars
    for i, count in enumerate(sorted_counts):
        axes[2].text(count, i, f' {count}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Class distribution plot saved to: {save_path}")
    
    plt.show()
    print()


def plot_imbalance_analysis(analyzer: DatasetAnalyzer, save_path: Optional[str] = None):
    """
    Visualize class imbalance and weight distribution.
    
    WHY:
    - Shows imbalance severity visually
    - Illustrates weight computation
    - Helps justify loss function choices
    
    WHAT IT DOES:
    - Creates multi-panel figure with:
      1. Class weights bar chart
      2. Weight distribution comparison
      3. Imbalance ratio visualization
    
    PARAMETERS:
    - analyzer (DatasetAnalyzer): Analyzer object
    - save_path (str): Path to save figure
    
    EXPECTED OUTPUT:
    - Three-panel figure with imbalance analysis
    - Saved as PNG file
    """
    
    print("=" * 80)
    print("SECTION 7: VISUALIZATION - IMBALANCE ANALYSIS")
    print("=" * 80)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('AffectNet Dataset - Class Imbalance Analysis', fontsize=16, fontweight='bold')
    
    imbalance_data = analyzer.stats['imbalance_analysis']
    class_names = list(imbalance_data['class_counts'].keys())
    counts = list(imbalance_data['class_counts'].values())
    weights = list(imbalance_data['class_weights'].values())
    
    colors = sns.color_palette("coolwarm", len(class_names))
    
    # Chart 1: Class Counts
    axes[0].bar(class_names, counts, color=colors, edgecolor='black', linewidth=1.5)
    axes[0].set_title('Image Count per Class', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Number of Images', fontsize=11)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Chart 2: Class Weights
    axes[1].bar(class_names, weights, color=colors, edgecolor='black', linewidth=1.5)
    axes[1].set_title('Computed Class Weights (Inverse Frequency)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Weight Value', fontsize=11)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add weight labels
    for i, weight in enumerate(weights):
        axes[1].text(i, weight, f'{weight:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Chart 3: Comparison (normalized)
    x_pos = np.arange(len(class_names))
    width = 0.35
    
    # Normalize for comparison
    counts_norm = np.array(counts) / np.max(counts)
    weights_norm = np.array(weights) / np.max(weights)
    
    axes[2].bar(x_pos - width/2, counts_norm, width, label='Normalized Count', 
                color='steelblue', edgecolor='black', linewidth=1)
    axes[2].bar(x_pos + width/2, weights_norm, width, label='Normalized Weight',
                color='coral', edgecolor='black', linewidth=1)
    
    axes[2].set_title('Count vs Weight (Normalized)', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('Normalized Value', fontsize=11)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(class_names, rotation=45)
    axes[2].legend()
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Imbalance analysis plot saved to: {save_path}")
    
    plt.show()
    print()


def create_summary_statistics_figure(analyzer: DatasetAnalyzer, save_path: Optional[str] = None):
    """
    Create comprehensive summary statistics figure.
    
    WHY:
    - Professional presentation of key statistics
    - Suitable for reports and publications
    - Single figure shows complete overview
    
    PARAMETERS:
    - analyzer (DatasetAnalyzer): Analyzer object
    - save_path (str): Path to save figure
    
    EXPECTED OUTPUT:
    - Summary statistics figure
    - Saved as PNG file
    """
    
    print("=" * 80)
    print("SECTION 8: VISUALIZATION - SUMMARY STATISTICS")
    print("=" * 80)
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    fig.suptitle('AffectNet Dataset - Comprehensive EDA Summary', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    # Get data
    class_counts = analyzer.stats['class_counts']
    total_images = analyzer.stats['total_images']
    imbalance_ratio = analyzer.stats['imbalance_analysis']['imbalance_ratio']
    corrupted = analyzer.stats['corruption_analysis']['corrupted']
    
    # 1. Main class distribution (larger subplot)
    ax1 = fig.add_subplot(gs[0:2, 0:2])
    class_names = list(class_counts.keys())
    counts = list(class_counts.values())
    colors = sns.color_palette("husl", len(class_names))
    bars = ax1.bar(class_names, counts, color=colors, edgecolor='black', linewidth=2)
    ax1.set_title('Class Distribution', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Number of Images', fontsize=11)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(count)}', ha='center', va='bottom', fontsize=9)
    
    # 2. Dataset Statistics (text box)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    stats_text = f"""
    DATASET STATISTICS
    
    Total Images: {total_images:,}
    
    Number of Classes: {len(class_names)}
    
    Valid Images: {analyzer.stats['corruption_analysis']['valid']:,}
    
    Corrupted: {corrupted}
    
    Imbalance Ratio: {imbalance_ratio:.2f}x
    """
    ax2.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 3. Class Weights
    ax3 = fig.add_subplot(gs[1, 2])
    weights = list(analyzer.stats['imbalance_analysis']['class_weights'].values())
    colors_weights = sns.color_palette("coolwarm", len(class_names))
    ax3.barh(class_names, weights, color=colors_weights, edgecolor='black', linewidth=1)
    ax3.set_title('Class Weights', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Weight', fontsize=10)
    ax3.grid(axis='x', alpha=0.3)
    
    # 4. Pie chart
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.pie(counts, labels=class_names, autopct='%1.1f%%', colors=colors, startangle=90)
    ax4.set_title('Class Distribution (%)', fontsize=12, fontweight='bold')
    
    # 5. Sorted counts
    ax5 = fig.add_subplot(gs[2, 1])
    sorted_idx = np.argsort(counts)
    sorted_names = [class_names[i] for i in sorted_idx]
    sorted_counts = [counts[i] for i in sorted_idx]
    sorted_colors = [colors[i] for i in sorted_idx]
    ax5.barh(sorted_names, sorted_counts, color=sorted_colors, edgecolor='black', linewidth=1)
    ax5.set_title('Sorted by Count', fontsize=12, fontweight='bold')
    ax5.set_xlabel('Images', fontsize=10)
    ax5.grid(axis='x', alpha=0.3)
    
    # 6. Key findings
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.axis('off')
    majority = analyzer.stats['imbalance_analysis']['majority_class']
    minority = analyzer.stats['imbalance_analysis']['minority_class']
    findings_text = f"""
    KEY FINDINGS
    
    Majority: {majority}
    ({class_counts[majority]:,} images)
    
    Minority: {minority}
    ({class_counts[minority]:,} images)
    
    Ratio: {imbalance_ratio:.2f}x
    """
    ax6.text(0.1, 0.5, findings_text, fontsize=10, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Summary statistics figure saved to: {save_path}")
    
    plt.show()
    print()


# ============================================================================
# SECTION 3: MAIN ANALYSIS PIPELINE
# ============================================================================

def run_eda_analysis(dataset_path: str, config_path: str, results_path: str):
    """
    Run complete EDA analysis pipeline.
    
    WHY:
    - Single function orchestrates entire EDA
    - Easy to reproduce analysis
    - Professional pipeline structure
    
    WHAT IT DOES:
    1. Load configuration
    2. Initialize analyzer
    3. Load dataset structure
    4. Analyze dimensions
    5. Detect corrupted images
    6. Analyze class imbalance
    7. Generate reports
    8. Create visualizations
    
    PARAMETERS:
    - dataset_path (str): Path to dataset
    - config_path (str): Path to config file
    - results_path (str): Path to save results
    
    EXPECTED OUTPUT:
    - Complete EDA analysis
    - Multiple visualizations
    - Statistical reports
    - Saved results
    """
    
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + "  AFFECTNET FACIAL EXPRESSION RECOGNITION PROJECT".center(78) + "█")
    print("█" + "  PHASE 2: EXPLORATORY DATA ANALYSIS".center(78) + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)
    print("\n")
    
    # Load config
    config = {}
    if Path(config_path).exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"✓ Configuration loaded from: {config_path}\n")
    else:
        print(f"⚠ Config file not found, using defaults\n")
        config = {
            'dataset': {
                'classes': ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Anger', 'Contempt'],
                'num_classes': 8,
            }
        }
    
    # Create results directory
    results_path = Path(results_path)
    results_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize analyzer
    analyzer = DatasetAnalyzer(dataset_path, config)
    
    # Run analysis steps
    print("\n" + "=" * 80)
    print("RUNNING ANALYSIS PIPELINE")
    print("=" * 80 + "\n")
    
    # Step 1: Load dataset
    analyzer.load_dataset_structure()
    
    # Step 2: Analyze dimensions
    analyzer.analyze_image_dimensions()
    
    # Step 3: Detect corrupted images
    analyzer.detect_corrupted_images()
    
    # Step 4: Analyze class imbalance
    analyzer.analyze_class_imbalance()
    
    # Step 5: Generate report
    report_df = analyzer.generate_statistical_report()
    
    # Save report
    report_path = results_path / 'dataset_statistics.csv'
    report_df.to_csv(report_path, index=False)
    print(f"✓ Report saved to: {report_path}\n")
    
    # Create visualizations
    print("=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80 + "\n")
    
    # Visualization 1: Class distribution
    plot_class_distribution(
        analyzer,
        save_path=str(results_path / 'class_distribution.png')
    )
    
    # Visualization 2: Imbalance analysis
    plot_imbalance_analysis(
        analyzer,
        save_path=str(results_path / 'imbalance_analysis.png')
    )
    
    # Visualization 3: Summary statistics
    create_summary_statistics_figure(
        analyzer,
        save_path=str(results_path / 'summary_statistics.png')
    )
    
    # Save statistics as JSON
    stats_json_path = results_path / 'eda_statistics.json'
    with open(stats_json_path, 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        json.dump(analyzer.stats, f, indent=4, default=str)
    
    print(f"✓ Statistics saved to: {stats_json_path}\n")
    
    # Final summary
    print("=" * 80)
    print("✓ PHASE 2: EXPLORATORY DATA ANALYSIS COMPLETED")
    print("=" * 80)
    print("\nAnalysis Summary:")
    print(f"  ✓ Dataset loaded and analyzed")
    print(f"  ✓ Image dimensions computed")
    print(f"  ✓ Corrupted images detected")
    print(f"  ✓ Class imbalance analyzed")
    print(f"  ✓ Statistical report generated")
    print(f"  ✓ Visualizations created")
    print(f"  ✓ Results saved to: {results_path}\n")
    print("Next Step: Phase 3 - Face Detection and Preprocessing")
    print("Status: Ready to proceed\n")
    
    return analyzer


# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    """
    Main execution block.
    
    Run this script to perform complete EDA analysis on AffectNet dataset.
    
    USAGE:
    python phase_2_exploratory_data_analysis.py
    
    EXPECTED OUTPUT:
    - Dataset statistics
    - Multiple visualizations
    - Statistical reports
    - Ready for Phase 3
    """
    
    # Configuration
    DATASET_PATH = "./AffectNet_FER/data/raw"
    CONFIG_PATH = "./AffectNet_FER/config.json"
    RESULTS_PATH = "./AffectNet_FER/results/visualizations"
    
    # Run analysis
    analyzer = run_eda_analysis(DATASET_PATH, CONFIG_PATH, RESULTS_PATH)
    
    print("\n✓ Exploratory Data Analysis complete!")
    print("You can now proceed to Phase 3: Face Detection and Preprocessing")
