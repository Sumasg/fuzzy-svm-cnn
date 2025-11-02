"""
Utility Functions for Fuzzy SVM-CNN IDS
Contains helper functions for data processing, visualization, logging, and validation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import time
import os
import json
from typing import List, Tuple, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Optional imports
try:
    import seaborn as sns
except ImportError:
    sns = None


# ============================================================================
# LOGGING AND PROGRESS TRACKING
# ============================================================================

class Logger:
    """
    Custom logger for experiment tracking
    """
    
    def __init__(self, log_dir: str = 'logs', experiment_name: str = None):
        """
        Initialize logger
        
        Args:
            log_dir: Directory to save logs
            experiment_name: Name of the experiment
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        if experiment_name is None:
            experiment_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.experiment_name = experiment_name
        self.log_file = os.path.join(log_dir, f"{experiment_name}.log")
        self.results_file = os.path.join(log_dir, f"{experiment_name}_results.json")
        
        # Initialize log file
        self._write_header()
    
    def _write_header(self):
        """Write header to log file"""
        with open(self.log_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"FUZZY SVM-CNN IDS EXPERIMENT LOG\n")
            f.write(f"Experiment: {self.experiment_name}\n")
            f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
    
    def log(self, message: str, level: str = 'INFO', print_console: bool = True):
        """
        Log a message
        
        Args:
            message: Message to log
            level: Log level (INFO, WARNING, ERROR, SUCCESS)
            print_console: Whether to print to console
        """
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] [{level}] {message}"
        
        # Write to file
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(log_entry + "\n")
        
        # Print to console
        if print_console:
            if level == 'ERROR':
                print(f"❌ {message}")
            elif level == 'WARNING':
                print(f"⚠️  {message}")
            elif level == 'SUCCESS':
                print(f"✅ {message}")
            else:
                print(f"ℹ️  {message}")
    
    def log_metrics(self, metrics: Dict[str, Any], phase: str = 'train'):
        """Log metrics dictionary"""
        self.log(f"\n{phase.upper()} METRICS:", level='INFO')
        for key, value in metrics.items():
            if isinstance(value, float):
                self.log(f"  {key}: {value:.4f}")
            else:
                self.log(f"  {key}: {value}")
    
    def save_results(self, results: Dict[str, Any]):
        """Save results to JSON file"""
        with open(self.results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=str)
        self.log(f"Results saved to {self.results_file}", level='SUCCESS')


class Timer:
    """Context manager for timing code blocks"""
    
    def __init__(self, name: str = "Operation", logger: Logger = None):
        self.name = name
        self.logger = logger
        self.start_time = None
        self.elapsed = None
    
    def __enter__(self):
        self.start_time = time.time()
        if self.logger:
            self.logger.log(f"Starting: {self.name}")
        else:
            print(f"⏱️  Starting: {self.name}")
        return self
    
    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        msg = f"Completed: {self.name} in {self.elapsed:.2f} seconds"
        if self.logger:
            self.logger.log(msg, level='SUCCESS')
        else:
            print(f"✅ {msg}")


# ============================================================================
# DATA VALIDATION
# ============================================================================

def validate_data(X: np.ndarray, y: np.ndarray, 
                  feature_names: List[str] = None,
                  class_names: List[str] = None) -> Dict[str, Any]:
    """
    Validate input data and return statistics
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Labels (n_samples,)
        feature_names: List of feature names
        class_names: List of class names
    
    Returns:
        Dictionary with validation results and statistics
    """
    print("\n" + "=" * 80)
    print("DATA VALIDATION")
    print("=" * 80)
    
    validation_results = {
        'valid': True,
        'warnings': [],
        'errors': []
    }
    
    # Check shapes
    if X.shape[0] != len(y):
        validation_results['errors'].append(
            f"Shape mismatch: X has {X.shape[0]} samples, y has {len(y)}"
        )
        validation_results['valid'] = False
    
    # Check for NaN or Inf
    nan_count = np.isnan(X).sum()
    inf_count = np.isinf(X).sum()
    
    if nan_count > 0:
        validation_results['warnings'].append(
            f"Found {nan_count} NaN values in features"
        )
    
    if inf_count > 0:
        validation_results['warnings'].append(
            f"Found {inf_count} Inf values in features"
        )
    
    # Check class distribution
    unique_classes, class_counts = np.unique(y, return_counts=True)
    n_classes = len(unique_classes)
    
    print(f"\n📊 Dataset Statistics:")
    print(f"  Samples: {X.shape[0]:,}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Classes: {n_classes}")
    
    print(f"\n📈 Class Distribution:")
    for cls, count in zip(unique_classes, class_counts):
        class_name = class_names[cls] if class_names else f"Class {cls}"
        percentage = (count / len(y)) * 100
        print(f"  {class_name}: {count:,} ({percentage:.1f}%)")
        
        # Check for severely imbalanced classes
        if percentage < 1.0:
            validation_results['warnings'].append(
                f"Class '{class_name}' has only {percentage:.2f}% of samples"
            )
    
    # Check for duplicate samples
    unique_samples = len(np.unique(X, axis=0))
    if unique_samples < X.shape[0]:
        duplicate_count = X.shape[0] - unique_samples
        validation_results['warnings'].append(
            f"Found {duplicate_count} duplicate samples"
        )
    
    # Feature statistics
    print(f"\n📐 Feature Statistics:")
    print(f"  Mean range: [{X.mean(axis=0).min():.2f}, {X.mean(axis=0).max():.2f}]")
    print(f"  Std range: [{X.std(axis=0).min():.2f}, {X.std(axis=0).max():.2f}]")
    
    # Check for constant features
    constant_features = np.where(X.std(axis=0) == 0)[0]
    if len(constant_features) > 0:
        validation_results['warnings'].append(
            f"Found {len(constant_features)} constant features"
        )
    
    # Print warnings and errors
    if validation_results['warnings']:
        print(f"\n⚠️  Warnings ({len(validation_results['warnings'])}):")
        for warning in validation_results['warnings']:
            print(f"  - {warning}")
    
    if validation_results['errors']:
        print(f"\n❌ Errors ({len(validation_results['errors'])}):")
        for error in validation_results['errors']:
            print(f"  - {error}")
    else:
        print(f"\n✅ Data validation passed!")
    
    print("=" * 80)
    
    return validation_results


def check_class_balance(y: np.ndarray, 
                        class_names: List[str] = None,
                        threshold: float = 0.1) -> bool:
    """
    Check if classes are balanced
    
    Args:
        y: Labels
        class_names: Class names
        threshold: Minimum percentage threshold (default: 10%)
    
    Returns:
        True if balanced, False otherwise
    """
    unique_classes, counts = np.unique(y, return_counts=True)
    percentages = counts / len(y)
    
    imbalanced_classes = []
    for cls, pct in zip(unique_classes, percentages):
        if pct < threshold:
            class_name = class_names[cls] if class_names else f"Class {cls}"
            imbalanced_classes.append((class_name, pct * 100))
    
    if imbalanced_classes:
        print(f"\n⚠️  Imbalanced classes detected (< {threshold*100}%):")
        for cls_name, pct in imbalanced_classes:
            print(f"  - {cls_name}: {pct:.2f}%")
        print(f"  💡 Recommendation: Use SMOTE or class weights")
        return False
    
    return True


# ============================================================================
# DATA PREPROCESSING UTILITIES
# ============================================================================

def remove_nan_inf(X: np.ndarray, strategy: str = 'mean') -> np.ndarray:
    """
    Remove NaN and Inf values from data
    
    Args:
        X: Feature matrix
        strategy: How to handle NaN/Inf ('mean', 'median', 'zero')
    
    Returns:
        Cleaned feature matrix
    """
    # Replace Inf with NaN
    X = np.where(np.isinf(X), np.nan, X)
    
    # Handle NaN based on strategy
    if strategy == 'mean':
        col_mean = np.nanmean(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_mean, inds[1])
    elif strategy == 'median':
        col_median = np.nanmedian(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_median, inds[1])
    elif strategy == 'zero':
        X = np.nan_to_num(X, nan=0.0)
    
    return X


def print_split_statistics(X_train: np.ndarray, X_val: np.ndarray, 
                          X_test: np.ndarray, y_train: np.ndarray,
                          y_val: np.ndarray, y_test: np.ndarray,
                          class_names: List[str] = None):
    """Print statistics about train/val/test split"""
    
    print("\n" + "=" * 80)
    print("DATA SPLIT STATISTICS")
    print("=" * 80)
    
    total_samples = len(y_train) + len(y_val) + len(y_test)
    
    print(f"\n📊 Split Sizes:")
    print(f"  Train:      {len(y_train):,} samples ({len(y_train)/total_samples*100:.1f}%)")
    print(f"  Validation: {len(y_val):,} samples ({len(y_val)/total_samples*100:.1f}%)")
    print(f"  Test:       {len(y_test):,} samples ({len(y_test)/total_samples*100:.1f}%)")
    print(f"  Total:      {total_samples:,} samples")
    
    # Class distribution per split
    print(f"\n📈 Class Distribution per Split:")
    
    for split_name, y_split in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
        print(f"\n  {split_name}:")
        unique, counts = np.unique(y_split, return_counts=True)
        for cls, count in zip(unique, counts):
            cls_name = class_names[cls] if class_names else f"Class {cls}"
            print(f"    {cls_name}: {count:,} ({count/len(y_split)*100:.1f}%)")
    
    print("=" * 80)


# ============================================================================
# VISUALIZATION UTILITIES
# ============================================================================

def setup_plotting_style():
    """Set up consistent plotting style"""
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except:
        plt.style.use('default')
    
    if sns is not None:
        sns.set_palette("husl")
    
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10


def plot_class_distribution(y: np.ndarray, class_names: List[str],
                           title: str = 'Class Distribution',
                           save_path: str = None):
    """
    Plot class distribution as bar chart
    
    Args:
        y: Labels
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure (optional)
    """
    unique, counts = np.unique(y, return_counts=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(range(len(unique)), counts, color='steelblue', alpha=0.7)
    ax.set_xlabel('Class', fontweight='bold')
    ax.set_ylabel('Number of Samples', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=14)
    ax.set_xticks(range(len(unique)))
    ax.set_xticklabels([class_names[i] for i in unique], rotation=45, ha='right')
    
    # Add value labels on bars
    for i, (bar, count) in enumerate(zip(bars, counts)):
        height = bar.get_height()
        percentage = (count / len(y)) * 100
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{count:,}\n({percentage:.1f}%)',
               ha='center', va='bottom', fontsize=9)
    
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved to {save_path}")
    
    plt.show()


def plot_feature_importance(feature_scores: Dict[str, float],
                           title: str = 'Feature Importance',
                           top_n: int = 20,
                           save_path: str = None):
    """
    Plot feature importance scores
    
    Args:
        feature_scores: Dictionary mapping feature names to scores
        title: Plot title
        top_n: Number of top features to display
        save_path: Path to save figure (optional)
    """
    # Sort features by score
    sorted_features = sorted(feature_scores.items(), 
                            key=lambda x: x[1], reverse=True)[:top_n]
    
    features, scores = zip(*sorted_features)
    
    fig, ax = plt.subplots(figsize=(10, max(6, len(features) * 0.3)))
    
    y_pos = np.arange(len(features))
    ax.barh(y_pos, scores, color='steelblue', alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel('Importance Score', fontweight='bold')
    ax.set_title(title, fontweight='bold', fontsize=14)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved to {save_path}")
    
    plt.show()


def save_results_summary(results: Dict[str, Any], 
                        filename: str = 'results_summary.txt'):
    """
    Save results summary to text file
    
    Args:
        results: Dictionary containing results
        filename: Output filename
    """
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("FUZZY SVM-CNN IDS - RESULTS SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        for key, value in results.items():
            f.write(f"{key}:\n")
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    f.write(f"  {sub_key}: {sub_value}\n")
            else:
                f.write(f"  {value}\n")
            f.write("\n")
    
    print(f"✅ Results summary saved to {filename}")


# ============================================================================
# PERFORMANCE UTILITIES
# ============================================================================

def format_time(seconds: float) -> str:
    """Format time in human-readable format"""
    if seconds < 60:
        return f"{seconds:.2f} seconds"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f} minutes"
    else:
        hours = seconds / 3600
        return f"{hours:.2f} hours"


def estimate_memory_usage(X: np.ndarray, unit: str = 'MB') -> float:
    """
    Estimate memory usage of array
    
    Args:
        X: NumPy array
        unit: 'B', 'KB', 'MB', or 'GB'
    
    Returns:
        Memory usage in specified unit
    """
    bytes_usage = X.nbytes
    
    units = {'B': 1, 'KB': 1024, 'MB': 1024**2, 'GB': 1024**3}
    return bytes_usage / units[unit.upper()]


def print_system_info():
    """Print system information"""
    import platform
    
    print("\n" + "=" * 80)
    print("SYSTEM INFORMATION")
    print("=" * 80)
    print(f"Platform: {platform.platform()}")
    print(f"Python Version: {platform.python_version()}")
    
    try:
        import psutil
        print(f"CPU Cores: {psutil.cpu_count(logical=False)} physical, "
              f"{psutil.cpu_count(logical=True)} logical")
        
        memory = psutil.virtual_memory()
        print(f"RAM: {memory.total / (1024**3):.1f} GB total, "
              f"{memory.available / (1024**3):.1f} GB available")
    except ImportError:
        import os
        print(f"CPU Cores: {os.cpu_count()} logical (psutil not available for detailed info)")
        print("RAM: Information not available (psutil not installed)")
    
    # Check GPU availability
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"GPU: {len(gpus)} device(s) available")
            for gpu in gpus:
                print(f"  - {gpu.name}")
        else:
            print("GPU: Not available (using CPU)")
    except:
        print("GPU: Could not detect")
    
    print("=" * 80)


# ============================================================================
# TESTING UTILITIES
# ============================================================================

def test_utils():
    """Test utility functions"""
    print("\n🧪 Testing utility functions...\n")
    
    # Test Logger
    logger = Logger(log_dir='logs', experiment_name='test_run')
    logger.log("Test message", level='INFO')
    logger.log("Test success", level='SUCCESS')
    logger.log("Test warning", level='WARNING')
    print("✅ Logger test passed\n")
    
    # Test Timer
    with Timer("Test operation", logger):
        time.sleep(1)
    print("✅ Timer test passed\n")
    
    # Test data validation
    X_test = np.random.randn(100, 10)
    y_test = np.random.randint(0, 3, 100)
    
    validation_results = validate_data(X_test, y_test, 
                                      class_names=['Class0', 'Class1', 'Class2'])
    print("✅ Data validation test passed\n")
    
    # Test plotting style
    setup_plotting_style()
    print("✅ Plotting style test passed\n")
    
    # Test system info
    print_system_info()
    print("✅ System info test passed\n")
    
    print("✅ All utility tests passed!")


if __name__ == '__main__':
    """Test all utility functions"""
    test_utils()