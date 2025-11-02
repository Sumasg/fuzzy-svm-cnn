"""
Configuration File for Fuzzy SVM-CNN IDS
Contains all hyperparameters and settings with best practices built-in
"""

import os
from dataclasses import dataclass
from typing import Tuple


@dataclass
class DataConfig:
    """Dataset configuration"""
    
    # Data splitting ratios (Best Practice: 70-15-15)
    TRAIN_RATIO: float = 0.70
    VAL_RATIO: float = 0.15
    TEST_RATIO: float = 0.15
    
    # Random seed for reproducibility (Best Practice: Fix seed)
    RANDOM_SEED: int = 42
    
    # Class imbalance handling (Best Practice: Use SMOTE)
    USE_SMOTE: bool = True
    SMOTE_K_NEIGHBORS: int = 5  # Reduced for small minority classes
    
    # Data validation
    MIN_SAMPLES_PER_CLASS: int = 10  # Minimum samples needed per class


@dataclass
class FeatureEngineeringConfig:
    """Feature Engineering Algorithm parameters (Algorithm 1)"""
    
    # Information Gain threshold (Best Practice: 0.01 for filtering)
    IG_THRESHOLD: float = 0.01
    
    # Alpha: Balance between IG and CRF scores (Best Practice: 0.5 for equal weight)
    # Range: [0, 1] where 0 = only IG, 1 = only CRF
    ALPHA: float = 0.5
    
    # Top-K feature selection (Best Practice: Dataset-specific)
    TOP_K_CICIDS: int = 32  # For CICIDS2017
    TOP_K_UNSW: int = 27     # For UNSW-NB15
    
    # Normalization range for min-max scaling
    NORM_RANGE: Tuple[float, float] = (0, 1)
    
    # CRF parameters (for feature ranking)
    CRF_L2_REGULARIZATION: float = 0.1
    CRF_CONVERGENCE_TOL: float = 1e-5
    CRF_MAX_ITERATIONS: int = 100


@dataclass
class FuzzySVMConfig:
    """Fuzzy SVM parameters (Algorithm 1a)"""
    
    # K-means clustering (Best Practice: 2-3x number of classes)
    N_CLUSTERS: int = 10  # Will be adjusted based on dataset
    
    # SVM parameters (Best Practice: Start with these defaults)
    SVM_C: float = 1.0              # Regularization parameter
    SVM_KERNEL: str = 'rbf'         # Kernel type: 'rbf', 'linear', 'poly'
    SVM_GAMMA: str = 'scale'        # Kernel coefficient
    
    # Decision tree for interpretability
    DECISION_TREE_MAX_DEPTH: int = 10
    
    # K-means parameters
    KMEANS_INIT: str = 'k-means++'
    KMEANS_N_INIT: int = 10
    KMEANS_MAX_ITER: int = 300


@dataclass
class CNNConfig:
    """CNN Architecture and Training parameters (Algorithm 2)"""
    
    # Temporal sequence parameters (Best Practice: 10 for network traffic)
    SEQUENCE_LENGTH: int = 10
    SEQUENCE_STRIDE: int = 5  # Overlap between sequences
    
    # Architecture (Best Practice: Progressive depth increase)
    CONV_FILTERS: Tuple[int, ...] = (64, 128, 256)
    CONV_KERNEL_SIZE: int = 3
    POOL_SIZE: int = 2
    
    # Dropout rates (Best Practice: Prevent overfitting)
    DROPOUT_CONV: float = 0.3
    DROPOUT_DENSE: float = 0.5
    
    # Dense layers
    DENSE_UNITS: Tuple[int, ...] = (128, 64)
    
    # Training parameters (Best Practice: Start conservative)
    EPOCHS: int = 50
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 0.001
    
    # Early stopping (Best Practice: Prevent overfitting)
    EARLY_STOPPING_PATIENCE: int = 10
    REDUCE_LR_PATIENCE: int = 5
    REDUCE_LR_FACTOR: float = 0.5
    MIN_LR: float = 1e-6
    
    # Validation
    VALIDATION_SPLIT: float = 0.15


@dataclass
class EvaluationConfig:
    """Evaluation and metrics configuration"""
    
    # Cross-validation (Best Practice: 5-fold repeated 3 times)
    CV_N_FOLDS: int = 5
    CV_N_REPEATS: int = 3
    
    # Confidence interval
    CONFIDENCE_LEVEL: float = 0.95
    
    # Runtime benchmarking
    RUNTIME_N_RUNS: int = 5
    BATCH_SIZES_TO_TEST: Tuple[int, ...] = (1, 16, 32, 64, 128)
    
    # Real-time requirements (for streaming analysis)
    WINDOW_SIZE_SECONDS: int = 5
    STRIDE_SECONDS: int = 2
    
    # Plotting
    FIGURE_DPI: int = 100
    FIGURE_SIZE_SMALL: Tuple[int, int] = (10, 6)
    FIGURE_SIZE_LARGE: Tuple[int, int] = (12, 8)


@dataclass
class PathConfig:
    """File paths and directories"""
    
    # Base directories
    PROJECT_ROOT: str = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR: str = os.path.join(PROJECT_ROOT, 'data')
    MODELS_DIR: str = os.path.join(PROJECT_ROOT, 'models')
    RESULTS_DIR: str = os.path.join(PROJECT_ROOT, 'results')
    LOGS_DIR: str = os.path.join(PROJECT_ROOT, 'logs')
    
    # Create directories if they don't exist
    def __post_init__(self):
        for directory in [self.DATA_DIR, self.MODELS_DIR, 
                         self.RESULTS_DIR, self.LOGS_DIR]:
            os.makedirs(directory, exist_ok=True)


class Config:
    """
    Main configuration class combining all configs
    
    Usage:
        config = Config()
        print(config.feature_engineering.TOP_K_CICIDS)
    """
    
    def __init__(self, dataset_type: str = 'cicids2017'):
        """
        Initialize configuration
        
        Args:
            dataset_type: 'cicids2017' or 'unsw-nb15'
        """
        self.dataset_type = dataset_type.lower()
        
        # Initialize all configuration sections
        self.data = DataConfig()
        self.feature_engineering = FeatureEngineeringConfig()
        self.fuzzy_svm = FuzzySVMConfig()
        self.cnn = CNNConfig()
        self.evaluation = EvaluationConfig()
        self.paths = PathConfig()
        
        # Adjust dataset-specific parameters
        self._adjust_for_dataset()
    
    def _adjust_for_dataset(self):
        """Adjust parameters based on dataset type (Best Practice)"""
        if self.dataset_type == 'cicids2017':
            self.feature_engineering.TOP_K_CICIDS = 32
        elif self.dataset_type == 'unsw-nb15':
            self.feature_engineering.TOP_K_CICIDS = 27
    
    def get_top_k(self) -> int:
        """Get appropriate top-K value for current dataset"""
        if self.dataset_type == 'cicids2017':
            return self.feature_engineering.TOP_K_CICIDS
        elif self.dataset_type == 'unsw-nb15':
            return self.feature_engineering.TOP_K_UNSW
        else:
            return 30  # Default
    
    def print_config(self):
        """Print current configuration"""
        print("=" * 80)
        print(f"CONFIGURATION FOR {self.dataset_type.upper()}")
        print("=" * 80)
        
        print("\n[Data Configuration]")
        print(f"  Train/Val/Test Split: {self.data.TRAIN_RATIO}/{self.data.VAL_RATIO}/{self.data.TEST_RATIO}")
        print(f"  Random Seed: {self.data.RANDOM_SEED}")
        print(f"  Use SMOTE: {self.data.USE_SMOTE}")
        
        print("\n[Feature Engineering]")
        print(f"  Top-K Features: {self.get_top_k()}")
        print(f"  IG Threshold: {self.feature_engineering.IG_THRESHOLD}")
        print(f"  Alpha (IG/CRF balance): {self.feature_engineering.ALPHA}")
        
        print("\n[Fuzzy SVM]")
        print(f"  N Clusters: {self.fuzzy_svm.N_CLUSTERS}")
        print(f"  SVM C: {self.fuzzy_svm.SVM_C}")
        print(f"  Kernel: {self.fuzzy_svm.SVM_KERNEL}")
        
        print("\n[CNN]")
        print(f"  Sequence Length: {self.cnn.SEQUENCE_LENGTH}")
        print(f"  Epochs: {self.cnn.EPOCHS}")
        print(f"  Batch Size: {self.cnn.BATCH_SIZE}")
        print(f"  Conv Filters: {self.cnn.CONV_FILTERS}")
        
        print("\n[Evaluation]")
        print(f"  CV Folds: {self.evaluation.CV_N_FOLDS}")
        print(f"  CV Repeats: {self.evaluation.CV_N_REPEATS}")
        
        print("\n" + "=" * 80)


# Create default config instance
default_config = Config()


# Best Practices Tips Dictionary
BEST_PRACTICES = {
    'data_splitting': """
    - Use 70-15-15 split for training/validation/test
    - Always stratify by class labels
    - Never use test set for hyperparameter tuning
    """,
    
    'class_imbalance': """
    - Apply SMOTE only to training set (never to test set)
    - Use k_neighbors=5 or less for small minority classes
    - Consider class weights in loss function
    """,
    
    'feature_selection': """
    - Start with IG threshold of 0.01
    - Use alpha=0.5 for equal IG/CRF weight
    - CICIDS2017: top_k=32, UNSW-NB15: top_k=27
    """,
    
    'fuzzy_svm': """
    - Set n_clusters to 2-3x number of classes
    - Start with C=1.0, tune if needed
    - Use 'rbf' kernel for non-linear patterns
    """,
    
    'cnn_training': """
    - Use early stopping to prevent overfitting
    - Start with batch_size=32, increase if memory allows
    - Use dropout (0.3 for conv, 0.5 for dense)
    - Reduce LR on plateau
    """,
    
    'evaluation': """
    - Report confidence intervals (95% CI)
    - Use 5-fold CV repeated 3 times (15 runs total)
    - Test statistical significance with paired t-test
    - Report both macro and micro-average metrics
    """,
    
    'runtime': """
    - Profile at multiple batch sizes
    - Test streaming vs batch processing
    - Report latency in ms per sample
    - Verify real-time capability (< 2s for 5s window)
    """
}


if __name__ == '__main__':
    """Test configuration"""
    print("Testing configuration...")
    
    # Create config for CICIDS2017
    config = Config(dataset_type='cicids2017')
    config.print_config()
    
    print("\n\n📚 BEST PRACTICES:")
    for category, tips in BEST_PRACTICES.items():
        print(f"\n{category.upper().replace('_', ' ')}:{tips}")
    
    print("\n✓ Configuration module loaded successfully!")