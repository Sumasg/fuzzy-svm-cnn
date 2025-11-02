"""
Data Loader for CICIDS2017 and UNSW-NB15 Datasets
Handles real intrusion detection datasets with proper preprocessing
"""

import numpy as np
import pandas as pd
import os
from typing import Tuple, List, Dict
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

from config import Config
from utils import Logger, validate_data, check_class_balance


class CICIDS2017Loader:
    """
    Load and preprocess CICIDS2017 dataset
    
    Dataset Info:
    - Source: https://www.unb.ca/cic/datasets/ids-2017.html
    - Contains network traffic captures from Monday to Friday
    - Attack types: DoS, DDoS, Brute Force, XSS, SQL Injection, 
                   Infiltration, Port Scan, Botnet
    """
    
    def __init__(self, config: Config = None, logger: Logger = None):
        """
        Initialize CICIDS2017 loader
        
        Args:
            config: Configuration object
            logger: Logger for tracking
        """
        if config is None:
            config = Config(dataset_type='cicids2017')
        
        self.config = config
        self.logger = logger
        self.label_encoder = LabelEncoder()
        
        # CICIDS2017 specific settings
        self.label_column = ' Label'  # Note: Has leading space!
        
        # Attack type mapping for cleaner labels
        self.attack_mapping = {
            'BENIGN': 'Normal',
            'DoS Hulk': 'DoS',
            'DoS GoldenEye': 'DoS',
            'DoS slowloris': 'DoS',
            'DoS Slowhttptest': 'DoS',
            'DDoS': 'DDoS',
            'PortScan': 'Probe',
            'Bot': 'Botnet',
            'Infiltration': 'Infiltration',
            'Web Attack – Brute Force': 'Web Attack',
            'Web Attack – XSS': 'Web Attack',
            'Web Attack – Sql Injection': 'Web Attack',
            'FTP-Patator': 'Brute Force',
            'SSH-Patator': 'Brute Force',
            'Heartbleed': 'Exploit'
        }
        
        self._log("CICIDS2017 Loader initialized")
    
    def _log(self, message: str, level: str = 'INFO'):
        """Log message"""
        if self.logger:
            self.logger.log(message, level=level)
        else:
            print(f"[{level}] {message}")
    
    def load_csv(self, filepath: str) -> pd.DataFrame:
        """
        Load a single CICIDS2017 CSV file
        
        Args:
            filepath: Path to CSV file
        
        Returns:
            Loaded DataFrame
        """
        self._log(f"Loading file: {filepath}")
        
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']
            df = None
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(filepath, encoding=encoding)
                    self._log(f"Successfully loaded with {encoding} encoding")
                    break
                except UnicodeDecodeError:
                    continue
            
            if df is None:
                raise ValueError(f"Could not load file with any encoding")
            
            self._log(f"Loaded {len(df):,} samples with {len(df.columns)} columns")
            return df
            
        except Exception as e:
            self._log(f"Error loading file: {str(e)}", level='ERROR')
            raise
    
    def preprocess(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        """
        Preprocess CICIDS2017 data
        
        Args:
            df: Raw DataFrame
        
        Returns:
            X: Feature matrix
            y: Encoded labels
            feature_names: List of feature names
            class_names: List of class names
        """
        self._log("\n" + "=" * 80)
        self._log("PREPROCESSING CICIDS2017 DATASET")
        self._log("=" * 80)
        
        # Clean column names
        df.columns = df.columns.str.strip()
        
        # Find label column (might have different names)
        possible_label_cols = ['Label', ' Label', 'label']
        label_col = None
        for col in possible_label_cols:
            if col in df.columns:
                label_col = col
                break
        
        if label_col is None:
            raise ValueError(f"Label column not found! Columns: {df.columns.tolist()}")
        
        self._log(f"Found label column: '{label_col}'")
        
        # Separate features and labels
        X_df = df.drop(label_col, axis=1)
        y_text = df[label_col]
        
        # Clean labels
        y_text = y_text.str.strip()
        
        self._log(f"\nOriginal label distribution:")
        label_counts = y_text.value_counts()
        for label, count in label_counts.items():
            self._log(f"  {label}: {count:,}")
        
        # Map attack types to categories
        self._log("\nMapping attack types to categories...")
        y_text = y_text.map(lambda x: self.attack_mapping.get(x, x))
        
        # Handle non-numeric features
        self._log("\nProcessing features...")
        
        # Identify numeric columns
        numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        if non_numeric_cols:
            self._log(f"Found {len(non_numeric_cols)} non-numeric columns:")
            for col in non_numeric_cols[:10]:  # Show first 10
                self._log(f"  - {col}")
            
            # Try to convert to numeric
            for col in non_numeric_cols:
                try:
                    X_df[col] = pd.to_numeric(X_df[col], errors='coerce')
                except:
                    # If conversion fails, drop the column
                    self._log(f"  Dropping column: {col}", level='WARNING')
                    X_df = X_df.drop(col, axis=1)
        
        # Handle infinite values
        self._log("Handling infinite and NaN values...")
        X_df = X_df.replace([np.inf, -np.inf], np.nan)
        
        # Fill NaN with 0 (or use mean/median)
        nan_counts = X_df.isnull().sum()
        cols_with_nan = nan_counts[nan_counts > 0]
        if len(cols_with_nan) > 0:
            self._log(f"Found NaN values in {len(cols_with_nan)} columns")
            self._log(f"Filling NaN values with 0...")
            X_df = X_df.fillna(0)
        
        # Convert to numpy array
        X = X_df.values
        feature_names = X_df.columns.tolist()
        
        # Encode labels
        self._log("\nEncoding labels...")
        y = self.label_encoder.fit_transform(y_text)
        class_names = list(self.label_encoder.classes_)
        
        self._log(f"\nFinal dataset:")
        self._log(f"  Samples: {X.shape[0]:,}")
        self._log(f"  Features: {X.shape[1]}")
        self._log(f"  Classes: {len(class_names)}")
        
        self._log(f"\nClass mapping:")
        for i, name in enumerate(class_names):
            count = np.sum(y == i)
            self._log(f"  {i} -> {name}: {count:,} ({count/len(y)*100:.1f}%)")
        
        self._log("=" * 80)
        
        return X, y, feature_names, class_names
    
    def load_and_preprocess(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        """
        Load and preprocess in one step
        
        Args:
            filepath: Path to CICIDS2017 CSV file
        
        Returns:
            X, y, feature_names, class_names
        """
        df = self.load_csv(filepath)
        return self.preprocess(df)
    
    def load_multiple_files(self, file_list: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        """
        Load and combine multiple CICIDS2017 files
        
        Args:
            file_list: List of file paths
        
        Returns:
            X, y, feature_names, class_names
        """
        self._log(f"\nLoading {len(file_list)} files...")
        
        dfs = []
        for filepath in file_list:
            df = self.load_csv(filepath)
            dfs.append(df)
        
        # Combine all dataframes
        self._log("Combining files...")
        combined_df = pd.concat(dfs, ignore_index=True)
        self._log(f"Combined dataset: {len(combined_df):,} samples")
        
        return self.preprocess(combined_df)


def download_sample_data(save_dir: str = 'data') -> str:
    """
    Download a sample CICIDS2017 file (if available online)
    Otherwise, provide instructions
    
    Args:
        save_dir: Directory to save data
    
    Returns:
        Path to downloaded file
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "=" * 80)
    print("CICIDS2017 DATASET DOWNLOAD")
    print("=" * 80)
    
    print("\n📥 To get CICIDS2017 dataset:")
    print("\n1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html")
    print("2. Download the CSV files (or use the processed version)")
    print("3. Extract the files to the 'data' folder")
    
    print("\n📁 Dataset files (any one works):")
    print("  - Monday-WorkingHours.pcap_ISCX.csv")
    print("  - Tuesday-WorkingHours.pcap_ISCX.csv")
    print("  - Wednesday-workingHours.pcap_ISCX.csv")
    print("  - Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv")
    print("  - Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv")
    print("  - Friday-WorkingHours-Morning.pcap_ISCX.csv")
    print("  - Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
    print("  - Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv")
    
    print("\n💡 Alternative: Use Kaggle dataset")
    print("  https://www.kaggle.com/datasets/cicdataset/cicids2017")
    
    print("\n" + "=" * 80)
    
    # Check if files already exist
    existing_files = []
    if os.path.exists(save_dir):
        for file in os.listdir(save_dir):
            if file.endswith('.csv'):
                existing_files.append(os.path.join(save_dir, file))
    
    if existing_files:
        print(f"\n✅ Found {len(existing_files)} CSV file(s) in '{save_dir}' folder:")
        for f in existing_files:
            print(f"  - {os.path.basename(f)}")
        return existing_files[0]
    else:
        print(f"\n⚠️  No CSV files found in '{save_dir}' folder")
        print("Please download the dataset manually and place it in the 'data' folder")
        return None


# ============================================================================
# TESTING WITH REAL DATA
# ============================================================================

def test_with_real_cicids2017():
    """Test with real CICIDS2017 dataset"""
    
    print("\n" + "=" * 80)
    print("TESTING FEATURE ENGINEERING WITH REAL CICIDS2017 DATA")
    print("=" * 80)
    
    # Initialize
    from config import Config
    from utils import Logger
    from feature_engineering import FeatureEngineeringAlgorithm
    
    config = Config(dataset_type='cicids2017')
    logger = Logger(experiment_name='cicids2017_feature_engineering')
    
    # Try to find CICIDS2017 data
    sample_file = download_sample_data('data')
    
    if sample_file is None:
        print("\n❌ No CICIDS2017 data found!")
        print("\nPlease download the dataset and run this script again.")
        print("Or provide the file path manually:")
        print("  python test_real_data.py --file path/to/your/cicids2017.csv")
        return
    
    # Load data
    print("\n" + "=" * 80)
    print("LOADING CICIDS2017 DATASET")
    print("=" * 80)
    
    loader = CICIDS2017Loader(config=config, logger=logger)
    X, y, feature_names, class_names = loader.load_and_preprocess(sample_file)
    
    # Validate data
    print("\n")
    validate_data(X, y, feature_names, class_names)
    
    # Check class balance
    check_class_balance(y, class_names)
    
    # Apply Feature Engineering
    print("\n" + "=" * 80)
    print("APPLYING FEATURE ENGINEERING ALGORITHM")
    print("=" * 80)
    
    fea = FeatureEngineeringAlgorithm(config=config, logger=logger)
    X_selected, selected_features = fea.fit_transform(X, y, feature_names)
    
    print(f"\n✅ Feature Engineering completed!")
    print(f"  Original features: {X.shape[1]}")
    print(f"  Selected features: {X_selected.shape[1]}")
    print(f"  Reduction: {(1 - X_selected.shape[1]/X.shape[1])*100:.1f}%")
    
    # Save results
    fea.save_rankings('cicids2017_feature_rankings.csv')
    
    # Show top features
    print("\n" + "=" * 80)
    print("TOP-20 SELECTED FEATURES FOR CICIDS2017")
    print("=" * 80)
    rankings = fea.get_feature_rankings()
    print(rankings.head(20).to_string(index=False))
    
    print("\n✅ TEST COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    
    return X_selected, y, selected_features, class_names


if __name__ == '__main__':
    """Run test with real CICIDS2017 data"""
    
    import sys
    
    # Check if file path provided as argument
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        print(f"Using provided file: {filepath}")
        
        from config import Config
        from utils import Logger
        from feature_engineering import FeatureEngineeringAlgorithm
        
        config = Config(dataset_type='cicids2017')
        logger = Logger(experiment_name='cicids2017_test')
        
        loader = CICIDS2017Loader(config=config, logger=logger)
        X, y, feature_names, class_names = loader.load_and_preprocess(filepath)
        
        # Apply feature engineering
        fea = FeatureEngineeringAlgorithm(config=config, logger=logger)
        X_selected, selected_features = fea.fit_transform(X, y, feature_names)
        
        print(f"\n✅ Processing complete!")
        print(f"Selected {len(selected_features)} features from {len(feature_names)}")
    else:
        test_with_real_cicids2017()