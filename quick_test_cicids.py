"""
Windows-Compatible Test for CICIDS2017
Handles case-insensitive paths and Windows file systems
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

def find_cicids_files_windows():
    """Find CICIDS2017 files on Windows (case-insensitive)"""
    
    print("=" * 80)
    print("SEARCHING FOR CICIDS2017 FILES (Windows)")
    print("=" * 80)
    
    # Get current directory
    current_dir = Path.cwd()
    print(f"\nCurrent directory: {current_dir}")
    
    # Search patterns (case-insensitive on Windows)
    search_dirs = [
        current_dir / 'data' / 'CICIDS2017',
        current_dir / 'data' / 'cicids2017',
        current_dir / 'data',
        current_dir / 'CICIDS2017',
        current_dir / 'cicids2017'
    ]
    
    all_files = []
    
    for search_dir in search_dirs:
        if search_dir.exists() and search_dir.is_dir():
            print(f"\n✓ Found directory: {search_dir}")
            csv_files = list(search_dir.glob('*.csv'))
            
            # Filter valid CICIDS files
            for csv_file in csv_files:
                basename = csv_file.name.lower()
                
                # Exclude output files
                if any(kw in basename for kw in ['ranking', 'output', 'test_', 'result']):
                    continue
                
                # Check size (should be > 1 MB for real data)
                size = csv_file.stat().st_size
                if size > 1024 * 1024:  # > 1 MB
                    all_files.append(str(csv_file))
                    size_gb = size / (1024**3)
                    print(f"  → {csv_file.name} ({size_gb:.2f} GB)")
    
    if not all_files:
        print("\n❌ No CICIDS2017 CSV files found!")
        print("\nSearched in:")
        for d in search_dirs:
            print(f"  - {d}")
        
        print("\n📁 Please verify your folder structure:")
        print("   Your path: D:\\FuzzySVMCNN\\Code_FuzzySVMCNN\\fuzzy-svm-cnn-ids\\data\\CICIDS2017\\")
        print("   Should contain CSV files like:")
        print("     - Monday-WorkingHours.pcap_ISCX.csv")
        print("     - Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
        
        return None
    
    print(f"\n✅ Total: Found {len(all_files)} valid CICIDS2017 file(s)")
    return all_files


def quick_test_windows():
    """Quick test for Windows with CICIDS2017 data"""
    
    print("\n" + "=" * 80)
    print("FUZZY SVM-CNN IDS: TESTING WITH CICIDS2017 (Windows)")
    print("=" * 80)
    
    # Find files
    files = find_cicids_files_windows()
    if not files:
        print("\n💡 SOLUTION:")
        print("   Run with direct path:")
        print("   python test_real_data.py --folder data\\CICIDS2017")
        print("\n   Or with specific file:")
        print('   python test_real_data.py --file "data\\CICIDS2017\\YourFile.csv"')
        return
    
    # Select smallest file
    file_sizes = [(f, os.path.getsize(f)) for f in files]
    file_sizes.sort(key=lambda x: x[1])
    selected_file = file_sizes[0][0]
    
    print(f"\n→ Using smallest file for testing:")
    print(f"  {os.path.basename(selected_file)}")
    print(f"  Size: {file_sizes[0][1] / (1024**3):.2f} GB")
    
    # Import modules
    print("\n" + "=" * 80)
    print("IMPORTING MODULES")
    print("=" * 80)
    
    try:
        from config import Config
        from utils import Logger, validate_data, Timer
        from data_loader import CICIDS2017Loader
        from feature_engineering import FeatureEngineeringAlgorithm
        print("✅ All modules imported")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("\nMake sure you're in the project directory:")
        print(f"  Current: {os.getcwd()}")
        print(f"  Should contain: config.py, utils.py, data_loader.py, feature_engineering.py")
        return
    
    # Initialize
    config = Config(dataset_type='cicids2017')
    logger = Logger(experiment_name='cicids2017_windows_test')
    
    # Load data
    print("\n" + "=" * 80)
    print("LOADING DATA")
    print("=" * 80)
    
    try:
        with Timer("Data Loading", logger):
            loader = CICIDS2017Loader(config=config, logger=logger)
            X, y, feature_names, class_names = loader.load_and_preprocess(selected_file)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Show info
    print("\n" + "=" * 80)
    print("DATA OVERVIEW")
    print("=" * 80)
    
    print(f"\n📊 Loaded Successfully!")
    print(f"  Samples: {X.shape[0]:,}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Classes: {len(class_names)}")
    
    print(f"\n📈 Class Distribution:")
    for i, name in enumerate(class_names):
        count = (y == i).sum()
        pct = count / len(y) * 100
        bar = '█' * min(50, int(pct))
        print(f"  {name:15s}: {count:8,} ({pct:5.1f}%) {bar}")
    
    # Sample if large
    if X.shape[0] > 50000:
        print(f"\n⚠️  Large dataset ({X.shape[0]:,} samples)")
        print("   Sampling 50,000 for faster testing...")
        
        from sklearn.model_selection import train_test_split
        X, _, y, _ = train_test_split(X, y, train_size=50000, 
                                      stratify=y, random_state=42)
        print(f"   ✅ Using {X.shape[0]:,} samples")
    
    # Feature Engineering
    print("\n" + "=" * 80)
    print("FEATURE ENGINEERING (ALGORITHM 1)")
    print("=" * 80)
    print("\nApplying:")
    print("  ✓ Log transformation (Equation 1)")
    print("  ✓ Min-max normalization (Equation 2)")
    print("  ✓ Information Gain (Equation 3)")
    print("  ✓ CRF ranking (Equations 4-7)")
    print("  ✓ Combined ranking (Equation 8)")
    print("\nProcessing...")
    
    try:
        with Timer("Feature Engineering", logger):
            fea = FeatureEngineeringAlgorithm(config=config, logger=logger)
            X_selected, selected_features = fea.fit_transform(X, y, feature_names)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    
    print(f"\n✅ Success!")
    print(f"\n📊 Summary:")
    print(f"  Original features: {len(feature_names)}")
    print(f"  Selected features: {len(selected_features)}")
    print(f"  Reduction: {(1 - len(selected_features)/len(feature_names))*100:.1f}%")
    
    # Save results
    output_file = 'cicids2017_feature_rankings.csv'
    fea.save_rankings(output_file)
    
    # Show top features
    print("\n" + "=" * 80)
    print("TOP-20 MOST IMPORTANT FEATURES")
    print("=" * 80)
    
    rankings = fea.get_feature_rankings()
    display_df = rankings.head(20).copy()
    
    # Format for display
    display_df['IG_Score'] = display_df['IG_Score'].apply(lambda x: f"{x:.4f}")
    display_df['CRF_Score'] = display_df['CRF_Score'].apply(lambda x: f"{x:.4f}")
    display_df['Combined_Rank'] = display_df['Combined_Rank'].apply(lambda x: f"{x:.4f}")
    
    print("\n" + display_df.to_string(index=False))
    
    # Sample data
    print("\n" + "=" * 80)
    print("SAMPLE TRANSFORMED DATA")
    print("=" * 80)
    print(f"\nShape: {X_selected.shape}")
    print(f"Range: [{X_selected.min():.4f}, {X_selected.max():.4f}]")
    print(f"\nFirst 3 samples, first 5 features:")
    print(X_selected[:3, :5])
    
    # Success
    print("\n" + "=" * 80)
    print("✅ ✅ ✅  TEST COMPLETED SUCCESSFULLY!  ✅ ✅ ✅")
    print("=" * 80)
    
    print("\n🎉 Your CICIDS2017 data works perfectly!")
    print("\n📁 Files created:")
    print(f"  ✓ {output_file}")
    print(f"  ✓ logs\\cicids2017_windows_test.log")
    
    print("\n🚀 Ready for next steps:")
    print("  1. ✅ Feature Engineering - DONE")
    print("  2. 🔄 Fuzzy SVM (Step 6)")
    print("  3. 🔄 CNN (Step 7)")
    print("  4. 🔄 Evaluation (Step 8)")
    
    print("\n💬 Type 'step 6' to continue!")
    
    return X_selected, y, selected_features, class_names


if __name__ == '__main__':
    """Run test"""
    
    print("\n")
    print("*" * 80)
    print("*" + " " * 78 + "*")
    print("*" + "  WINDOWS TEST: CICIDS2017 WITH FUZZY SVM-CNN IDS".center(78) + "*")
    print("*" + " " * 78 + "*")
    print("*" * 80)
    
    try:
        results = quick_test_windows()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n💡 Try running with direct path:")
        print('   python test_real_data.py --file "data\\CICIDS2017\\YourFile.csv"')