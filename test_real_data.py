"""
Quick Test Script for CICIDS2017 Real Data
Run this after downloading CICIDS2017 dataset
"""

import os
import sys
import argparse

def main():
    """Main test function"""
    
    parser = argparse.ArgumentParser(description='Test with CICIDS2017 data')
    parser.add_argument('--file', type=str, help='Path to CICIDS2017 CSV file')
    parser.add_argument('--folder', type=str, default='data', help='Folder containing CSV files')
    args = parser.parse_args()
    
    print("=" * 80)
    print("FUZZY SVM-CNN IDS - TESTING WITH REAL CICIDS2017 DATA")
    print("=" * 80)
    
    # Import modules
    try:
        from config import Config
        from utils import Logger, validate_data, print_system_info
        from data_loader import CICIDS2017Loader
        from feature_engineering import FeatureEngineeringAlgorithm
        print("✅ All modules imported successfully")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("\nMake sure all files are in the same directory:")
        print("  - config.py")
        print("  - utils.py")
        print("  - data_loader.py")
        print("  - feature_engineering.py")
        sys.exit(1)
    
    # Print system info
    print_system_info()
    
    # Initialize
    config = Config(dataset_type='cicids2017')
    logger = Logger(experiment_name='cicids2017_real_test')
    
    # Find data file
    if args.file:
        # Use provided file
        filepath = args.file
        if not os.path.exists(filepath):
            print(f"❌ File not found: {filepath}")
            sys.exit(1)
    else:
        # Search in folder
        if not os.path.exists(args.folder):
            print(f"❌ Folder not found: {args.folder}")
            print(f"\nCreating '{args.folder}' folder...")
            os.makedirs(args.folder, exist_ok=True)
        
        # Find CSV files
        csv_files = [f for f in os.listdir(args.folder) if f.endswith('.csv')]
        
        if not csv_files:
            print(f"\n❌ No CSV files found in '{args.folder}' folder")
            print("\n📥 TO GET CICIDS2017 DATASET:")
            print("\n1. Download from:")
            print("   https://www.unb.ca/cic/datasets/ids-2017.html")
            print("   OR")
            print("   https://www.kaggle.com/datasets/cicdataset/cicids2017")
            print(f"\n2. Place CSV file(s) in the '{args.folder}' folder")
            print("\n3. Run this script again:")
            print(f"   python test_real_data.py")
            print("\n   OR specify file directly:")
            print("   python test_real_data.py --file path/to/file.csv")
            sys.exit(1)
        
        filepath = os.path.join(args.folder, csv_files[0])
        print(f"\n✅ Found CSV file: {csv_files[0]}")
        
        if len(csv_files) > 1:
            print(f"   (Found {len(csv_files)} files, using first one)")
    
    # Load data
    print("\n" + "=" * 80)
    print("STEP 1: LOADING CICIDS2017 DATA")
    print("=" * 80)
    
    try:
        loader = CICIDS2017Loader(config=config, logger=logger)
        X, y, feature_names, class_names = loader.load_and_preprocess(filepath)
    except Exception as e:
        print(f"\n❌ Error loading data: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Validate
    print("\n" + "=" * 80)
    print("STEP 2: DATA VALIDATION")
    print("=" * 80)
    validation = validate_data(X, y, feature_names, class_names)
    
    if not validation['valid']:
        print("\n⚠️  Data validation found errors!")
        for error in validation['errors']:
            print(f"  - {error}")
    
    # Sample data if too large
    if X.shape[0] > 100000:
        print(f"\n⚠️  Dataset is large ({X.shape[0]:,} samples)")
        print("   Using 100,000 samples for faster testing...")
        from sklearn.model_selection import train_test_split
        X, _, y, _ = train_test_split(X, y, train_size=100000, 
                                      stratify=y, random_state=42)
        print(f"   Sampled: {X.shape[0]:,} samples")
    
    # Apply Feature Engineering
    print("\n" + "=" * 80)
    print("STEP 3: FEATURE ENGINEERING (ALGORITHM 1)")
    print("=" * 80)
    
    try:
        fea = FeatureEngineeringAlgorithm(config=config, logger=logger)
        X_selected, selected_features = fea.fit_transform(X, y, feature_names)
    except Exception as e:
        print(f"\n❌ Error in feature engineering: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Results
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    
    print(f"\n📊 Dataset Information:")
    print(f"  Total samples: {X.shape[0]:,}")
    print(f"  Original features: {X.shape[1]}")
    print(f"  Selected features: {X_selected.shape[1]}")
    print(f"  Feature reduction: {(1 - X_selected.shape[1]/X.shape[1])*100:.1f}%")
    print(f"  Classes: {len(class_names)}")
    
    print(f"\n📈 Class Distribution:")
    for i, name in enumerate(class_names):
        count = (y == i).sum()
        print(f"  {name}: {count:,} ({count/len(y)*100:.1f}%)")
    
    # Save rankings
    output_file = 'cicids2017_feature_rankings.csv'
    fea.save_rankings(output_file)
    
    print(f"\n💾 Feature rankings saved to: {output_file}")
    
    # Display top features
    print("\n" + "=" * 80)
    print("TOP-15 SELECTED FEATURES")
    print("=" * 80)
    rankings = fea.get_feature_rankings()
    print("\n" + rankings.head(15).to_string(index=False))
    
    print("\n" + "=" * 80)
    print("✅ TEST COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    
    print("\nNext steps:")
    print("  1. Review the selected features in 'cicids2017_feature_rankings.csv'")
    print("  2. Proceed to train Fuzzy SVM (Step 6)")
    print("  3. Then train CNN (Step 7)")
    print("  4. Evaluate performance (Step 8)")
    
    return X_selected, y, selected_features, class_names


if __name__ == '__main__':
    main()