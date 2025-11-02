"""
Test Fuzzy SVM with Real CICIDS2017 Data and Selected 32 Features
This uses the actual features selected by the Feature Engineering Algorithm
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pathlib import Path

from config import Config
from utils import Logger, Timer, validate_data
from data_loader import CICIDS2017Loader
from feature_engineering import FeatureEngineeringAlgorithm
from fuzzy_svm import FuzzySVM


def test_fuzzy_svm_with_cicids2017():
    """
    Complete test of Fuzzy SVM with real CICIDS2017 data
    Uses the 32 selected features from Feature Engineering
    """
    
    print("\n" + "=" * 80)
    print("TESTING FUZZY SVM WITH REAL CICIDS2017 DATA (32 SELECTED FEATURES)")
    print("=" * 80)
    
    # Initialize
    config = Config(dataset_type='cicids2017')
    logger = Logger(experiment_name='fuzzy_svm_cicids2017')
    
    # ========================================================================
    # STEP 1: LOAD CICIDS2017 DATA
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 1: LOADING CICIDS2017 DATA")
    print("=" * 80)
    
    # Find CICIDS2017 file
    data_dir = Path('data/CICIDS2017')
    if not data_dir.exists():
        data_dir = Path('data/cicids2017')
    
    if not data_dir.exists():
        print("\nError: CICIDS2017 data folder not found!")
        print("Please ensure data is in: data/CICIDS2017/")
        return
    
    # Find CSV files
    csv_files = list(data_dir.glob('*.csv'))
    # Filter out output files
    csv_files = [f for f in csv_files if 'ranking' not in f.name.lower() 
                 and 'feature' not in f.name.lower() 
                 and 'selected' not in f.name.lower()]
    
    if not csv_files:
        print("\nError: No CICIDS2017 CSV files found!")
        return
    
    # Use smallest file for faster testing
    file_sizes = [(f, f.stat().st_size) for f in csv_files]
    file_sizes.sort(key=lambda x: x[1])
    selected_file = str(file_sizes[0][0])
    
    print(f"\nUsing file: {Path(selected_file).name}")
    print(f"Size: {file_sizes[0][1] / (1024**3):.2f} GB")
    
    # Load data
    with Timer("Data loading", logger):
        loader = CICIDS2017Loader(config=config, logger=logger)
        X, y, feature_names, class_names = loader.load_and_preprocess(selected_file)
    
    print(f"\nLoaded:")
    print(f"  Samples: {X.shape[0]:,}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Classes: {len(class_names)}")
    
    # Sample if too large
    if X.shape[0] > 50000:
        print(f"\nDataset is large, sampling 50,000 samples...")
        X, _, y, _ = train_test_split(X, y, train_size=50000, 
                                      stratify=y, random_state=42)
        print(f"Using {X.shape[0]:,} samples")
    
    # ========================================================================
    # STEP 2: APPLY FEATURE ENGINEERING (GET 32 FEATURES)
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 2: APPLYING FEATURE ENGINEERING (ALGORITHM 1)")
    print("=" * 80)
    print("Selecting 32 most important features...")
    
    with Timer("Feature Engineering", logger):
        fea = FeatureEngineeringAlgorithm(config=config, logger=logger)
        X_selected, selected_features = fea.fit_transform(X, y, feature_names)
    
    print(f"\nFeature Engineering Results:")
    print(f"  Original features: {X.shape[1]}")
    print(f"  Selected features: {len(selected_features)}")
    print(f"  Reduction: {(1 - len(selected_features)/X.shape[1])*100:.1f}%")
    
    print(f"\nTop-10 Selected Features:")
    rankings = fea.get_feature_rankings()
    for idx, row in rankings.head(10).iterrows():
        print(f"  {idx+1}. {row['Feature']}")
    
    # ========================================================================
    # STEP 3: SPLIT DATA (70-15-15)
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 3: SPLITTING DATA (70% Train, 15% Val, 15% Test)")
    print("=" * 80)
    
    # First split: 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_selected, y, test_size=0.30, random_state=42, stratify=y
    )
    
    # Second split: 15% validation, 15% test (from 30% temp)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    
    print(f"\nData splits:")
    print(f"  Train: {X_train.shape[0]:,} samples ({X_train.shape[0]/X_selected.shape[0]*100:.1f}%)")
    print(f"  Val:   {X_val.shape[0]:,} samples ({X_val.shape[0]/X_selected.shape[0]*100:.1f}%)")
    print(f"  Test:  {X_test.shape[0]:,} samples ({X_test.shape[0]/X_selected.shape[0]*100:.1f}%)")
    
    print(f"\nClass distribution in training set:")
    for i, name in enumerate(class_names):
        count = (y_train == i).sum()
        print(f"  {name}: {count:,} ({count/len(y_train)*100:.1f}%)")
    
    # ========================================================================
    # STEP 4: TRAIN FUZZY SVM (ALGORITHM 1a)
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 4: TRAINING FUZZY SVM (ALGORITHM 1a)")
    print("=" * 80)
    print("This will:")
    print("  1. Apply K-means clustering")
    print("  2. Calculate fuzzy memberships (Equation 9)")
    print("  3. Train weighted SVM (Equation 11)")
    print("  4. Build decision tree for interpretability")
    print("\nTraining...")
    
    # Initialize Fuzzy SVM
    fsvm = FuzzySVM(config=config, logger=logger)
    
    # Train on the 32 selected features
    with Timer("Fuzzy SVM Training", logger):
        fsvm.fit(X_train, y_train)
    
    # ========================================================================
    # STEP 5: EVALUATION
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 5: EVALUATION ON VALIDATION SET")
    print("=" * 80)
    
    # Predict on validation set
    with Timer("Validation prediction", logger):
        y_val_pred = fsvm.predict(X_val)
        y_val_proba = fsvm.predict_proba(X_val)
    
    # Calculate metrics
    val_accuracy = accuracy_score(y_val, y_val_pred)
    
    print(f"\nValidation Results:")
    print(f"  Accuracy: {val_accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_val, y_val_pred, 
                               target_names=class_names,
                               zero_division=0))
    
    # Confusion Matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_val, y_val_pred)
    print(cm)
    
    # ========================================================================
    # STEP 6: TEST SET EVALUATION
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 6: FINAL EVALUATION ON TEST SET")
    print("=" * 80)
    
    with Timer("Test prediction", logger):
        y_test_pred = fsvm.predict(X_test)
        y_test_proba = fsvm.predict_proba(X_test)
    
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    print(f"\nTest Results:")
    print(f"  Accuracy: {test_accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred,
                               target_names=class_names,
                               zero_division=0))
    
    # ========================================================================
    # STEP 7: FUZZY MEMBERSHIP ANALYSIS
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 7: FUZZY MEMBERSHIP ANALYSIS")
    print("=" * 80)
    
    # Get fuzzy memberships for test samples
    test_memberships = fsvm.get_fuzzy_memberships(X_test[:10])
    
    print("\nFuzzy memberships for first 10 test samples:")
    print("(Shows confidence of sample belonging to each cluster)")
    print("\nSample | " + " | ".join([f"Cluster_{i}" for i in range(test_memberships.shape[1])]))
    print("-" * (10 + test_memberships.shape[1] * 13))
    
    for i, membership in enumerate(test_memberships):
        membership_str = " | ".join([f"{m:>10.4f}" for m in membership])
        actual_class = class_names[y_test[i]]
        pred_class = class_names[y_test_pred[i]]
        correct = "✓" if y_test[i] == y_test_pred[i] else "✗"
        print(f"{i+1:>6} | {membership_str}  ({actual_class} -> {pred_class}) {correct}")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    print(f"\nDataset:")
    print(f"  Total samples processed: {X.shape[0]:,}")
    print(f"  Original features: {X.shape[1]}")
    print(f"  Selected features: {len(selected_features)}")
    print(f"  Classes: {len(class_names)}")
    
    print(f"\nFuzzy SVM Configuration:")
    print(f"  K-means clusters: {fsvm.n_clusters}")
    print(f"  SVM kernel: {fsvm.svm_kernel}")
    print(f"  SVM C: {fsvm.svm_c}")
    
    print(f"\nPerformance:")
    print(f"  Training accuracy: {accuracy_score(y_train, fsvm.predict(X_train)):.4f}")
    print(f"  Validation accuracy: {val_accuracy:.4f}")
    print(f"  Test accuracy: {test_accuracy:.4f}")
    
    print("\n" + "=" * 80)
    print("FUZZY SVM TESTING COMPLETE!")
    print("=" * 80)
    
    print("\nFiles created:")
    print(f"  - logs/fuzzy_svm_cicids2017.log")
    
    print("\nNext steps:")
    print("  1. Review the results above")
    print("  2. Proceed to Step 7: CNN Training (Algorithm 2)")
    print("  3. Then: Complete evaluation with all metrics")
    
    return {
        'fsvm': fsvm,
        'fea': fea,
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'y_test_pred': y_test_pred,
        'y_test_proba': y_test_proba,
        'class_names': class_names,
        'selected_features': selected_features
    }


if __name__ == '__main__':
    """Run test with real CICIDS2017 data"""
    
    print("\n")
    print("*" * 80)
    print("*" + " " * 78 + "*")
    print("*" + "  FUZZY SVM TEST WITH REAL CICIDS2017 DATA (32 FEATURES)".center(78) + "*")
    print("*" + " " * 78 + "*")
    print("*" * 80)
    
    try:
        results = test_fuzzy_svm_with_cicids2017()
        
        if results:
            print("\n" + "=" * 80)
            print("SUCCESS! Fuzzy SVM works perfectly with 32 selected features!")
            print("=" * 80)
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()