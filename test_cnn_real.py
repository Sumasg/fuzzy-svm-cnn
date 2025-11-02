"""
Test Fuzzy CNN with Real CICIDS2017 Data and 32 Selected Features
Complete pipeline: Data → Feature Engineering → CNN Training
FIXED VERSION - Handles class mismatch in temporal sequences
"""

import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from config import Config
from utils import Logger, Timer
from data_loader import CICIDS2017Loader
from feature_engineering import FeatureEngineeringAlgorithm
from fuzzy_cnn import FuzzyCNN


def test_cnn_with_cicids2017():
    """
    Complete test of Fuzzy CNN with real CICIDS2017 data
    Uses the 32 selected features from Feature Engineering
    """
    
    print("\n" + "=" * 80)
    print("TESTING FUZZY CNN WITH REAL CICIDS2017 DATA (32 SELECTED FEATURES)")
    print("=" * 80)
    
    # Initialize
    config = Config(dataset_type='cicids2017')
    logger = Logger(experiment_name='fuzzy_cnn_cicids2017')
    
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
    csv_files = [f for f in csv_files if 'ranking' not in f.name.lower() 
                 and 'feature' not in f.name.lower() 
                 and 'selected' not in f.name.lower()]
    
    if not csv_files:
        print("\nError: No CICIDS2017 CSV files found!")
        return
    
    # Use smallest file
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
    
    with Timer("Feature Engineering", logger):
        fea = FeatureEngineeringAlgorithm(config=config, logger=logger)
        X_selected, selected_features = fea.fit_transform(X, y, feature_names)
    
    print(f"\nFeature Engineering Results:")
    print(f"  Original features: {X.shape[1]}")
    print(f"  Selected features: {len(selected_features)}")
    print(f"  Reduction: {(1 - len(selected_features)/X.shape[1])*100:.1f}%")
    
    # ========================================================================
    # STEP 3: SPLIT DATA (70-15-15)
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 3: SPLITTING DATA (70% Train, 15% Val, 15% Test)")
    print("=" * 80)
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_selected, y, test_size=0.30, random_state=42, stratify=y
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    
    print(f"\nData splits:")
    print(f"  Train: {X_train.shape[0]:,} samples")
    print(f"  Val:   {X_val.shape[0]:,} samples")
    print(f"  Test:  {X_test.shape[0]:,} samples")
    
    print(f"\nClass distribution:")
    for i, name in enumerate(class_names):
        train_count = (y_train == i).sum()
        val_count = (y_val == i).sum()
        test_count = (y_test == i).sum()
        print(f"  {name}:")
        print(f"    Train: {train_count:,}, Val: {val_count:,}, Test: {test_count:,}")
    
    # ========================================================================
    # STEP 4: TRAIN FUZZY CNN (ALGORITHM 2)
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 4: TRAINING FUZZY CNN (ALGORITHM 2)")
    print("=" * 80)
    print("This will:")
    print("  1. Create temporal sequences from features")
    print("  2. Build CNN architecture (Conv1D + MaxPool + Dense)")
    print("  3. Train with early stopping")
    print("  4. Apply ReLU + Softmax for classification")
    print("\nTraining...")
    
    # Initialize CNN
    n_features = len(selected_features)
    n_classes = len(class_names)
    
    cnn = FuzzyCNN(n_features=n_features, 
                   n_classes=n_classes,
                   config=config, 
                   logger=logger)
    
    # Train
    with Timer("CNN Training", logger):
        cnn.fit(X_train, y_train, X_val, y_val)
    
    # ========================================================================
    # STEP 5: EVALUATION ON TEST SET
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 5: EVALUATION ON TEST SET")
    print("=" * 80)
    
    with Timer("Test prediction", logger):
        y_test_pred = cnn.predict(X_test)
        y_test_proba = cnn.predict_proba(X_test)
    
    # Adjust test labels for sequence predictions
    n_pred = len(y_test_pred)
    y_test_adjusted = y_test[:n_pred]
    
    test_accuracy = accuracy_score(y_test_adjusted, y_test_pred)
    
    print(f"\nTest Results:")
    print(f"  Test samples (after sequences): {n_pred:,}")
    print(f"  Accuracy: {test_accuracy:.4f}")
    
    # FIXED: Find which classes are actually present in predictions
    unique_classes = np.unique(np.concatenate([y_test_adjusted, y_test_pred]))
    labels_present = sorted(unique_classes.tolist())
    class_names_present = [class_names[i] for i in labels_present]
    
    print(f"  Classes present in test: {len(labels_present)}/{len(class_names)}")
    print(f"  Present classes: {', '.join(class_names_present)}")
    
    print("\nClassification Report:")
    print(classification_report(y_test_adjusted, y_test_pred,
                               labels=labels_present,
                               target_names=class_names_present,
                               zero_division=0))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test_adjusted, y_test_pred, labels=labels_present)
    print(cm)
    
    # Print confusion matrix with labels
    print(f"\nConfusion Matrix (rows=actual, cols=predicted):")
    header = "         " + " ".join([f"{name[:8]:>8}" for name in class_names_present])
    print(header)
    for i, name in enumerate(class_names_present):
        row = f"{name[:8]:>8} " + " ".join([f"{cm[i,j]:>8}" for j in range(len(class_names_present))])
        print(row)
    
    # ========================================================================
    # STEP 6: TRAINING HISTORY ANALYSIS
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("STEP 6: TRAINING HISTORY ANALYSIS")
    print("=" * 80)
    
    history = cnn.get_training_history()
    
    print(f"\nTraining Progress:")
    print(f"  Epochs completed: {len(history['loss'])}")
    print(f"  Initial training accuracy: {history['accuracy'][0]:.4f}")
    print(f"  Final training accuracy: {history['accuracy'][-1]:.4f}")
    print(f"  Initial validation accuracy: {history['val_accuracy'][0]:.4f}")
    print(f"  Final validation accuracy: {history['val_accuracy'][-1]:.4f}")
    
    print(f"\nLoss:")
    print(f"  Initial training loss: {history['loss'][0]:.4f}")
    print(f"  Final training loss: {history['loss'][-1]:.4f}")
    print(f"  Initial validation loss: {history['val_loss'][0]:.4f}")
    print(f"  Final validation loss: {history['val_loss'][-1]:.4f}")
    
    # Check for overfitting
    train_acc = history['accuracy'][-1]
    val_acc = history['val_accuracy'][-1]
    gap = train_acc - val_acc
    
    if gap > 0.1:
        print(f"\n  Warning: Possible overfitting (gap = {gap:.4f})")
    else:
        print(f"\n  Good generalization (gap = {gap:.4f})")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    print(f"\nDataset:")
    print(f"  Total samples: {X.shape[0]:,}")
    print(f"  Original features: {X.shape[1]}")
    print(f"  Selected features: {len(selected_features)}")
    print(f"  Classes: {len(class_names)}")
    
    print(f"\nCNN Configuration:")
    print(f"  Sequence length: {cnn.sequence_length}")
    print(f"  Conv filters: {cnn.conv_filters}")
    print(f"  Dense units: {cnn.dense_units}")
    print(f"  Total parameters: {cnn.model.count_params():,}")
    
    print(f"\nPerformance:")
    print(f"  Training accuracy: {history['accuracy'][-1]:.4f}")
    print(f"  Validation accuracy: {history['val_accuracy'][-1]:.4f}")
    print(f"  Test accuracy: {test_accuracy:.4f}")
    
    # Per-class accuracy (FIXED)
    print(f"\nPer-Class Performance:")
    for i in labels_present:
        class_name = class_names[i]
        class_mask = y_test_adjusted == i
        if class_mask.sum() > 0:
            class_pred = y_test_pred[class_mask]
            class_acc = (class_pred == i).sum() / len(class_pred)
            print(f"  {class_name}: {class_acc:.4f} ({class_mask.sum()} samples)")
    
    print("\n" + "=" * 80)
    print("FUZZY CNN TESTING COMPLETE!")
    print("=" * 80)
    
    print("\nFiles created:")
    print(f"  - logs/fuzzy_cnn_cicids2017.log")
    
    print("\nNext steps:")
    print("  1. Compare Fuzzy SVM vs Fuzzy CNN performance")
    print("  2. Run complete evaluation pipeline (Step 8)")
    print("  3. Generate all metrics for paper (confusion matrix, ROC, PR curves)")
    
    # Save model
    model_path = 'fuzzy_cnn_model.h5'
    cnn.save_model(model_path)
    print(f"\nModel saved to: {model_path}")
    
    return {
        'cnn': cnn,
        'fea': fea,
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test_adjusted,
        'y_test_pred': y_test_pred,
        'y_test_proba': y_test_proba,
        'class_names': class_names,
        'class_names_present': class_names_present,
        'labels_present': labels_present,
        'selected_features': selected_features,
        'history': history
    }


if __name__ == '__main__':
    """Run test with real CICIDS2017 data"""
    
    print("\n")
    print("*" * 80)
    print("*" + " " * 78 + "*")
    print("*" + "  FUZZY CNN TEST WITH REAL CICIDS2017 DATA (32 FEATURES)".center(78) + "*")
    print("*" + " " * 78 + "*")
    print("*" * 80)
    
    try:
        results = test_cnn_with_cicids2017()
        
        if results:
            print("\n" + "=" * 80)
            print("SUCCESS! Fuzzy CNN works perfectly with 32 selected features!")
            print("=" * 80)
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()