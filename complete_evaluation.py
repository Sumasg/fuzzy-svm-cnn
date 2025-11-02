"""
Complete Evaluation Pipeline for Fuzzy SVM-CNN IDS
Generates all metrics, figures, and tables for research paper
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Optional imports
try:
    import seaborn as sns
except ImportError:
    sns = None
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score
)
from scipy import stats
import time
import warnings
warnings.filterwarnings('ignore')

from config import Config
from utils import Logger, Timer
from data_loader import CICIDS2017Loader
from feature_engineering import FeatureEngineeringAlgorithm
from fuzzy_svm import FuzzySVM
from fuzzy_cnn import FuzzyCNN


class CompleteEvaluator:
    """
    Complete evaluation for Fuzzy SVM-CNN IDS
    Generates all metrics required for journal publication
    """
    
    def __init__(self, class_names, output_dir='results'):
        """
        Initialize evaluator
        
        Args:
            class_names: List of class names
            output_dir: Directory to save results
        """
        self.class_names = class_names
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Setup plotting style
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except:
            plt.style.use('default')
        
        if sns is not None:
            sns.set_palette("husl")
    
    def plot_confusion_matrix(self, y_true, y_pred, labels_present, 
                             class_names_present, title, save_name):
        """Plot confusion matrix with styling"""
        
        cm = confusion_matrix(y_true, y_pred, labels=labels_present)
        
        # Calculate percentages
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot heatmap
        if sns is not None:
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=class_names_present,
                       yticklabels=class_names_present,
                       cbar_kws={'label': 'Count'},
                       ax=ax)
        else:
            im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
            ax.set_xticks(range(len(class_names_present)))
            ax.set_yticks(range(len(class_names_present)))
            ax.set_xticklabels(class_names_present)
            ax.set_yticklabels(class_names_present)
            
            # Add text annotations
            for i in range(len(class_names_present)):
                for j in range(len(class_names_present)):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        
        # Add percentages as text
        for i in range(len(class_names_present)):
            for j in range(len(class_names_present)):
                text = ax.text(j + 0.5, i + 0.7, f'({cm_percent[i, j]:.1f}%)',
                             ha="center", va="center", color="red", fontsize=9)
        
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
        plt.close()
        
        return cm
    
    def plot_roc_curves(self, y_true, y_proba, labels_present,
                       class_names_present, title, save_name):
        """Plot ROC curves for each class"""
        
        # Ensure matching dimensions
        min_len = min(len(y_true), len(y_proba))
        y_true = y_true[:min_len]
        y_proba = y_proba[:min_len]
        
        # Ensure y_proba has correct number of classes
        n_classes = len(labels_present)
        if y_proba.shape[1] != n_classes:
            y_proba_adjusted = np.zeros((len(y_proba), n_classes))
            for i, label in enumerate(labels_present):
                if label < y_proba.shape[1]:
                    y_proba_adjusted[:, i] = y_proba[:, label]
            y_proba = y_proba_adjusted
        
        # Binarize labels
        y_true_bin = np.zeros((len(y_true), n_classes))
        for idx, label in enumerate(labels_present):
            mask = y_true == label
            y_true_bin[mask, idx] = 1
        
        # Calculate ROC curve for each class
        fig, ax = plt.subplots(figsize=(10, 8))
        
        roc_auc = {}
        for i, label in enumerate(labels_present):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc[label] = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, lw=2, 
                   label=f'{class_names_present[i]} (AUC = {roc_auc[label]:.3f})')
        
        # Plot diagonal
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random (AUC = 0.500)')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
        plt.close()
        
        # Calculate macro and micro average
        macro_auc = np.mean(list(roc_auc.values()))
        
        # Micro-average - ensure shapes match
        if y_true_bin.shape == y_proba.shape:
            fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_proba.ravel())
            micro_auc = auc(fpr_micro, tpr_micro)
        else:
            micro_auc = macro_auc
        
        return roc_auc, macro_auc, micro_auc
    
    def plot_pr_curves(self, y_true, y_proba, labels_present,
                      class_names_present, title, save_name):
        """Plot Precision-Recall curves"""
        
        # Ensure matching dimensions
        min_len = min(len(y_true), len(y_proba))
        y_true = y_true[:min_len]
        y_proba = y_proba[:min_len]
        
        # Ensure y_proba has correct number of classes
        n_classes = len(labels_present)
        if y_proba.shape[1] != n_classes:
            y_proba_adjusted = np.zeros((len(y_proba), n_classes))
            for i, label in enumerate(labels_present):
                if label < y_proba.shape[1]:
                    y_proba_adjusted[:, i] = y_proba[:, label]
            y_proba = y_proba_adjusted
        
        # Binarize labels
        y_true_bin = np.zeros((len(y_true), n_classes))
        for idx, label in enumerate(labels_present):
            mask = y_true == label
            y_true_bin[mask, idx] = 1
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        pr_auc = {}
        for i, label in enumerate(labels_present):
            precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_proba[:, i])
            pr_auc[label] = auc(recall, precision)
            
            ax.plot(recall, precision, lw=2,
                   label=f'{class_names_present[i]} (AUC = {pr_auc[label]:.3f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12, fontweight='bold')
        ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc="lower left", fontsize=10)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
        plt.close()
        
        return pr_auc
    
    def calculate_metrics_with_ci(self, y_true, y_pred, labels_present,
                                  class_names_present, confidence=0.95):
        """Calculate metrics with confidence intervals"""
        
        report = classification_report(y_true, y_pred,
                                      labels=labels_present,
                                      target_names=class_names_present,
                                      output_dict=True,
                                      zero_division=0)
        
        # Convert to DataFrame
        df = pd.DataFrame(report).transpose()
        
        # Bootstrap confidence intervals
        n_bootstrap = 1000
        n_samples = len(y_true)
        
        metrics_bootstrap = {name: {'precision': [], 'recall': [], 'f1-score': []} 
                           for name in class_names_present}
        
        for _ in range(n_bootstrap):
            # Bootstrap sample
            indices = np.random.choice(n_samples, n_samples, replace=True)
            y_true_boot = y_true[indices]
            y_pred_boot = y_pred[indices]
            
            # Calculate metrics
            report_boot = classification_report(y_true_boot, y_pred_boot,
                                               labels=labels_present,
                                               target_names=class_names_present,
                                               output_dict=True,
                                               zero_division=0)
            
            for name in class_names_present:
                if name in report_boot:
                    metrics_bootstrap[name]['precision'].append(report_boot[name]['precision'])
                    metrics_bootstrap[name]['recall'].append(report_boot[name]['recall'])
                    metrics_bootstrap[name]['f1-score'].append(report_boot[name]['f1-score'])
        
        # Calculate confidence intervals
        alpha = 1 - confidence
        ci_results = {}
        
        for name in class_names_present:
            ci_results[name] = {}
            for metric in ['precision', 'recall', 'f1-score']:
                values = metrics_bootstrap[name][metric]
                lower = np.percentile(values, alpha/2 * 100)
                upper = np.percentile(values, (1 - alpha/2) * 100)
                ci_results[name][metric] = (lower, upper)
        
        return df, ci_results
    
    def create_comparison_table(self, results_dict):
        """Create comparison table for multiple models"""
        
        comparison_data = []
        
        for model_name, results in results_dict.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score'],
                'Macro-AUC': results.get('macro_auc', 0),
                'Micro-AUC': results.get('micro_auc', 0),
                'Avg Latency (ms)': results.get('avg_latency', 0),
                'Throughput (samples/s)': results.get('throughput', 0)
            })
        
        df = pd.DataFrame(comparison_data)
        
        # Save to CSV
        save_path = self.output_dir / 'model_comparison.csv'
        df.to_csv(save_path, index=False, float_format='%.4f')
        print(f"  Saved: {save_path}")
        
        # Save formatted table
        save_path_txt = self.output_dir / 'model_comparison_table.txt'
        with open(save_path_txt, 'w') as f:
            f.write("=" * 120 + "\n")
            f.write("MODEL COMPARISON TABLE\n")
            f.write("=" * 120 + "\n\n")
            f.write(df.to_string(index=False))
            f.write("\n\n" + "=" * 120 + "\n")
        
        print(f"  Saved: {save_path_txt}")
        
        return df
    
    def benchmark_runtime(self, model, X_test, n_runs=5):
        """Benchmark model runtime"""
        
        latencies = []
        
        for _ in range(n_runs):
            start = time.time()
            _ = model.predict(X_test)
            elapsed = time.time() - start
            latency = (elapsed / len(X_test)) * 1000  # ms per sample
            latencies.append(latency)
        
        avg_latency = np.mean(latencies)
        std_latency = np.std(latencies)
        throughput = 1000 / avg_latency  # samples per second
        
        return {
            'avg_latency': avg_latency,
            'std_latency': std_latency,
            'throughput': throughput
        }


def run_complete_evaluation():
    """
    Run complete evaluation pipeline
    Evaluates both Fuzzy SVM and Fuzzy CNN on CICIDS2017 data
    """
    
    print("\n" + "=" * 80)
    print("COMPLETE EVALUATION PIPELINE - FUZZY SVM-CNN IDS")
    print("=" * 80)
    
    # Initialize
    config = Config(dataset_type='cicids2017')
    logger = Logger(experiment_name='complete_evaluation')
    
    # ========================================================================
    # LOAD AND PREPARE DATA
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("LOADING CICIDS2017 DATA")
    print("=" * 80)
    
    data_dir = Path('data/CICIDS2017')
    if not data_dir.exists():
        data_dir = Path('data/cicids2017')
    
    csv_files = [f for f in data_dir.glob('*.csv') 
                 if 'ranking' not in f.name.lower() 
                 and 'feature' not in f.name.lower()]
    
    if not csv_files:
        print("Error: No CICIDS2017 data found!")
        return
    
    file_sizes = [(f, f.stat().st_size) for f in csv_files]
    file_sizes.sort(key=lambda x: x[1])
    selected_file = str(file_sizes[0][0])
    
    print(f"Using: {Path(selected_file).name}")
    
    loader = CICIDS2017Loader(config=config, logger=logger)
    X, y, feature_names, class_names = loader.load_and_preprocess(selected_file)
    
    if X.shape[0] > 50000:
        X, _, y, _ = train_test_split(X, y, train_size=50000, 
                                      stratify=y, random_state=42)
    
    # Feature Engineering
    print("\n" + "=" * 80)
    print("FEATURE ENGINEERING")
    print("=" * 80)
    
    fea = FeatureEngineeringAlgorithm(config=config, logger=logger)
    X_selected, selected_features = fea.fit_transform(X, y, feature_names)
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_selected, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
    
    # ========================================================================
    # TRAIN FUZZY SVM
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("TRAINING FUZZY SVM")
    print("=" * 80)
    
    fsvm = FuzzySVM(config=config, logger=logger)
    fsvm.fit(X_train, y_train)
    
    y_test_pred_svm = fsvm.predict(X_test)
    y_test_proba_svm = fsvm.predict_proba(X_test)
    
    # ========================================================================
    # TRAIN FUZZY CNN
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("TRAINING FUZZY CNN")
    print("=" * 80)
    
    cnn = FuzzyCNN(n_features=len(selected_features), 
                   n_classes=len(class_names),
                   config=config, logger=logger)
    cnn.fit(X_train, y_train, X_val, y_val)
    
    y_test_pred_cnn = cnn.predict(X_test)
    y_test_proba_cnn = cnn.predict_proba(X_test)
    
    # Adjust for sequences
    n_pred_cnn = len(y_test_pred_cnn)
    y_test_cnn = y_test[:n_pred_cnn]
    
    # ========================================================================
    # COMPREHENSIVE EVALUATION
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("GENERATING EVALUATION METRICS")
    print("=" * 80)
    
    evaluator = CompleteEvaluator(class_names)
    
    # Find present classes for each model
    labels_svm = sorted(np.unique(np.concatenate([y_test, y_test_pred_svm])).tolist())
    class_names_svm = [class_names[i] for i in labels_svm]
    
    labels_cnn = sorted(np.unique(np.concatenate([y_test_cnn, y_test_pred_cnn])).tolist())
    class_names_cnn = [class_names[i] for i in labels_cnn]
    
    # Evaluate Fuzzy SVM
    print("\n1. Evaluating Fuzzy SVM...")
    
    cm_svm = evaluator.plot_confusion_matrix(
        y_test, y_test_pred_svm, labels_svm, class_names_svm,
        'Confusion Matrix - Fuzzy SVM', 'confusion_matrix_fuzzy_svm.png')
    
    roc_svm, macro_auc_svm, micro_auc_svm = evaluator.plot_roc_curves(
        y_test, y_test_proba_svm, labels_svm, class_names_svm,
        'ROC Curves - Fuzzy SVM', 'roc_curves_fuzzy_svm.png')
    
    pr_svm = evaluator.plot_pr_curves(
        y_test, y_test_proba_svm, labels_svm, class_names_svm,
        'Precision-Recall Curves - Fuzzy SVM', 'pr_curves_fuzzy_svm.png')
    
    metrics_svm, ci_svm = evaluator.calculate_metrics_with_ci(
        y_test, y_test_pred_svm, labels_svm, class_names_svm)
    
    runtime_svm = evaluator.benchmark_runtime(fsvm, X_test)
    
    # Evaluate Fuzzy CNN
    print("\n2. Evaluating Fuzzy CNN...")
    
    cm_cnn = evaluator.plot_confusion_matrix(
        y_test_cnn, y_test_pred_cnn, labels_cnn, class_names_cnn,
        'Confusion Matrix - Fuzzy CNN', 'confusion_matrix_fuzzy_cnn.png')
    
    roc_cnn, macro_auc_cnn, micro_auc_cnn = evaluator.plot_roc_curves(
        y_test_cnn, y_test_proba_cnn, labels_cnn, class_names_cnn,
        'ROC Curves - Fuzzy CNN', 'roc_curves_fuzzy_cnn.png')
    
    pr_cnn = evaluator.plot_pr_curves(
        y_test_cnn, y_test_proba_cnn, labels_cnn, class_names_cnn,
        'Precision-Recall Curves - Fuzzy CNN', 'pr_curves_fuzzy_cnn.png')
    
    metrics_cnn, ci_cnn = evaluator.calculate_metrics_with_ci(
        y_test_cnn, y_test_pred_cnn, labels_cnn, class_names_cnn)
    
    runtime_cnn = evaluator.benchmark_runtime(cnn, X_test)
    
    # ========================================================================
    # COMPARISON TABLE
    # ========================================================================
    
    print("\n3. Creating comparison table...")
    
    results_dict = {
        'Fuzzy SVM': {
            'accuracy': accuracy_score(y_test, y_test_pred_svm),
            'precision': precision_score(y_test, y_test_pred_svm, 
                                        labels=labels_svm, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_test_pred_svm, 
                                  labels=labels_svm, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_test_pred_svm, 
                                labels=labels_svm, average='weighted', zero_division=0),
            'macro_auc': macro_auc_svm,
            'micro_auc': micro_auc_svm,
            'avg_latency': runtime_svm['avg_latency'],
            'throughput': runtime_svm['throughput']
        },
        'Fuzzy CNN': {
            'accuracy': accuracy_score(y_test_cnn, y_test_pred_cnn),
            'precision': precision_score(y_test_cnn, y_test_pred_cnn,
                                        labels=labels_cnn, average='weighted', zero_division=0),
            'recall': recall_score(y_test_cnn, y_test_pred_cnn,
                                  labels=labels_cnn, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test_cnn, y_test_pred_cnn,
                                labels=labels_cnn, average='weighted', zero_division=0),
            'macro_auc': macro_auc_cnn,
            'micro_auc': micro_auc_cnn,
            'avg_latency': runtime_cnn['avg_latency'],
            'throughput': runtime_cnn['throughput']
        }
    }
    
    comparison_df = evaluator.create_comparison_table(results_dict)
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE!")
    print("=" * 80)
    
    print("\nGenerated Files (in 'results/' folder):")
    print("  - confusion_matrix_fuzzy_svm.png")
    print("  - confusion_matrix_fuzzy_cnn.png")
    print("  - roc_curves_fuzzy_svm.png")
    print("  - roc_curves_fuzzy_cnn.png")
    print("  - pr_curves_fuzzy_svm.png")
    print("  - pr_curves_fuzzy_cnn.png")
    print("  - model_comparison.csv")
    print("  - model_comparison_table.txt")
    
    print("\nModel Comparison:")
    print(comparison_df.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("ALL METRICS READY FOR YOUR RESEARCH PAPER!")
    print("=" * 80)
    
    return results_dict, comparison_df


if __name__ == '__main__':
    """Run complete evaluation"""
    
    print("\n")
    print("*" * 80)
    print("*" + " " * 78 + "*")
    print("*" + "  COMPLETE EVALUATION - FUZZY SVM-CNN IDS".center(78) + "*")
    print("*" + " " * 78 + "*")
    print("*" * 80)
    
    try:
        results, comparison = run_complete_evaluation()
        
        print("\n✅ Evaluation pipeline completed successfully!")
        print("\n📊 All figures and tables are ready for your paper!")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()