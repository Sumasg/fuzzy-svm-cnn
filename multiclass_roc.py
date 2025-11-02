"""
Multiclass ROC Analysis with AUC and FPR per class
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import pandas as pd

def generate_multiclass_roc(y_true, y_proba, class_names, save_path=None):
    """
    Generate multiclass ROC curves with AUC and FPR per class
    
    Args:
        y_true: True labels (1D array)
        y_proba: Predicted probabilities (2D array: samples x classes)
        class_names: List of class names
        save_path: Path to save the plot
    
    Returns:
        Dictionary with AUC scores and FPR values per class
    """
    n_classes = len(class_names)
    
    # Binarize labels for multiclass ROC
    y_bin = label_binarize(y_true, classes=range(n_classes))
    if n_classes == 2:
        y_bin = np.hstack([1-y_bin, y_bin])
    
    # Calculate ROC curve and AUC for each class
    fpr = {}
    tpr = {}
    roc_auc = {}
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Compute micro-average ROC curve and AUC
    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), y_proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    # Compute macro-average ROC curve and AUC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    
    # Plot ROC curves
    plt.figure(figsize=(12, 8))
    
    # Plot per-class ROC curves
    colors = plt.cm.Set1(np.linspace(0, 1, n_classes))
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{class_names[i]} (AUC = {roc_auc[i]:.3f})')
    
    # Plot micro and macro averages
    plt.plot(fpr["micro"], tpr["micro"], 'deeppink', linestyle=':', lw=3,
            label=f'Micro-avg (AUC = {roc_auc["micro"]:.3f})')
    plt.plot(fpr["macro"], tpr["macro"], 'navy', linestyle=':', lw=3,
            label=f'Macro-avg (AUC = {roc_auc["macro"]:.3f})')
    
    # Plot random classifier line
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random (AUC = 0.500)')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate (TPR)', fontsize=12, fontweight='bold')
    plt.title('Multiclass ROC Curves', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC plot saved to: {save_path}")
    
    plt.show()
    
    # Create results summary
    results = {
        'per_class_auc': {class_names[i]: roc_auc[i] for i in range(n_classes)},
        'micro_avg_auc': roc_auc["micro"],
        'macro_avg_auc': roc_auc["macro"],
        'fpr_at_tpr_90': {},  # FPR when TPR = 0.9
        'fpr_at_tpr_95': {}   # FPR when TPR = 0.95
    }
    
    # Calculate FPR at specific TPR thresholds
    for i in range(n_classes):
        # FPR at TPR = 0.9
        idx_90 = np.where(tpr[i] >= 0.9)[0]
        if len(idx_90) > 0:
            results['fpr_at_tpr_90'][class_names[i]] = fpr[i][idx_90[0]]
        else:
            results['fpr_at_tpr_90'][class_names[i]] = 1.0
        
        # FPR at TPR = 0.95
        idx_95 = np.where(tpr[i] >= 0.95)[0]
        if len(idx_95) > 0:
            results['fpr_at_tpr_95'][class_names[i]] = fpr[i][idx_95[0]]
        else:
            results['fpr_at_tpr_95'][class_names[i]] = 1.0
    
    return results

def print_roc_summary(results):
    """Print ROC analysis summary"""
    print("\n" + "=" * 60)
    print("MULTICLASS ROC ANALYSIS SUMMARY")
    print("=" * 60)
    
    print(f"\n📊 Overall Performance:")
    print(f"  Micro-average AUC: {results['micro_avg_auc']:.4f}")
    print(f"  Macro-average AUC: {results['macro_avg_auc']:.4f}")
    
    print(f"\n📈 Per-Class AUC Scores:")
    for class_name, auc_score in results['per_class_auc'].items():
        print(f"  {class_name}: {auc_score:.4f}")
    
    print(f"\n🎯 FPR at TPR = 90%:")
    for class_name, fpr_val in results['fpr_at_tpr_90'].items():
        print(f"  {class_name}: {fpr_val:.4f}")
    
    print(f"\n🎯 FPR at TPR = 95%:")
    for class_name, fpr_val in results['fpr_at_tpr_95'].items():
        print(f"  {class_name}: {fpr_val:.4f}")
    
    print("=" * 60)

def save_roc_results(results, filepath='roc_analysis_results.csv'):
    """Save ROC results to CSV"""
    
    # Create DataFrame
    data = []
    for class_name in results['per_class_auc'].keys():
        data.append({
            'Class': class_name,
            'AUC': results['per_class_auc'][class_name],
            'FPR_at_TPR_90': results['fpr_at_tpr_90'][class_name],
            'FPR_at_TPR_95': results['fpr_at_tpr_95'][class_name]
        })
    
    # Add averages
    data.append({
        'Class': 'Micro-Average',
        'AUC': results['micro_avg_auc'],
        'FPR_at_TPR_90': '-',
        'FPR_at_TPR_95': '-'
    })
    
    data.append({
        'Class': 'Macro-Average',
        'AUC': results['macro_avg_auc'],
        'FPR_at_TPR_90': '-',
        'FPR_at_TPR_95': '-'
    })
    
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False, float_format='%.4f')
    print(f"Results saved to: {filepath}")

# Example usage
if __name__ == '__main__':
    # Generate synthetic multiclass data for demonstration
    np.random.seed(42)
    n_samples = 1000
    n_classes = 4
    
    # Synthetic true labels
    y_true = np.random.randint(0, n_classes, n_samples)
    
    # Synthetic predicted probabilities
    y_proba = np.random.dirichlet(np.ones(n_classes), n_samples)
    
    class_names = ['Normal', 'DoS', 'Probe', 'U2R']
    
    # Generate ROC analysis
    results = generate_multiclass_roc(y_true, y_proba, class_names, 
                                     'multiclass_roc_curves.png')
    
    # Print summary
    print_roc_summary(results)
    
    # Save results
    save_roc_results(results)