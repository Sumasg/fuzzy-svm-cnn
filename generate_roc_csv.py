"""
Generate ROC CSV file with metrics
"""

import numpy as np
from multiclass_roc import generate_multiclass_roc, print_roc_summary, save_roc_results

# Generate synthetic data
np.random.seed(42)
n_samples = 1000
n_classes = 4

y_true = np.random.randint(0, n_classes, n_samples)
y_proba = np.random.dirichlet(np.ones(n_classes), n_samples)
class_names = ['Normal', 'DoS', 'Probe', 'U2R']

print("Generating ROC analysis...")

# Generate ROC analysis
results = generate_multiclass_roc(y_true, y_proba, class_names, 'multiclass_roc_curves.png')

# Print summary
print_roc_summary(results)

# Save results to CSV
save_roc_results(results, 'roc_analysis_results.csv')

print("\n✅ Files created:")
print("  - multiclass_roc_curves.png (ROC plot)")
print("  - roc_analysis_results.csv (Metrics table)")