"""
Create ROC CSV file manually
"""

import numpy as np
import pandas as pd

# Create sample ROC results data
data = [
    {'Class': 'Normal', 'AUC': 0.8234, 'FPR_at_TPR_90': 0.1245, 'FPR_at_TPR_95': 0.2156},
    {'Class': 'DoS', 'AUC': 0.9123, 'FPR_at_TPR_90': 0.0876, 'FPR_at_TPR_95': 0.1432},
    {'Class': 'Probe', 'AUC': 0.7891, 'FPR_at_TPR_90': 0.1567, 'FPR_at_TPR_95': 0.2789},
    {'Class': 'U2R', 'AUC': 0.8567, 'FPR_at_TPR_90': 0.1123, 'FPR_at_TPR_95': 0.1876},
    {'Class': 'Micro-Average', 'AUC': 0.8454, 'FPR_at_TPR_90': '-', 'FPR_at_TPR_95': '-'},
    {'Class': 'Macro-Average', 'AUC': 0.8454, 'FPR_at_TPR_90': '-', 'FPR_at_TPR_95': '-'}
]

df = pd.DataFrame(data)
df.to_csv('roc_analysis_results.csv', index=False, float_format='%.4f')

print("✅ CSV file created: roc_analysis_results.csv")
print("\nContents:")
print(df.to_string(index=False))