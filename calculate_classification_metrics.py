"""
Calculate Classification Metrics (F1, Accuracy, Precision, Recall)
Convert regression predictions to severity classes for classification metrics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

# Read the corrected comparison CSV
df = pd.read_csv('user_severity_comparison_corrected.csv')

print("=" * 70)
print("CLASSIFICATION METRICS CALCULATION")
print("=" * 70)

# Define severity classification function
def classify_severity(score):
    """Convert continuous score (0-1) to severity class"""
    if score < 0.3:
        return 'Low'
    elif score < 0.6:
        return 'Moderate'
    else:
        return 'High'

# Convert continuous scores to classes
df['Predicted_Class'] = df['Predicted_Severity_Score'].apply(classify_severity)
df['Actual_Class'] = df['Actual_Severity_Score'].apply(classify_severity)

# Get class labels
y_true = df['Actual_Class']
y_pred = df['Predicted_Class']

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)

precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)

# Print overall metrics
print("\n" + "=" * 70)
print("OVERALL CLASSIFICATION METRICS")
print("=" * 70)
print(f"\nAccuracy:           {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"\nMacro-averaged metrics:")
print(f"  Precision:        {precision_macro:.4f}")
print(f"  Recall:           {recall_macro:.4f}")
print(f"  F1-Score:         {f1_macro:.4f}")
print(f"\nWeighted-averaged metrics:")
print(f"  Precision:        {precision_weighted:.4f}")
print(f"  Recall:           {recall_weighted:.4f}")
print(f"  F1-Score:         {f1_weighted:.4f}")

# Detailed classification report
print("\n" + "=" * 70)
print("DETAILED CLASSIFICATION REPORT")
print("=" * 70)
print(classification_report(y_true, y_pred, zero_division=0))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=['Low', 'Moderate', 'High'])
print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)
print("                Predicted")
print("              Low  Moderate  High")
print(f"Actual Low     {cm[0,0]:3d}     {cm[0,1]:3d}     {cm[0,2]:3d}")
print(f"       Mod     {cm[1,0]:3d}     {cm[1,1]:3d}     {cm[1,2]:3d}")
print(f"       High    {cm[2,0]:3d}     {cm[2,1]:3d}     {cm[2,2]:3d}")

# Create visualizations
fig = plt.figure(figsize=(16, 12))

# 1. Confusion Matrix Heatmap
ax1 = plt.subplot(2, 3, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Low', 'Moderate', 'High'],
            yticklabels=['Low', 'Moderate', 'High'],
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual Severity', fontsize=12)
plt.xlabel('Predicted Severity', fontsize=12)

# 2. Metrics Bar Chart
ax2 = plt.subplot(2, 3, 2)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [accuracy, precision_weighted, recall_weighted, f1_weighted]
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
bars = plt.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black')
plt.ylim(0, 1)
plt.ylabel('Score', fontsize=12)
plt.title('Classification Metrics (Weighted Average)', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
# Add value labels on bars
for bar, value in zip(bars, values):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{value:.3f}',
             ha='center', va='bottom', fontweight='bold')

# 3. Per-Class Metrics
ax3 = plt.subplot(2, 3, 3)
report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
classes = ['Low', 'Moderate', 'High']
precision_per_class = [report_dict[c]['precision'] for c in classes]
recall_per_class = [report_dict[c]['recall'] for c in classes]
f1_per_class = [report_dict[c]['f1-score'] for c in classes]

x = np.arange(len(classes))
width = 0.25
plt.bar(x - width, precision_per_class, width, label='Precision', color='#3498db', alpha=0.8)
plt.bar(x, recall_per_class, width, label='Recall', color='#e74c3c', alpha=0.8)
plt.bar(x + width, f1_per_class, width, label='F1-Score', color='#f39c12', alpha=0.8)
plt.xlabel('Severity Class', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.title('Per-Class Metrics', fontsize=14, fontweight='bold')
plt.xticks(x, classes)
plt.ylim(0, 1)
plt.legend()
plt.grid(axis='y', alpha=0.3)

# 4. Predicted vs Actual Scatter Plot
ax4 = plt.subplot(2, 3, 4)
plt.scatter(df['Actual_Severity_Score'], df['Predicted_Severity_Score'], 
           alpha=0.6, s=100, edgecolors='black', linewidth=0.5)
plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Severity Score', fontsize=12)
plt.ylabel('Predicted Severity Score', fontsize=12)
plt.title('Predicted vs Actual Severity Scores', fontsize=14, fontweight='bold')
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)

# 5. Error Distribution
ax5 = plt.subplot(2, 3, 5)
errors = df['Predicted_Severity_Score'] - df['Actual_Severity_Score']
plt.hist(errors, bins=20, color='#9b59b6', alpha=0.7, edgecolor='black')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
plt.axvline(x=errors.mean(), color='green', linestyle='--', linewidth=2, 
           label=f'Mean Error: {errors.mean():.4f}')
plt.xlabel('Prediction Error (Predicted - Actual)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Error Distribution', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(axis='y', alpha=0.3)

# 6. Class Distribution
ax6 = plt.subplot(2, 3, 6)
actual_counts = y_true.value_counts().reindex(['Low', 'Moderate', 'High'], fill_value=0)
predicted_counts = y_pred.value_counts().reindex(['Low', 'Moderate', 'High'], fill_value=0)

x = np.arange(len(classes))
width = 0.35
plt.bar(x - width/2, actual_counts, width, label='Actual', color='#2ecc71', alpha=0.8)
plt.bar(x + width/2, predicted_counts, width, label='Predicted', color='#3498db', alpha=0.8)
plt.xlabel('Severity Class', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.title('Class Distribution: Actual vs Predicted', fontsize=14, fontweight='bold')
plt.xticks(x, classes)
plt.legend()
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('classification_metrics_visualization.png', dpi=300, bbox_inches='tight')
print("\n" + "=" * 70)
print("✓ Visualization saved: classification_metrics_visualization.png")
print("=" * 70)

# Save detailed results to CSV
results_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1-Score (Macro)',
               'Precision (Weighted)', 'Recall (Weighted)', 'F1-Score (Weighted)'],
    'Score': [accuracy, precision_macro, recall_macro, f1_macro,
              precision_weighted, recall_weighted, f1_weighted]
})
results_df.to_csv('classification_metrics.csv', index=False)
print("✓ Metrics saved: classification_metrics.csv")

print("\n" + "=" * 70)
print("✓ ANALYSIS COMPLETE!")
print("=" * 70)

# Made with Bob
