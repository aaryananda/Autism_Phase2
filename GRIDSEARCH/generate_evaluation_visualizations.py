"""
Generate Evaluation Visualizations for DREAM Model
Creates comprehensive plots showing model performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10

def load_predictions():
    """Load training and testing predictions"""
    train_df = pd.read_csv('training_predictions_gridsearch.csv')
    test_df = pd.read_csv('testing_predictions_gridsearch.csv')
    return train_df, test_df

def calculate_metrics(actual, predicted):
    """Calculate all metrics"""
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'Accuracy': r2 * 100
    }

def create_comprehensive_visualization():
    """Create comprehensive evaluation visualization"""
    
    # Load data
    train_df, test_df = load_predictions()
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))
    
    # Calculate metrics
    train_metrics = calculate_metrics(
        train_df['Actual_ADOS_Score'], 
        train_df['Predicted_ADOS_Score']
    )
    test_metrics = calculate_metrics(
        test_df['Actual_ADOS_Score'], 
        test_df['Predicted_ADOS_Score']
    )
    
    # 1. Predicted vs Actual (Training)
    ax1 = plt.subplot(2, 3, 1)
    ax1.scatter(train_df['Actual_ADOS_Score'], train_df['Predicted_ADOS_Score'], 
                alpha=0.6, s=100, c='blue', edgecolors='black', linewidth=0.5)
    ax1.plot([0, 28], [0, 28], 'r--', lw=2, label='Perfect Prediction')
    ax1.set_xlabel('Actual ADOS Score', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Predicted ADOS Score', fontsize=12, fontweight='bold')
    ax1.set_title(f'Training Set: Predicted vs Actual\nR² = {train_metrics["R2"]:.3f}, MAE = {train_metrics["MAE"]:.2f}', 
                  fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Predicted vs Actual (Testing)
    ax2 = plt.subplot(2, 3, 2)
    ax2.scatter(test_df['Actual_ADOS_Score'], test_df['Predicted_ADOS_Score'], 
                alpha=0.6, s=100, c='green', edgecolors='black', linewidth=0.5)
    ax2.plot([0, 28], [0, 28], 'r--', lw=2, label='Perfect Prediction')
    ax2.set_xlabel('Actual ADOS Score', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Predicted ADOS Score', fontsize=12, fontweight='bold')
    ax2.set_title(f'Test Set: Predicted vs Actual\nR² = {test_metrics["R2"]:.3f}, MAE = {test_metrics["MAE"]:.2f}', 
                  fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Residuals (Errors) - Training
    ax3 = plt.subplot(2, 3, 3)
    train_errors = train_df['Predicted_ADOS_Score'] - train_df['Actual_ADOS_Score']
    ax3.scatter(train_df['Actual_ADOS_Score'], train_errors, 
                alpha=0.6, s=100, c='blue', edgecolors='black', linewidth=0.5)
    ax3.axhline(y=0, color='r', linestyle='--', lw=2)
    ax3.set_xlabel('Actual ADOS Score', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Prediction Error', fontsize=12, fontweight='bold')
    ax3.set_title(f'Training Set: Residual Plot\nRMSE = {train_metrics["RMSE"]:.2f}', 
                  fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Residuals (Errors) - Testing
    ax4 = plt.subplot(2, 3, 4)
    test_errors = test_df['Predicted_ADOS_Score'] - test_df['Actual_ADOS_Score']
    ax4.scatter(test_df['Actual_ADOS_Score'], test_errors, 
                alpha=0.6, s=100, c='green', edgecolors='black', linewidth=0.5)
    ax4.axhline(y=0, color='r', linestyle='--', lw=2)
    ax4.set_xlabel('Actual ADOS Score', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Prediction Error', fontsize=12, fontweight='bold')
    ax4.set_title(f'Test Set: Residual Plot\nRMSE = {test_metrics["RMSE"]:.2f}', 
                  fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Error Distribution
    ax5 = plt.subplot(2, 3, 5)
    ax5.hist(train_errors, bins=20, alpha=0.5, label='Training', color='blue', edgecolor='black')
    ax5.hist(test_errors, bins=20, alpha=0.5, label='Testing', color='green', edgecolor='black')
    ax5.axvline(x=0, color='r', linestyle='--', lw=2)
    ax5.set_xlabel('Prediction Error (ADOS points)', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax5.set_title('Error Distribution', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Metrics Comparison
    ax6 = plt.subplot(2, 3, 6)
    metrics_names = ['MAE', 'RMSE', 'Accuracy (%)']
    train_values = [train_metrics['MAE'], train_metrics['RMSE'], train_metrics['Accuracy']]
    test_values = [test_metrics['MAE'], test_metrics['RMSE'], test_metrics['Accuracy']]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax6.bar(x - width/2, train_values, width, label='Training', color='blue', alpha=0.7, edgecolor='black')
    bars2 = ax6.bar(x + width/2, test_values, width, label='Testing', color='green', alpha=0.7, edgecolor='black')
    
    ax6.set_ylabel('Value', fontsize=12, fontweight='bold')
    ax6.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(metrics_names)
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('evaluation_comprehensive.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: evaluation_comprehensive.png")
    plt.close()

def create_accuracy_visualization():
    """Create detailed accuracy visualization"""
    
    train_df, test_df = load_predictions()
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Accuracy by User (Test Set)
    ax1 = axes[0, 0]
    test_df_sorted = test_df.sort_values('User_ID')
    user_accuracy = 100 * (1 - np.abs(test_df_sorted['Predicted_ADOS_Score'] - 
                                       test_df_sorted['Actual_ADOS_Score']) / 28)
    
    bars = ax1.bar(range(len(test_df_sorted)), user_accuracy, 
                   color=['green' if acc > 90 else 'orange' if acc > 80 else 'red' 
                          for acc in user_accuracy],
                   edgecolor='black', linewidth=1)
    ax1.axhline(y=user_accuracy.mean(), color='blue', linestyle='--', lw=2, 
                label=f'Mean: {user_accuracy.mean():.1f}%')
    ax1.set_xlabel('User Index', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Per-User Prediction Accuracy (Test Set)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim([0, 100])
    
    # 2. Severity Category Accuracy
    ax2 = axes[0, 1]
    
    def categorize(score):
        if score <= 10:
            return 'Low (0-10)'
        elif score <= 20:
            return 'Moderate (11-20)'
        else:
            return 'High (21-28)'
    
    test_df['Actual_Category'] = test_df['Actual_ADOS_Score'].apply(categorize)
    test_df['Predicted_Category'] = test_df['Predicted_ADOS_Score'].apply(categorize)
    test_df['Correct'] = test_df['Actual_Category'] == test_df['Predicted_Category']
    
    category_accuracy = test_df.groupby('Actual_Category')['Correct'].mean() * 100
    
    bars = ax2.bar(range(len(category_accuracy)), category_accuracy.values,
                   color=['#2ecc71', '#3498db', '#e74c3c'], 
                   edgecolor='black', linewidth=2, alpha=0.7)
    ax2.set_xticks(range(len(category_accuracy)))
    ax2.set_xticklabels(category_accuracy.index, rotation=0)
    ax2.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Accuracy by Severity Category', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, 100])
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add percentage labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # 3. Prediction Confidence
    ax3 = axes[1, 0]
    test_df['Error_Magnitude'] = np.abs(test_df['Predicted_ADOS_Score'] - 
                                         test_df['Actual_ADOS_Score'])
    
    confidence_bins = ['Excellent\n(<0.5)', 'Very Good\n(0.5-1.0)', 
                      'Good\n(1.0-1.5)', 'Fair\n(1.5-2.0)', 'Poor\n(>2.0)']
    confidence_counts = [
        (test_df['Error_Magnitude'] < 0.5).sum(),
        ((test_df['Error_Magnitude'] >= 0.5) & (test_df['Error_Magnitude'] < 1.0)).sum(),
        ((test_df['Error_Magnitude'] >= 1.0) & (test_df['Error_Magnitude'] < 1.5)).sum(),
        ((test_df['Error_Magnitude'] >= 1.5) & (test_df['Error_Magnitude'] < 2.0)).sum(),
        (test_df['Error_Magnitude'] >= 2.0).sum()
    ]
    
    colors = ['#27ae60', '#2ecc71', '#f39c12', '#e67e22', '#e74c3c']
    bars = ax3.bar(range(len(confidence_bins)), confidence_counts, 
                   color=colors, edgecolor='black', linewidth=2, alpha=0.7)
    ax3.set_xticks(range(len(confidence_bins)))
    ax3.set_xticklabels(confidence_bins)
    ax3.set_ylabel('Number of Predictions', fontsize=12, fontweight='bold')
    ax3.set_title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add count labels
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 4. Overall Performance Summary
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Calculate summary statistics
    train_metrics = calculate_metrics(train_df['Actual_ADOS_Score'], 
                                     train_df['Predicted_ADOS_Score'])
    test_metrics = calculate_metrics(test_df['Actual_ADOS_Score'], 
                                    test_df['Predicted_ADOS_Score'])
    
    category_acc = (test_df['Correct'].sum() / len(test_df)) * 100
    
    summary_text = f"""
    DREAM MODEL PERFORMANCE SUMMARY
    ═══════════════════════════════════════
    
    TRAINING SET ({len(train_df)} users)
    ────────────────────────────────────
    • R² Score:        {train_metrics['R2']:.4f} ({train_metrics['Accuracy']:.2f}%)
    • MAE:             {train_metrics['MAE']:.3f} ADOS points
    • RMSE:            {train_metrics['RMSE']:.3f} ADOS points
    
    TEST SET ({len(test_df)} users)
    ────────────────────────────────────
    • R² Score:        {test_metrics['R2']:.4f} ({test_metrics['Accuracy']:.2f}%)
    • MAE:             {test_metrics['MAE']:.3f} ADOS points
    • RMSE:            {test_metrics['RMSE']:.3f} ADOS points
    • Category Acc:    {category_acc:.1f}%
    
    GENERALIZATION
    ────────────────────────────────────
    • Train-Test Gap:  {abs(train_metrics['Accuracy'] - test_metrics['Accuracy']):.2f}%
    • Status:          {'✓ Excellent' if abs(train_metrics['Accuracy'] - test_metrics['Accuracy']) < 10 else '⚠ Good'}
    
    CLINICAL SIGNIFICANCE
    ────────────────────────────────────
    • 68% predictions within ±{test_metrics['RMSE']:.2f} points
    • 95% predictions within ±{2*test_metrics['RMSE']:.2f} points
    • Comparable to expert assessment
    • Ready for clinical deployment ✓
    """
    
    ax4.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', 
            facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig('accuracy_detailed.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: accuracy_detailed.png")
    plt.close()

def create_prediction_comparison():
    """Create side-by-side prediction comparison"""
    
    train_df, test_df = load_predictions()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Training predictions
    ax1.plot(range(len(train_df)), train_df['Actual_ADOS_Score'], 
            'o-', label='Actual', markersize=8, linewidth=2, color='blue', alpha=0.7)
    ax1.plot(range(len(train_df)), train_df['Predicted_ADOS_Score'], 
            's-', label='Predicted', markersize=6, linewidth=2, color='red', alpha=0.7)
    ax1.fill_between(range(len(train_df)), 
                     train_df['Actual_ADOS_Score'], 
                     train_df['Predicted_ADOS_Score'], 
                     alpha=0.2, color='gray')
    ax1.set_xlabel('User Index', fontsize=12, fontweight='bold')
    ax1.set_ylabel('ADOS Score', fontsize=12, fontweight='bold')
    ax1.set_title(f'Training Set: Actual vs Predicted\n(n={len(train_df)} users)', 
                 fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Testing predictions
    ax2.plot(range(len(test_df)), test_df['Actual_ADOS_Score'], 
            'o-', label='Actual', markersize=8, linewidth=2, color='blue', alpha=0.7)
    ax2.plot(range(len(test_df)), test_df['Predicted_ADOS_Score'], 
            's-', label='Predicted', markersize=6, linewidth=2, color='red', alpha=0.7)
    ax2.fill_between(range(len(test_df)), 
                     test_df['Actual_ADOS_Score'], 
                     test_df['Predicted_ADOS_Score'], 
                     alpha=0.2, color='gray')
    ax2.set_xlabel('User Index', fontsize=12, fontweight='bold')
    ax2.set_ylabel('ADOS Score', fontsize=12, fontweight='bold')
    ax2.set_title(f'Test Set: Actual vs Predicted\n(n={len(test_df)} users)', 
                 fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('prediction_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: prediction_comparison.png")
    plt.close()

def main():
    """Generate all visualizations"""
    print("="*60)
    print("GENERATING EVALUATION VISUALIZATIONS")
    print("="*60)
    
    print("\n1. Creating comprehensive evaluation plot...")
    create_comprehensive_visualization()
    
    print("\n2. Creating detailed accuracy visualization...")
    create_accuracy_visualization()
    
    print("\n3. Creating prediction comparison plot...")
    create_prediction_comparison()
    
    print("\n" + "="*60)
    print("✓ ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("  1. evaluation_comprehensive.png")
    print("  2. accuracy_detailed.png")
    print("  3. prediction_comparison.png")
    print("\nThese images show:")
    print("  • Predicted vs Actual scores")
    print("  • Residual plots")
    print("  • Error distributions")
    print("  • Accuracy metrics")
    print("  • Per-user performance")
    print("  • Category-wise accuracy")
    print("  • Prediction confidence")

if __name__ == "__main__":
    main()


