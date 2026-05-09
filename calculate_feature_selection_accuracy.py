"""
Calculate Classification Accuracy for Feature Selection Results
Converts continuous severity scores to categories and computes accuracy metrics
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

def severity_to_category(score):
    """Convert severity score (0-1) to category"""
    if score < 0.33:
        return "Mild"
    elif score < 0.67:
        return "Moderate"
    else:
        return "Severe"

def calculate_accuracy_metrics(csv_file):
    """Calculate classification accuracy from predictions CSV"""
    print(f"\n{'='*80}")
    print(f"CLASSIFICATION ACCURACY ANALYSIS: {csv_file}")
    print(f"{'='*80}")
    
    # Load predictions
    df = pd.read_csv(csv_file)
    
    # Convert to categories
    df['Actual_Category'] = df['Actual_Severity_Score'].apply(severity_to_category)
    df['Predicted_Category'] = df['Predicted_Severity_Score'].apply(severity_to_category)
    
    # Calculate accuracy
    accuracy = accuracy_score(df['Actual_Category'], df['Predicted_Category'])
    
    # Calculate precision, recall, F1
    precision, recall, f1, support = precision_recall_fscore_support(
        df['Actual_Category'], 
        df['Predicted_Category'],
        labels=['Mild', 'Moderate', 'Severe'],
        average='weighted',
        zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(
        df['Actual_Category'], 
        df['Predicted_Category'],
        labels=['Mild', 'Moderate', 'Severe']
    )
    
    # Print results
    print(f"\n📊 OVERALL METRICS")
    print(f"{'='*80}")
    print(f"Accuracy:  {accuracy:.2%} ({int(accuracy * len(df))}/{len(df)} correct predictions)")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-Score:  {f1:.2%}")
    
    print(f"\n📋 DETAILED CLASSIFICATION REPORT")
    print(f"{'='*80}")
    print(classification_report(
        df['Actual_Category'], 
        df['Predicted_Category'],
        labels=['Mild', 'Moderate', 'Severe'],
        zero_division=0
    ))
    
    print(f"\n🔢 CONFUSION MATRIX")
    print(f"{'='*80}")
    print(f"                Predicted")
    print(f"              Mild  Moderate  Severe")
    print(f"Actual Mild      {cm[0][0]:2d}      {cm[0][1]:2d}      {cm[0][2]:2d}")
    print(f"       Moderate  {cm[1][0]:2d}      {cm[1][1]:2d}      {cm[1][2]:2d}")
    print(f"       Severe    {cm[2][0]:2d}      {cm[2][1]:2d}      {cm[2][2]:2d}")
    
    print(f"\n📈 PER-USER PREDICTIONS")
    print(f"{'='*80}")
    print(f"{'User':<8} {'Actual':<12} {'Predicted':<12} {'Actual Cat':<12} {'Pred Cat':<12} {'Correct':<8}")
    print(f"{'-'*80}")
    for _, row in df.iterrows():
        correct = "✓" if row['Actual_Category'] == row['Predicted_Category'] else "✗"
        print(f"{row['User_ID']:<8} {row['Actual_Severity_Score']:<12.4f} {row['Predicted_Severity_Score']:<12.4f} "
              f"{row['Actual_Category']:<12} {row['Predicted_Category']:<12} {correct:<8}")
    
    # Category distribution
    print(f"\n📊 CATEGORY DISTRIBUTION")
    print(f"{'='*80}")
    actual_dist = df['Actual_Category'].value_counts()
    pred_dist = df['Predicted_Category'].value_counts()
    
    print(f"\nActual Distribution:")
    for cat in ['Mild', 'Moderate', 'Severe']:
        count = actual_dist.get(cat, 0)
        pct = (count / len(df)) * 100
        print(f"  {cat:<10}: {count:2d} ({pct:5.1f}%)")
    
    print(f"\nPredicted Distribution:")
    for cat in ['Mild', 'Moderate', 'Severe']:
        count = pred_dist.get(cat, 0)
        pct = (count / len(df)) * 100
        print(f"  {cat:<10}: {count:2d} ({pct:5.1f}%)")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'dataframe': df
    }


def compare_methods():
    """Compare accuracy across different feature selection methods"""
    print(f"\n{'='*80}")
    print("COMPARING ALL FEATURE SELECTION METHODS")
    print(f"{'='*80}")
    
    methods = [
        ('test_data_optimized_selection.csv', 'Mutual Information (Top 100)'),
        ('test_data_behavioral_features_only.csv', 'All Behavioral Features'),
    ]
    
    results = []
    
    for csv_file, method_name in methods:
        try:
            print(f"\n\n{'#'*80}")
            print(f"# {method_name}")
            print(f"{'#'*80}")
            result = calculate_accuracy_metrics(csv_file)
            results.append({
                'method': method_name,
                'accuracy': result['accuracy'],
                'precision': result['precision'],
                'recall': result['recall'],
                'f1': result['f1']
            })
        except FileNotFoundError:
            print(f"⚠️  File not found: {csv_file}")
            continue
    
    if len(results) > 1:
        print(f"\n\n{'='*80}")
        print("FINAL COMPARISON")
        print(f"{'='*80}")
        print(f"\n{'Method':<40} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print(f"{'-'*80}")
        for r in results:
            print(f"{r['method']:<40} {r['accuracy']:<12.2%} {r['precision']:<12.2%} {r['recall']:<12.2%} {r['f1']:<12.2%}")
        
        best = max(results, key=lambda x: x['accuracy'])
        print(f"\n✓ Best Method: {best['method']}")
        print(f"  Accuracy: {best['accuracy']:.2%}")


if __name__ == "__main__":
    print("="*80)
    print("FEATURE SELECTION ACCURACY CALCULATOR")
    print("="*80)
    
    # Calculate for optimized selection
    result = calculate_accuracy_metrics('test_data_optimized_selection.csv')
    
    # Compare methods if other files exist
    print("\n\n")
    compare_methods()
    
    print(f"\n{'='*80}")
    print("✓ ACCURACY CALCULATION COMPLETE!")
    print(f"{'='*80}")

# Made with Bob
