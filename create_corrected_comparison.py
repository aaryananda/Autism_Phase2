"""
Create a CORRECTED CSV with User ID, Predicted Severity, and Actual Severity
The original CSV has misaligned columns, so we calculate from ADOS total
"""

import pandas as pd

# Read the CSV
df = pd.read_csv('final_user_severity_scores.csv')

print("=" * 70)
print("Creating Corrected User Severity Comparison CSV")
print("=" * 70)

# Calculate CORRECT actual severity from ADOS total
# ADOS total is out of 28, so normalize to 0-1 scale
df['correct_actual_severity'] = (df['ados_total'] / 28.0).round(4)

# Create clean comparison dataframe
comparison_df = pd.DataFrame({
    'User_ID': df['user_id'],
    'Predicted_Severity_Score': df['avg_predicted_severity'].round(4),
    'Actual_Severity_Score': df['correct_actual_severity']
})

# Sort by User ID
comparison_df = comparison_df.sort_values('User_ID').reset_index(drop=True)

# Save to CSV
output_file = 'user_severity_comparison_corrected.csv'
comparison_df.to_csv(output_file, index=False)

print(f"\n✓ File created: {output_file}")
print(f"✓ Total users: {len(comparison_df)}")

print("\n" + "=" * 70)
print("Column Descriptions:")
print("=" * 70)
print("  User_ID: Participant identifier (3-81)")
print("  Predicted_Severity_Score: Model prediction based on behavioral data (0-1)")
print("  Actual_Severity_Score: ADOS total / 28 (0-1 scale)")
print("\nNote: Both scores are on 0-1 scale where:")
print("  0.0-0.3 = Low severity")
print("  0.3-0.6 = Moderate severity")
print("  0.6-1.0 = High severity")

print("\n" + "=" * 70)
print("Sample Data (First 15 Users):")
print("=" * 70)
print(comparison_df.head(15).to_string(index=False))

print("\n" + "=" * 70)
print("Statistics:")
print("=" * 70)
print(f"Predicted Severity - Mean: {comparison_df['Predicted_Severity_Score'].mean():.4f}")
print(f"Predicted Severity - Range: {comparison_df['Predicted_Severity_Score'].min():.4f} to {comparison_df['Predicted_Severity_Score'].max():.4f}")
print(f"\nActual Severity - Mean: {comparison_df['Actual_Severity_Score'].mean():.4f}")
print(f"Actual Severity - Range: {comparison_df['Actual_Severity_Score'].min():.4f} to {comparison_df['Actual_Severity_Score'].max():.4f}")

# Calculate error
comparison_df['Absolute_Error'] = abs(comparison_df['Predicted_Severity_Score'] - comparison_df['Actual_Severity_Score']).round(4)
print(f"\nMean Absolute Error: {comparison_df['Absolute_Error'].mean():.4f}")
print(f"Median Absolute Error: {comparison_df['Absolute_Error'].median():.4f}")

print("\n" + "=" * 70)
print("✓ CORRECTED CSV GENERATION COMPLETE!")
print("=" * 70)

# Made with Bob
