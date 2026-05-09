"""
Create a clean CSV with User ID, Predicted Severity, and Actual Severity
"""

import pandas as pd

# Read the comprehensive results
df = pd.read_csv('final_user_severity_scores.csv')

# Create clean comparison dataframe
comparison_df = pd.DataFrame({
    'User_ID': df['user_id'],
    'Predicted_Severity_Score': df['avg_predicted_severity'].round(4),
    'Actual_Severity_Score': df['actual_severity_score'].round(4)
})

# Sort by User ID
comparison_df = comparison_df.sort_values('User_ID').reset_index(drop=True)

# Save to CSV
output_file = 'user_severity_comparison.csv'
comparison_df.to_csv(output_file, index=False)

print("=" * 70)
print("CSV Generation Complete!")
print("=" * 70)
print(f"\nFile created: {output_file}")
print(f"Total users: {len(comparison_df)}")
print("\nColumn descriptions:")
print("  - User_ID: Participant identifier (3-81)")
print("  - Predicted_Severity_Score: Model prediction (0-1 scale)")
print("  - Actual_Severity_Score: ADOS total / 28 (0-1 scale)")
print("\nSample data (first 10 rows):")
print(comparison_df.head(10).to_string(index=False))
print("\n" + "=" * 70)

# Made with Bob
