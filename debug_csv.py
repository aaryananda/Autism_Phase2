"""
Debug the CSV file to see what's actually in each column
"""

import pandas as pd

# Read the CSV
df = pd.read_csv('final_user_severity_scores.csv')

print("=" * 70)
print("CSV COLUMN ANALYSIS")
print("=" * 70)
print(f"\nTotal columns: {len(df.columns)}")
print("\nColumn names:")
for i, col in enumerate(df.columns):
    print(f"  {i}: {col}")

print("\n" + "=" * 70)
print("FIRST 3 ROWS OF DATA")
print("=" * 70)
print(df.head(3).to_string())

print("\n" + "=" * 70)
print("SPECIFIC COLUMN VALUES (First 5 users)")
print("=" * 70)
print(f"\nuser_id: {df['user_id'].head(5).tolist()}")
print(f"ados_total: {df['ados_total'].head(5).tolist()}")
print(f"actual_severity_score: {df['actual_severity_score'].head(5).tolist()}")
print(f"age_months: {df['age_months'].head(5).tolist()}")

print("\n" + "=" * 70)
print("CALCULATING CORRECT SEVERITY")
print("=" * 70)
print("\nADOS Total / 28 (correct normalization):")
for i in range(5):
    user_id = df.loc[i, 'user_id']
    ados = df.loc[i, 'ados_total']
    correct_severity = ados / 28.0
    print(f"  User {user_id}: ADOS={ados} → Severity={correct_severity:.4f}")

# Made with Bob
