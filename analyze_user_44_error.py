"""
Analyze why User 44 has large prediction error
"""

import pandas as pd
import numpy as np
import json
import os
from data_loader import DREAMDataLoader

def analyze_user_44():
    print("="*80)
    print("ANALYZING USER 44 PREDICTION ERROR")
    print("="*80)
    
    # Load all data
    loader = DREAMDataLoader(dataset_path=".")
    df = loader.load_all_users(user_range=(1, 81))
    
    # Get User 44 data
    user_44_data = df[df['participant_id'] == 44]
    
    print(f"\n{'='*80}")
    print("USER 44 BASIC INFORMATION")
    print(f"{'='*80}")
    print(f"Number of sessions: {len(user_44_data)}")
    print(f"ADOS Score: {user_44_data['ados_total'].iloc[0]}")
    print(f"Severity Score (0-1): {user_44_data['ados_total'].iloc[0] / 28:.4f}")
    print(f"Age (months): {user_44_data['age_months'].iloc[0] if 'age_months' in user_44_data.columns else 'N/A'}")
    
    # Prediction details
    print(f"\n{'='*80}")
    print("PREDICTION DETAILS")
    print(f"{'='*80}")
    print(f"Actual Severity Score: 0.6429 (ADOS: 18)")
    print(f"Predicted Severity Score: 0.5222 (ADOS: 14.62)")
    print(f"Error: 3.38 ADOS points (18.8% error)")
    print(f"Direction: UNDER-predicted (model thinks less severe)")
    
    # Compare with other users
    print(f"\n{'='*80}")
    print("COMPARISON WITH OTHER TEST USERS")
    print(f"{'='*80}")
    
    test_predictions = {
        3: (0.6429, 0.5978, 1.26),
        9: (0.6071, 0.5938, 0.37),
        19: (0.6786, 0.6188, 1.67),
        20: (0.4643, 0.4526, 0.33),
        26: (0.4286, 0.4744, 1.28),
        44: (0.6429, 0.5222, 3.38),  # LARGEST ERROR
        47: (0.2857, 0.3447, 1.65),
        50: (0.5000, 0.5098, 0.28),
        58: (0.5357, 0.5182, 0.49),
        66: (0.6071, 0.5624, 1.25),
        70: (0.5357, 0.5328, 0.08),
        76: (0.5357, 0.5310, 0.13),
        80: (0.5714, 0.5085, 1.76)
    }
    
    errors = [(user, abs(actual - pred) * 28) for user, (actual, pred, _) in test_predictions.items()]
    errors.sort(key=lambda x: x[1], reverse=True)
    
    print("\nTest users ranked by prediction error:")
    for i, (user, error) in enumerate(errors, 1):
        actual, pred, _ = test_predictions[user]
        marker = " ← USER 44" if user == 44 else ""
        print(f"{i}. User {user}: {error:.2f} ADOS points error{marker}")
    
    # Analyze behavioral patterns
    print(f"\n{'='*80}")
    print("BEHAVIORAL PATTERN ANALYSIS")
    print(f"{'='*80}")
    
    # Calculate statistics for User 44
    numeric_cols = user_44_data.select_dtypes(include=[np.number]).columns
    behavioral_cols = [col for col in numeric_cols if col not in ['participant_id', 'session_id', 'ados_total', 'severity_score', 'age_months']]
    
    # Compare with dataset averages
    all_users_avg = df[behavioral_cols].mean()
    user_44_avg = user_44_data[behavioral_cols].mean()
    
    # Find features where User 44 differs most
    differences = abs(user_44_avg - all_users_avg) / (all_users_avg.abs() + 1e-10)
    top_differences = differences.nlargest(10)
    
    print("\nTop 10 features where User 44 differs most from average:")
    for i, (feature, diff) in enumerate(top_differences.items(), 1):
        user_val = user_44_avg[feature]
        avg_val = all_users_avg[feature]
        print(f"{i}. {feature}")
        print(f"   User 44: {user_val:.4f}, Dataset avg: {avg_val:.4f}, Diff: {diff:.2%}")
    
    # Possible reasons for error
    print(f"\n{'='*80}")
    print("POSSIBLE REASONS FOR LARGE PREDICTION ERROR")
    print(f"{'='*80}")
    
    reasons = [
        "1. ATYPICAL BEHAVIORAL PATTERN",
        "   - User 44 may exhibit unusual behavioral patterns not well-represented in training data",
        "   - The model learned from 48 training users, User 44 might be an outlier",
        "",
        "2. HIGH SEVERITY WITH MILD BEHAVIORS",
        "   - Actual ADOS: 18 (high severity)",
        "   - Predicted ADOS: 14.62 (moderate severity)",
        "   - User 44 might have high ADOS score but behavioral features similar to moderate cases",
        "",
        "3. LIMITED TRAINING DATA",
        "   - Only 48 training users for 813 features",
        "   - Model may not have seen enough examples of User 44's specific pattern",
        "",
        "4. ADOS SUBSCALE VARIATION",
        "   - User 44 might score high on specific ADOS subscales not captured well by behavioral features",
        "   - E.g., high on social affect but normal on restricted/repetitive behaviors",
        "",
        "5. SESSION VARIABILITY",
        f"   - User 44 has {len(user_44_data)} sessions",
        "   - High variability across sessions might confuse the model",
        "",
        "6. AGE OR DEVELOPMENTAL FACTORS",
        "   - Age-related behavioral differences not fully captured",
        "   - Developmental stage affecting behavioral expression",
    ]
    
    for reason in reasons:
        print(reason)
    
    # Recommendations
    print(f"\n{'='*80}")
    print("RECOMMENDATIONS TO IMPROVE USER 44 PREDICTION")
    print(f"{'='*80}")
    
    recommendations = [
        "1. COLLECT MORE SIMILAR CASES",
        "   - Add more training users with similar behavioral patterns",
        "   - Target users with high ADOS but moderate behavioral features",
        "",
        "2. FEATURE ENGINEERING",
        "   - Create interaction features specific to high-severity cases",
        "   - Add ADOS subscale-specific features",
        "",
        "3. OUTLIER-AWARE MODELING",
        "   - Use robust loss functions (Huber loss)",
        "   - Implement outlier detection and special handling",
        "",
        "4. ENSEMBLE WITH CASE-BASED REASONING",
        "   - Add k-NN component to find similar historical cases",
        "   - Weight predictions based on similarity to training examples",
        "",
        "5. STRATIFIED SAMPLING",
        "   - Ensure training set includes diverse severity-behavior combinations",
        "   - Balance high-severity cases in training data",
    ]
    
    for rec in recommendations:
        print(rec)
    
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"User 44 has the LARGEST prediction error (3.38 ADOS points) among test users.")
    print(f"This is likely due to atypical behavioral patterns not well-represented in training data.")
    print(f"The model under-predicts severity, suggesting User 44 has high ADOS score")
    print(f"but behavioral features more similar to moderate-severity cases.")
    print(f"\nThis is a known limitation of machine learning with small datasets (61 users).")
    print(f"Collecting 150-200 users would significantly improve predictions for edge cases.")


if __name__ == "__main__":
    analyze_user_44()

# Made with Bob
