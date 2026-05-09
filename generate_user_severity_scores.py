"""
Generate CSV with User ID and Predicted Severity Scores
Creates a summary of severity scores for all 61 users
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


def prepare_features(df):
    """Prepare features for prediction"""
    exclude_cols = ['file_path', 'file_name', 'condition', 'participant_id', 
                   'gender', 'task_ability', 'ados_total', 'severity_score',
                   'ados_communication', 'ados_interaction', 'ados_stereotype',
                   'ados_play', 'ados_scq', 'ados_module']
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    df_processed = df.copy()
    if 'gender' in df.columns:
        df_processed['gender_encoded'] = df_processed['gender'].map({
            'male': 1, 'female': 0, 'unknown': -1
        }).fillna(-1)
        feature_cols.append('gender_encoded')
    
    X = df_processed[feature_cols].copy()
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    
    return X, feature_cols


def main():
    print("=" * 70)
    print("Generating User Severity Score Summary")
    print("=" * 70)
    
    # Load processed data
    print("\nLoading processed data...")
    df = pd.read_csv('dream_dataset_processed.csv')
    print(f"Loaded {len(df)} sessions from {df['participant_id'].nunique()} participants")
    
    # Load trained model
    print("\nLoading trained model...")
    model_data = joblib.load('autism_severity_model.pkl')
    model = model_data['model']
    scaler = model_data['scaler']
    feature_columns = model_data['feature_columns']
    print("Model loaded successfully!")
    
    # Prepare features
    print("\nPreparing features...")
    X, _ = prepare_features(df)
    
    # Ensure we have the same features as training
    missing_features = [col for col in feature_columns if col not in X.columns]
    if missing_features:
        for col in missing_features:
            X[col] = 0
    X = X[feature_columns]
    
    # Make predictions
    print("\nGenerating predictions for all sessions...")
    X_scaled = scaler.transform(X)
    predictions = np.clip(model.predict(X_scaled), 0, 1)
    
    # Add predictions to dataframe
    df['predicted_severity_score'] = predictions
    
    # Calculate statistics per user
    print("\nCalculating per-user statistics...")
    user_summary = df.groupby('participant_id').agg({
        'predicted_severity_score': ['mean', 'std', 'min', 'max', 'count'],
        'ados_total': 'first',  # Get ADOS score (same for all sessions of a user)
        'severity_score': 'first',  # Get actual severity score
        'age_months': 'first',
        'gender': 'first'
    }).reset_index()
    
    # Flatten column names
    user_summary.columns = ['user_id', 'avg_predicted_severity', 'std_predicted_severity', 
                           'min_predicted_severity', 'max_predicted_severity', 'num_sessions',
                           'ados_total', 'actual_severity_score', 'age_months', 'gender']
    
    # Round values
    user_summary['avg_predicted_severity'] = user_summary['avg_predicted_severity'].round(4)
    user_summary['std_predicted_severity'] = user_summary['std_predicted_severity'].round(4)
    user_summary['min_predicted_severity'] = user_summary['min_predicted_severity'].round(4)
    user_summary['max_predicted_severity'] = user_summary['max_predicted_severity'].round(4)
    user_summary['actual_severity_score'] = user_summary['actual_severity_score'].round(4)
    
    # Add severity level classification
    def classify_severity(score):
        if score < 0.3:
            return 'Low'
        elif score < 0.6:
            return 'Moderate'
        else:
            return 'High'
    
    user_summary['predicted_severity_level'] = user_summary['avg_predicted_severity'].apply(classify_severity)
    user_summary['actual_severity_level'] = user_summary['actual_severity_score'].apply(classify_severity)
    
    # Sort by user ID
    user_summary = user_summary.sort_values('user_id')
    
    # Save to CSV
    output_file = 'user_severity_scores.csv'
    user_summary.to_csv(output_file, index=False)
    print(f"\n✓ User severity scores saved to: {output_file}")
    
    # Also create a simple version with just User ID and Average Severity Score
    simple_summary = user_summary[['user_id', 'avg_predicted_severity', 'predicted_severity_level']].copy()
    simple_summary.columns = ['User_ID', 'Severity_Score', 'Severity_Level']
    simple_output = 'user_severity_scores_simple.csv'
    simple_summary.to_csv(simple_output, index=False)
    print(f"✓ Simple summary saved to: {simple_output}")
    
    # Display summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"\nTotal Users: {len(user_summary)}")
    print(f"Total Sessions: {user_summary['num_sessions'].sum()}")
    print(f"Average Sessions per User: {user_summary['num_sessions'].mean():.1f}")
    
    print(f"\nSeverity Score Distribution:")
    print(f"  Mean: {user_summary['avg_predicted_severity'].mean():.4f}")
    print(f"  Std:  {user_summary['avg_predicted_severity'].std():.4f}")
    print(f"  Min:  {user_summary['avg_predicted_severity'].min():.4f}")
    print(f"  Max:  {user_summary['avg_predicted_severity'].max():.4f}")
    
    print(f"\nSeverity Level Counts:")
    severity_counts = user_summary['predicted_severity_level'].value_counts()
    for level, count in severity_counts.items():
        print(f"  {level}: {count} users ({count/len(user_summary)*100:.1f}%)")
    
    # Display first 10 users
    print("\n" + "=" * 70)
    print("FIRST 10 USERS")
    print("=" * 70)
    print(simple_summary.head(10).to_string(index=False))
    
    print("\n" + "=" * 70)
    print("✓ Generation Complete!")
    print("=" * 70)
    print(f"\nFiles created:")
    print(f"  1. {output_file} - Detailed statistics for all users")
    print(f"  2. {simple_output} - Simple User ID and Severity Score")
    print("\n" + "=" * 70)
    
    return user_summary


if __name__ == "__main__":
    summary = main()

# Made with Bob
