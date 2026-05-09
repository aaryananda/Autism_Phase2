"""
Generate CSV with User ID, Fold, Predicted Score, and Actual Score
from User-Level Cross-Validation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from data_loader import DREAMDataLoader
import warnings
warnings.filterwarnings('ignore')


def create_aggregate_features(df):
    """Create user-level aggregate features from all sessions"""
    print("\nCreating aggregate features per user...")
    
    # Select numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove target and ID columns
    feature_cols = [col for col in numeric_cols if col not in [
        'participant_id', 'session_id', 'ados_total', 'severity_score'
    ]]
    
    # Aggregate by user
    agg_dict = {}
    for col in feature_cols:
        agg_dict[col] = ['mean', 'std', 'min', 'max']
    
    # Add ADOS and participant info
    agg_dict['ados_total'] = 'first'
    agg_dict['age_months'] = 'first'
    
    user_df = df.groupby('participant_id').agg(agg_dict).reset_index()
    
    # Flatten column names
    user_df.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                       for col in user_df.columns.values]
    
    # Add session count as feature
    session_counts = df.groupby('participant_id').size().reset_index(name='session_count')
    user_df = user_df.merge(session_counts, on='participant_id')
    
    # Add variability features (coefficient of variation)
    for col in feature_cols[:20]:  # Top 20 features
        mean_col = f'{col}_mean'
        std_col = f'{col}_std'
        if mean_col in user_df.columns and std_col in user_df.columns:
            user_df[f'{col}_cv'] = user_df[std_col] / (user_df[mean_col].abs() + 1e-10)
    
    print(f"✓ Created {len(user_df.columns)} aggregate features for {len(user_df)} users")
    
    return user_df


def train_ensemble_fold(X_train, y_train, X_test):
    """Train ensemble model for one fold"""
    # Scale features
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models with regularization
    models = {}
    
    # LightGBM
    models['lgbm'] = LGBMRegressor(
        n_estimators=100,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=5,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        verbose=-1
    )
    models['lgbm'].fit(X_train_scaled, y_train)
    
    # Random Forest
    models['rf'] = RandomForestRegressor(
        n_estimators=100,
        max_depth=6,
        min_samples_split=15,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1
    )
    models['rf'].fit(X_train_scaled, y_train)
    
    # Gradient Boosting
    models['gb'] = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.03,
        max_depth=3,
        min_samples_split=15,
        subsample=0.7,
        random_state=42
    )
    models['gb'].fit(X_train_scaled, y_train)
    
    # Ensemble predictions
    weights = {'lgbm': 0.5, 'rf': 0.3, 'gb': 0.2}
    predictions = np.zeros(len(X_test_scaled))
    for name, model in models.items():
        pred = model.predict(X_test_scaled)
        predictions += weights[name] * pred
    
    predictions = np.clip(predictions, 0, 1)
    
    return predictions


def main():
    print("=" * 80)
    print("GENERATING CROSS-VALIDATION PREDICTIONS CSV")
    print("=" * 80)
    
    # Load data
    print("\nLoading DREAM dataset...")
    loader = DREAMDataLoader(dataset_path=".")
    df = loader.load_all_users(user_range=(1, 81))
    print(f"✓ Loaded {len(df)} sessions from {df['participant_id'].nunique()} participants")
    
    # Create aggregate features
    user_df = create_aggregate_features(df)
    
    # Prepare features and target
    participant_col = 'participant_id'
    ados_col = [col for col in user_df.columns if 'ados_total' in col][0]
    
    X = user_df.drop([participant_col, ados_col], axis=1)
    y = (user_df[ados_col] / 28.0).clip(0, 1)
    groups = user_df[participant_col]
    
    # Select only numeric columns
    X = X.select_dtypes(include=[np.number])
    
    # Handle missing values
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    print(f"✓ Using {len(X.columns)} aggregate features")
    
    # User-level cross-validation
    n_splits = 5
    print(f"\nPerforming {n_splits}-Fold User-Level Cross-Validation...")
    
    gkf = GroupKFold(n_splits=n_splits)
    
    # Store all predictions
    all_predictions = []
    
    # Perform cross-validation
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), 1):
        print(f"\nProcessing Fold {fold_idx}/{n_splits}...")
        
        # Split data
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        test_users = groups.iloc[test_idx]
        
        # Train model and get predictions
        y_pred = train_ensemble_fold(X_train, y_train, X_test)
        
        # Store predictions for this fold
        for user_id, actual, predicted in zip(test_users, y_test, y_pred):
            all_predictions.append({
                'User_ID': user_id,
                'Fold': fold_idx,
                'Actual_Severity_Score': round(actual, 4),
                'Predicted_Severity_Score': round(predicted, 4),
                'Absolute_Error': round(abs(predicted - actual), 4),
                'ADOS_Total': round(actual * 28, 1)
            })
    
    # Create DataFrame
    predictions_df = pd.DataFrame(all_predictions)
    
    # Sort by User ID
    predictions_df = predictions_df.sort_values('User_ID').reset_index(drop=True)
    
    # Add severity level classifications
    def classify_severity(score):
        if score < 0.3:
            return 'Low'
        elif score < 0.6:
            return 'Moderate'
        else:
            return 'High'
    
    predictions_df['Actual_Severity_Level'] = predictions_df['Actual_Severity_Score'].apply(classify_severity)
    predictions_df['Predicted_Severity_Level'] = predictions_df['Predicted_Severity_Score'].apply(classify_severity)
    predictions_df['Level_Match'] = (predictions_df['Actual_Severity_Level'] == 
                                     predictions_df['Predicted_Severity_Level'])
    
    # Save to CSV
    output_file = 'cross_validation_predictions.csv'
    predictions_df.to_csv(output_file, index=False)
    
    print(f"\n{'='*80}")
    print("RESULTS SUMMARY")
    print(f"{'='*80}")
    print(f"\n✓ Predictions saved to: {output_file}")
    print(f"✓ Total users: {len(predictions_df)}")
    print(f"✓ Folds: {n_splits}")
    
    # Calculate statistics
    print(f"\nOverall Statistics:")
    print(f"  Mean Absolute Error: {predictions_df['Absolute_Error'].mean():.4f}")
    print(f"  Median Absolute Error: {predictions_df['Absolute_Error'].median():.4f}")
    print(f"  Max Error: {predictions_df['Absolute_Error'].max():.4f}")
    print(f"  Min Error: {predictions_df['Absolute_Error'].min():.4f}")
    
    print(f"\nSeverity Level Accuracy:")
    accuracy = predictions_df['Level_Match'].sum() / len(predictions_df)
    print(f"  Correct classifications: {predictions_df['Level_Match'].sum()}/{len(predictions_df)}")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    
    # Show sample
    print(f"\n{'='*80}")
    print("SAMPLE PREDICTIONS (First 15 Users)")
    print(f"{'='*80}")
    sample_cols = ['User_ID', 'Fold', 'Actual_Severity_Score', 'Predicted_Severity_Score', 
                   'Absolute_Error', 'Actual_Severity_Level', 'Predicted_Severity_Level']
    print(predictions_df[sample_cols].head(15).to_string(index=False))
    
    # Show best and worst predictions
    print(f"\n{'='*80}")
    print("BEST PREDICTIONS (Lowest Error)")
    print(f"{'='*80}")
    best = predictions_df.nsmallest(5, 'Absolute_Error')[sample_cols]
    print(best.to_string(index=False))
    
    print(f"\n{'='*80}")
    print("WORST PREDICTIONS (Highest Error)")
    print(f"{'='*80}")
    worst = predictions_df.nlargest(5, 'Absolute_Error')[sample_cols]
    print(worst.to_string(index=False))
    
    print(f"\n{'='*80}")
    print("✓ CSV GENERATION COMPLETE!")
    print(f"{'='*80}")
    
    return predictions_df


if __name__ == "__main__":
    results = main()

# Made with Bob
