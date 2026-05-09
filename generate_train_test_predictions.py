"""
Generate CSV files with predictions for both TRAIN and TEST data
Includes: User_ID, Expected_Severity_Score (0-1), Predicted_Severity_Score (0-1)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression, VarianceThreshold
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from data_loader import DREAMDataLoader
import warnings
warnings.filterwarnings('ignore')


def create_aggregate_features(df):
    """Create user-level aggregate features"""
    print("\nCreating aggregate features per user...")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in [
        'participant_id', 'session_id', 'ados_total', 'severity_score'
    ]]
    
    agg_dict = {}
    for col in feature_cols:
        agg_dict[col] = ['mean', 'std', 'min', 'max']
    
    agg_dict['ados_total'] = 'first'
    agg_dict['age_months'] = 'first'
    
    user_df = df.groupby('participant_id').agg(agg_dict).reset_index()
    user_df.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                       for col in user_df.columns.values]
    
    session_counts = df.groupby('participant_id').size().reset_index(name='session_count')
    user_df = user_df.merge(session_counts, on='participant_id')
    
    # Add coefficient of variation features
    for col in feature_cols[:20]:
        mean_col = f'{col}_mean'
        std_col = f'{col}_std'
        if mean_col in user_df.columns and std_col in user_df.columns:
            user_df[f'{col}_cv'] = user_df[std_col] / (user_df[mean_col].abs() + 1e-10)
    
    print(f"✓ Created {len(user_df.columns)} aggregate features for {len(user_df)} users")
    return user_df


def select_behavioral_features(X, feature_names):
    """Select only behavioral features (exclude demographics and ADOS)"""
    print("\nSelecting ONLY behavioral features...")
    
    exclude_patterns = ['age', 'gender', 'session_count', 'ados', 'participant']
    include_patterns = [
        'head', 'hand', 'elbow', 'wrist', 'shoulder', 'sholder',
        'eye_gaze', 'head_gaze', 'movement', 'coordination', 'symmetry', 'cv'
    ]
    
    selected_features = []
    for i, name in enumerate(feature_names):
        name_lower = name.lower()
        if any(pattern in name_lower for pattern in exclude_patterns):
            continue
        if any(pattern in name_lower for pattern in include_patterns):
            selected_features.append(i)
    
    X_behavioral = X.iloc[:, selected_features]
    behavioral_names = [feature_names[i] for i in selected_features]
    
    print(f"✓ Selected {len(behavioral_names)} behavioral features")
    return X_behavioral, behavioral_names


def remove_low_variance_features(X, feature_names, threshold=0.01):
    """Remove features with low variance"""
    print(f"\nRemoving low variance features (threshold={threshold})...")
    
    selector = VarianceThreshold(threshold=threshold)
    X_filtered = selector.fit_transform(X)
    
    selected_mask = selector.get_support()
    selected_names = [name for name, selected in zip(feature_names, selected_mask) if selected]
    
    removed_count = len(feature_names) - len(selected_names)
    print(f"✓ Removed {removed_count} low variance features")
    print(f"✓ Remaining: {len(selected_names)} features")
    
    return pd.DataFrame(X_filtered, columns=selected_names, index=X.index), selected_names


def mutual_information_selection(X_train, y_train, X_test, feature_names, k=100):
    """Select top K features using Mutual Information"""
    print(f"\nSelecting top {k} features using Mutual Information...")
    
    k = min(k, X_train.shape[1])
    selector = SelectKBest(mutual_info_regression, k=k)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    selected_indices = selector.get_support(indices=True)
    selected_names = [feature_names[i] for i in selected_indices]
    
    print(f"✓ Selected {len(selected_names)} features")
    
    return X_train_selected, X_test_selected, selected_names


def train_ensemble_model(X_train, y_train):
    """Train ensemble of models with optimized hyperparameters"""
    print("\nTraining ensemble model...")
    
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    models = {}
    
    # LightGBM
    models['lgbm'] = LGBMRegressor(
        n_estimators=200, learning_rate=0.02, max_depth=6,
        num_leaves=25, min_child_samples=5, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
        random_state=42, verbose=-1
    )
    models['lgbm'].fit(X_train_scaled, y_train)
    
    # Random Forest
    models['rf'] = RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_split=8,
        min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    models['rf'].fit(X_train_scaled, y_train)
    
    # Gradient Boosting
    models['gb'] = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.02, max_depth=5,
        min_samples_split=8, subsample=0.8, random_state=42
    )
    models['gb'].fit(X_train_scaled, y_train)
    
    print("✓ Ensemble model trained")
    
    return models, scaler


def predict_ensemble(models, scaler, X):
    """Make predictions using ensemble"""
    X_scaled = scaler.transform(X)
    
    weights = {'lgbm': 0.5, 'rf': 0.3, 'gb': 0.2}
    predictions = np.zeros(len(X_scaled))
    
    for name, model in models.items():
        pred = model.predict(X_scaled)
        predictions += weights[name] * pred
    
    return np.clip(predictions, 0, 1)


def main():
    print("=" * 80)
    print("GENERATE TRAIN AND TEST PREDICTIONS CSV")
    print("Using: Mutual Information Feature Selection (Top 100)")
    print("=" * 80)
    
    # Load data
    print("\nLoading DREAM dataset...")
    loader = DREAMDataLoader(dataset_path=".")
    df = loader.load_all_users(user_range=(1, 81))
    print(f"✓ Loaded {len(df)} sessions from {df['participant_id'].nunique()} participants")
    
    # Create aggregate features
    user_df = create_aggregate_features(df)
    
    # Prepare features
    participant_col = 'participant_id'
    ados_col = [col for col in user_df.columns if 'ados_total' in col][0]
    
    X_all = user_df.drop([participant_col, ados_col], axis=1)
    y = (user_df[ados_col] / 28.0).clip(0, 1)
    user_ids = user_df[participant_col]
    
    X_all = X_all.select_dtypes(include=[np.number])
    X_all = X_all.fillna(X_all.median())
    X_all = X_all.replace([np.inf, -np.inf], np.nan)
    X_all = X_all.fillna(0)
    
    all_feature_names = X_all.columns.tolist()
    
    # Select behavioral features only
    X, behavioral_names = select_behavioral_features(X_all, all_feature_names)
    
    # Remove low variance features
    X, behavioral_names = remove_low_variance_features(X, behavioral_names, threshold=0.01)
    
    # Split data
    print("\nSplitting data into train and test sets...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=user_ids))
    
    X_train, X_test = X.iloc[train_idx].values, X.iloc[test_idx].values
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_users = user_ids.iloc[train_idx]
    test_users = user_ids.iloc[test_idx]
    
    print(f"✓ Training set: {len(train_idx)} users")
    print(f"✓ Test set: {len(test_idx)} users")
    
    # Apply Mutual Information feature selection
    X_train_selected, X_test_selected, selected_names = mutual_information_selection(
        X_train, y_train, X_test, behavioral_names, k=100
    )
    
    # Train ensemble model
    models, scaler = train_ensemble_model(X_train_selected, y_train)
    
    # Generate predictions for TRAIN data
    print("\nGenerating predictions for TRAIN data...")
    train_predictions = predict_ensemble(models, scaler, X_train_selected)
    
    train_df = pd.DataFrame({
        'User_ID': train_users.values,
        'Expected_Severity_Score': y_train.values.round(4),
        'Predicted_Severity_Score': train_predictions.round(4),
        'Absolute_Error': np.abs(train_predictions - y_train.values).round(4)
    })
    train_df = train_df.sort_values('User_ID').reset_index(drop=True)
    
    # Generate predictions for TEST data
    print("Generating predictions for TEST data...")
    test_predictions = predict_ensemble(models, scaler, X_test_selected)
    
    test_df = pd.DataFrame({
        'User_ID': test_users.values,
        'Expected_Severity_Score': y_test.values.round(4),
        'Predicted_Severity_Score': test_predictions.round(4),
        'Absolute_Error': np.abs(test_predictions - y_test.values).round(4)
    })
    test_df = test_df.sort_values('User_ID').reset_index(drop=True)
    
    # Save CSV files
    train_csv = 'train_predictions_with_scores.csv'
    test_csv = 'test_predictions_with_scores.csv'
    
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    
    print(f"\n{'='*80}")
    print("RESULTS SUMMARY")
    print(f"{'='*80}")
    
    # Train statistics
    train_mae = train_df['Absolute_Error'].mean()
    train_rmse = np.sqrt((train_df['Absolute_Error'] ** 2).mean())
    
    print(f"\nTRAIN DATA ({len(train_df)} users):")
    print(f"  MAE:  {train_mae:.4f} (±{train_mae*28:.1f} ADOS points)")
    print(f"  RMSE: {train_rmse:.4f}")
    print(f"  File: {train_csv}")
    
    # Test statistics
    test_mae = test_df['Absolute_Error'].mean()
    test_rmse = np.sqrt((test_df['Absolute_Error'] ** 2).mean())
    
    print(f"\nTEST DATA ({len(test_df)} users):")
    print(f"  MAE:  {test_mae:.4f} (±{test_mae*28:.1f} ADOS points)")
    print(f"  RMSE: {test_rmse:.4f}")
    print(f"  File: {test_csv}")
    
    # Show sample data
    print(f"\n{'='*80}")
    print("SAMPLE TRAIN DATA (first 10 users)")
    print(f"{'='*80}")
    print(train_df.head(10).to_string(index=False))
    
    print(f"\n{'='*80}")
    print("SAMPLE TEST DATA (all users)")
    print(f"{'='*80}")
    print(test_df.to_string(index=False))
    
    print(f"\n{'='*80}")
    print("✓ CSV FILES GENERATED SUCCESSFULLY!")
    print(f"{'='*80}")
    print(f"\n✓ Train predictions: {train_csv}")
    print(f"✓ Test predictions:  {test_csv}")
    print(f"\nColumns in both files:")
    print(f"  - User_ID: Participant identifier")
    print(f"  - Expected_Severity_Score: Actual severity (0-1 scale)")
    print(f"  - Predicted_Severity_Score: Model prediction (0-1 scale)")
    print(f"  - Absolute_Error: |Predicted - Expected|")
    
    return train_df, test_df


if __name__ == "__main__":
    train_data, test_data = main()

# Made with Bob
