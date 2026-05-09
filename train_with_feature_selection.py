"""
Feature Selection: Use ONLY Behavioral Features
Exclude: ADOS scores, age, gender, session count
Include: Skeleton tracking, eye gaze, head gaze, engineered movement features
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression, RFE
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from data_loader import DREAMDataLoader
import matplotlib.pyplot as plt
import seaborn as sns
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
    
    # Exclude patterns
    exclude_patterns = [
        'age', 'gender', 'session_count', 'ados', 'participant'
    ]
    
    # Include patterns (behavioral features)
    include_patterns = [
        'head', 'hand', 'elbow', 'wrist', 'shoulder', 'sholder',  # skeleton
        'eye_gaze', 'head_gaze',  # gaze
        'movement', 'coordination', 'symmetry', 'cv'  # engineered
    ]
    
    selected_features = []
    for i, name in enumerate(feature_names):
        name_lower = name.lower()
        
        # Exclude if matches exclude patterns
        if any(pattern in name_lower for pattern in exclude_patterns):
            continue
        
        # Include if matches include patterns
        if any(pattern in name_lower for pattern in include_patterns):
            selected_features.append(i)
    
    X_behavioral = X.iloc[:, selected_features]
    behavioral_names = [feature_names[i] for i in selected_features]
    
    print(f"✓ Selected {len(behavioral_names)} behavioral features")
    print(f"✓ Excluded {len(feature_names) - len(behavioral_names)} demographic/ADOS features")
    
    return X_behavioral, behavioral_names


def select_top_features(X_train, y_train, X_test, feature_names, n_features=100):
    """Select top N features using mutual information"""
    print(f"\nSelecting top {n_features} features using mutual information...")
    
    selector = SelectKBest(mutual_info_regression, k=min(n_features, X_train.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    # Get selected feature names
    selected_indices = selector.get_support(indices=True)
    selected_names = [feature_names[i] for i in selected_indices]
    
    # Get feature scores
    scores = selector.scores_
    feature_scores = [(feature_names[i], scores[i]) for i in selected_indices]
    feature_scores.sort(key=lambda x: x[1], reverse=True)
    
    print(f"✓ Selected {len(selected_names)} features")
    print(f"\nTop 10 most important features:")
    for name, score in feature_scores[:10]:
        print(f"  {name}: {score:.4f}")
    
    return X_train_selected, X_test_selected, selected_names, feature_scores


def train_ensemble(X_train, y_train, X_test):
    """Train ensemble model"""
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    
    models['lgbm'] = LGBMRegressor(
        n_estimators=100, learning_rate=0.03, max_depth=4,
        num_leaves=15, min_child_samples=5, subsample=0.7,
        colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=0.1,
        random_state=42, verbose=-1
    )
    models['lgbm'].fit(X_train_scaled, y_train)
    
    models['rf'] = RandomForestRegressor(
        n_estimators=100, max_depth=6, min_samples_split=15,
        min_samples_leaf=8, random_state=42, n_jobs=-1
    )
    models['rf'].fit(X_train_scaled, y_train)
    
    models['gb'] = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.03, max_depth=3,
        min_samples_split=15, subsample=0.7, random_state=42
    )
    models['gb'].fit(X_train_scaled, y_train)
    
    weights = {'lgbm': 0.5, 'rf': 0.3, 'gb': 0.2}
    predictions = np.zeros(len(X_test_scaled))
    for name, model in models.items():
        pred = model.predict(X_test_scaled)
        predictions += weights[name] * pred
    
    return np.clip(predictions, 0, 1), models, scaler


def main():
    print("=" * 80)
    print("FEATURE SELECTION: BEHAVIORAL FEATURES ONLY")
    print("Excluding: ADOS scores, age, gender, session count")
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
    
    print(f"\n{'='*80}")
    print("COMPARISON: ALL FEATURES vs BEHAVIORAL ONLY")
    print(f"{'='*80}")
    
    # Split data
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=user_ids))
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    test_users = user_ids.iloc[test_idx]
    
    print(f"\nTraining set: {len(train_idx)} users")
    print(f"Test set: {len(test_idx)} users")
    print(f"Test users: {sorted(test_users.tolist())}")
    
    # Test 1: All behavioral features
    print(f"\n{'='*80}")
    print(f"TEST 1: ALL BEHAVIORAL FEATURES ({len(behavioral_names)} features)")
    print(f"{'='*80}")
    
    y_pred_all, _, _ = train_ensemble(X_train, y_train, X_test)
    mae_all = mean_absolute_error(y_test, y_pred_all)
    rmse_all = np.sqrt(mean_squared_error(y_test, y_pred_all))
    r2_all = r2_score(y_test, y_pred_all)
    
    print(f"MAE:  {mae_all:.4f} (±{mae_all*28:.1f} ADOS points)")
    print(f"RMSE: {rmse_all:.4f}")
    print(f"R²:   {r2_all:.4f}")
    
    # Test 2: Top 100 behavioral features
    print(f"\n{'='*80}")
    print("TEST 2: TOP 100 BEHAVIORAL FEATURES (Feature Selection)")
    print(f"{'='*80}")
    
    X_train_selected, X_test_selected, selected_names, feature_scores = select_top_features(
        X_train, y_train, X_test, behavioral_names, n_features=100
    )
    
    y_pred_selected, models, scaler = train_ensemble(X_train_selected, y_train, X_test_selected)
    mae_selected = mean_absolute_error(y_test, y_pred_selected)
    rmse_selected = np.sqrt(mean_squared_error(y_test, y_pred_selected))
    r2_selected = r2_score(y_test, y_pred_selected)
    
    print(f"\nMAE:  {mae_selected:.4f} (±{mae_selected*28:.1f} ADOS points)")
    print(f"RMSE: {rmse_selected:.4f}")
    print(f"R²:   {r2_selected:.4f}")
    
    # Test 3: Top 50 behavioral features
    print(f"\n{'='*80}")
    print("TEST 3: TOP 50 BEHAVIORAL FEATURES (Aggressive Selection)")
    print(f"{'='*80}")
    
    X_train_top50, X_test_top50, top50_names, _ = select_top_features(
        X_train, y_train, X_test, behavioral_names, n_features=50
    )
    
    y_pred_top50, _, _ = train_ensemble(X_train_top50, y_train, X_test_top50)
    mae_top50 = mean_absolute_error(y_test, y_pred_top50)
    rmse_top50 = np.sqrt(mean_squared_error(y_test, y_pred_top50))
    r2_top50 = r2_score(y_test, y_pred_top50)
    
    print(f"\nMAE:  {mae_top50:.4f} (±{mae_top50*28:.1f} ADOS points)")
    print(f"RMSE: {rmse_top50:.4f}")
    print(f"R²:   {r2_top50:.4f}")
    
    # Summary comparison
    print(f"\n{'='*80}")
    print("SUMMARY COMPARISON")
    print(f"{'='*80}")
    print(f"\n{'Approach':<40} {'Features':<12} {'MAE':<10} {'R²':<10}")
    print("-" * 80)
    print(f"{'All Behavioral Features':<40} {len(behavioral_names):<12} {mae_all:<10.4f} {r2_all:<10.4f}")
    print(f"{'Top 100 Features (Selected)':<40} {len(selected_names):<12} {mae_selected:<10.4f} {r2_selected:<10.4f}")
    print(f"{'Top 50 Features (Aggressive)':<40} {len(top50_names):<12} {mae_top50:<10.4f} {r2_top50:<10.4f}")
    
    # Determine best approach
    best_mae = min(mae_all, mae_selected, mae_top50)
    if best_mae == mae_all:
        best_approach = "All Behavioral Features"
        best_features = behavioral_names
        best_predictions = y_pred_all
    elif best_mae == mae_selected:
        best_approach = "Top 100 Features"
        best_features = selected_names
        best_predictions = y_pred_selected
    else:
        best_approach = "Top 50 Features"
        best_features = top50_names
        best_predictions = y_pred_top50
    
    print(f"\n✓ Best approach: {best_approach} (MAE: {best_mae:.4f})")
    
    # Save results
    test_df = pd.DataFrame({
        'User_ID': test_users.values,
        'Actual_Severity_Score': y_test.values.round(4),
        'Predicted_Severity_Score': best_predictions.round(4),
        'Absolute_Error': np.abs(best_predictions - y_test.values).round(4)
    })
    test_df = test_df.sort_values('User_ID').reset_index(drop=True)
    test_df.to_csv('test_data_behavioral_features_only.csv', index=False)
    
    # Save feature list
    with open('selected_behavioral_features.txt', 'w') as f:
        f.write(f"Best Approach: {best_approach}\n")
        f.write(f"Number of Features: {len(best_features)}\n")
        f.write(f"MAE: {best_mae:.4f}\n\n")
        f.write("Selected Features:\n")
        for feat in best_features:
            f.write(f"  - {feat}\n")
    
    print(f"\n✓ Test predictions saved: test_data_behavioral_features_only.csv")
    print(f"✓ Feature list saved: selected_behavioral_features.txt")
    
    print(f"\n{'='*80}")
    print("✓ FEATURE SELECTION COMPLETE!")
    print(f"{'='*80}")
    
    return test_df, best_features


if __name__ == "__main__":
    test_data, features = main()
