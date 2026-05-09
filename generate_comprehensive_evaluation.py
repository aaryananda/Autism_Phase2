"""
Comprehensive Evaluation: Generate detailed predictions and metrics
for both training and testing data with ADOS scores and severity scores
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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
    
    for col in feature_cols[:20]:
        mean_col = f'{col}_mean'
        std_col = f'{col}_std'
        if mean_col in user_df.columns and std_col in user_df.columns:
            user_df[f'{col}_cv'] = user_df[std_col] / (user_df[mean_col].abs() + 1e-10)
    
    print(f"✓ Created {len(user_df.columns)} aggregate features for {len(user_df)} users")
    return user_df


def train_ensemble(X_train, y_train, X_test):
    """Train ensemble model and return predictions"""
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    
    # LightGBM
    models['lgbm'] = LGBMRegressor(
        n_estimators=100, learning_rate=0.03, max_depth=4,
        num_leaves=15, min_child_samples=5, subsample=0.7,
        colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=0.1,
        random_state=42, verbose=-1
    )
    models['lgbm'].fit(X_train_scaled, y_train)
    
    # Random Forest
    models['rf'] = RandomForestRegressor(
        n_estimators=100, max_depth=6, min_samples_split=15,
        min_samples_leaf=8, random_state=42, n_jobs=-1
    )
    models['rf'].fit(X_train_scaled, y_train)
    
    # Gradient Boosting
    models['gb'] = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.03, max_depth=3,
        min_samples_split=15, subsample=0.7, random_state=42
    )
    models['gb'].fit(X_train_scaled, y_train)
    
    # Ensemble predictions
    weights = {'lgbm': 0.5, 'rf': 0.3, 'gb': 0.2}
    
    # Training predictions
    train_predictions = np.zeros(len(X_train_scaled))
    for name, model in models.items():
        pred = model.predict(X_train_scaled)
        train_predictions += weights[name] * pred
    train_predictions = np.clip(train_predictions, 0, 1)
    
    # Test predictions
    test_predictions = np.zeros(len(X_test_scaled))
    for name, model in models.items():
        pred = model.predict(X_test_scaled)
        test_predictions += weights[name] * pred
    test_predictions = np.clip(test_predictions, 0, 1)
    
    return train_predictions, test_predictions, models, scaler


def calculate_metrics(y_true, y_pred, dataset_name):
    """Calculate and display metrics"""
    # Severity score metrics (0-1 scale)
    mae_severity = mean_absolute_error(y_true, y_pred)
    rmse_severity = np.sqrt(mean_squared_error(y_true, y_pred))
    r2_severity = r2_score(y_true, y_pred)
    
    # ADOS score metrics (0-28 scale)
    y_true_ados = y_true * 28
    y_pred_ados = y_pred * 28
    mae_ados = mean_absolute_error(y_true_ados, y_pred_ados)
    rmse_ados = np.sqrt(mean_squared_error(y_true_ados, y_pred_ados))
    r2_ados = r2_score(y_true_ados, y_pred_ados)
    
    print(f"\n{'='*80}")
    print(f"{dataset_name} SET METRICS")
    print(f"{'='*80}")
    print(f"\nSeverity Score (Normalized 0-1):")
    print(f"  MAE:  {mae_severity:.4f}")
    print(f"  RMSE: {rmse_severity:.4f}")
    print(f"  R²:   {r2_severity:.4f}")
    
    print(f"\nADOS Score (0-28 scale):")
    print(f"  MAE:  {mae_ados:.4f} points")
    print(f"  RMSE: {rmse_ados:.4f} points")
    print(f"  R²:   {r2_ados:.4f}")
    
    return {
        'mae_severity': mae_severity,
        'rmse_severity': rmse_severity,
        'r2_severity': r2_severity,
        'mae_ados': mae_ados,
        'rmse_ados': rmse_ados,
        'r2_ados': r2_ados
    }


def main():
    print("=" * 80)
    print("COMPREHENSIVE EVALUATION: TRAINING AND TESTING DATA")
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
    
    X = user_df.drop([participant_col, ados_col], axis=1)
    y_severity = (user_df[ados_col] / 28.0).clip(0, 1)  # Normalized severity (0-1)
    y_ados = user_df[ados_col].values  # Original ADOS scores (0-28)
    user_ids = user_df[participant_col]
    
    # Clean features
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    print(f"\nTotal features: {X.shape[1]}")
    print(f"Total users: {len(user_ids)}")
    
    # Split data (80/20)
    print(f"\n{'='*80}")
    print("CREATING TRAIN/TEST SPLIT (80/20)")
    print(f"{'='*80}")
    
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y_severity, groups=user_ids))
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train_severity, y_test_severity = y_severity.iloc[train_idx], y_severity.iloc[test_idx]
    y_train_ados, y_test_ados = y_ados[train_idx], y_ados[test_idx]
    train_users, test_users = user_ids.iloc[train_idx], user_ids.iloc[test_idx]
    
    print(f"\nTraining set: {len(train_idx)} users")
    print(f"Test set: {len(test_idx)} users")
    print(f"\nTraining users: {sorted(train_users.tolist())}")
    print(f"Test users: {sorted(test_users.tolist())}")
    
    # Train model
    print(f"\n{'='*80}")
    print("TRAINING ENSEMBLE MODEL")
    print(f"{'='*80}")
    
    train_pred_severity, test_pred_severity, models, scaler = train_ensemble(
        X_train, y_train_severity, X_test
    )
    
    # Convert predictions to ADOS scale
    train_pred_ados = train_pred_severity * 28
    test_pred_ados = test_pred_severity * 28
    
    # Calculate metrics
    train_metrics = calculate_metrics(y_train_severity, train_pred_severity, "TRAINING")
    test_metrics = calculate_metrics(y_test_severity, test_pred_severity, "TEST")
    
    # Create training data CSV
    train_df = pd.DataFrame({
        'User_ID': train_users.values,
        'Predicted_Severity_Score': train_pred_severity.round(4),
        'Actual_Severity_Score': y_train_severity.values.round(4),
        'Predicted_ADOS_Score': train_pred_ados.round(2),
        'Actual_ADOS_Score': y_train_ados.round(0).astype(int)
    })
    train_df = train_df.sort_values('User_ID').reset_index(drop=True)
    train_df.to_csv('training_predictions_detailed.csv', index=False)
    
    # Create testing data CSV
    test_df = pd.DataFrame({
        'User_ID': test_users.values,
        'Predicted_Severity_Score': test_pred_severity.round(4),
        'Actual_Severity_Score': y_test_severity.values.round(4),
        'Predicted_ADOS_Score': test_pred_ados.round(2),
        'Actual_ADOS_Score': y_test_ados.round(0).astype(int)
    })
    test_df = test_df.sort_values('User_ID').reset_index(drop=True)
    test_df.to_csv('testing_predictions_detailed.csv', index=False)
    
    # Create combined metrics CSV
    metrics_df = pd.DataFrame({
        'Dataset': ['Training', 'Testing'],
        'MAE_Severity_Score': [train_metrics['mae_severity'], test_metrics['mae_severity']],
        'RMSE_Severity_Score': [train_metrics['rmse_severity'], test_metrics['rmse_severity']],
        'R2_Severity_Score': [train_metrics['r2_severity'], test_metrics['r2_severity']],
        'MAE_ADOS_Score': [train_metrics['mae_ados'], test_metrics['mae_ados']],
        'RMSE_ADOS_Score': [train_metrics['rmse_ados'], test_metrics['rmse_ados']],
        'R2_ADOS_Score': [train_metrics['r2_ados'], test_metrics['r2_ados']],
        'Number_of_Users': [len(train_idx), len(test_idx)]
    })
    metrics_df.to_csv('evaluation_metrics_summary.csv', index=False)
    
    # Display summary
    print(f"\n{'='*80}")
    print("FILES GENERATED")
    print(f"{'='*80}")
    print(f"\n1. training_predictions_detailed.csv ({len(train_df)} users)")
    print(f"   Columns: User_ID, Predicted_Severity_Score, Actual_Severity_Score,")
    print(f"            Predicted_ADOS_Score, Actual_ADOS_Score")
    
    print(f"\n2. testing_predictions_detailed.csv ({len(test_df)} users)")
    print(f"   Columns: User_ID, Predicted_Severity_Score, Actual_Severity_Score,")
    print(f"            Predicted_ADOS_Score, Actual_ADOS_Score")
    
    print(f"\n3. evaluation_metrics_summary.csv")
    print(f"   Contains: MAE, RMSE, R² for both Severity Score and ADOS Score")
    
    print(f"\n{'='*80}")
    print("OVERALL SUMMARY")
    print(f"{'='*80}")
    print(f"\nTraining Set ({len(train_idx)} users):")
    print(f"  Severity Score MAE:  {train_metrics['mae_severity']:.4f}")
    print(f"  ADOS Score MAE:      {train_metrics['mae_ados']:.2f} points")
    
    print(f"\nTest Set ({len(test_idx)} users):")
    print(f"  Severity Score MAE:  {test_metrics['mae_severity']:.4f}")
    print(f"  ADOS Score MAE:      {test_metrics['mae_ados']:.2f} points")
    
    print(f"\n{'='*80}")
    print("✓ COMPREHENSIVE EVALUATION COMPLETE!")
    print(f"{'='*80}")
    
    return train_df, test_df, metrics_df


if __name__ == "__main__":
    train_data, test_data, metrics = main()

# Made with Bob
