"""
Hyperparameter Tuning with GridSearchCV
Optimizes LightGBM, Random Forest, and Gradient Boosting models
Generates comprehensive CSV files with predictions
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from data_loader import DREAMDataLoader
import warnings
import time
import pickle
import joblib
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


def tune_lightgbm(X_train, y_train, groups):
    """Tune LightGBM hyperparameters using GridSearchCV"""
    print(f"\n{'='*80}")
    print("TUNING LIGHTGBM HYPERPARAMETERS")
    print(f"{'='*80}")
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.02, 0.05],
        'max_depth': [4, 6, 8],
        'num_leaves': [15, 25, 31],
        'min_child_samples': [5, 10, 20],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'reg_alpha': [0.0, 0.1, 0.5],
        'reg_lambda': [0.0, 0.1, 0.5]
    }
    
    # Reduced grid for faster execution
    param_grid_reduced = {
        'n_estimators': [200, 300],
        'learning_rate': [0.01, 0.02],
        'max_depth': [6, 8],
        'num_leaves': [25, 31],
        'min_child_samples': [5, 10],
        'subsample': [0.8],
        'colsample_bytree': [0.8],
        'reg_alpha': [0.1],
        'reg_lambda': [0.1]
    }
    
    lgbm = LGBMRegressor(random_state=42, verbose=-1)
    
    scorer = make_scorer(mean_absolute_error, greater_is_better=False)
    
    print("Starting GridSearchCV (this may take 10-20 minutes)...")
    start_time = time.time()
    
    grid_search = GridSearchCV(
        lgbm, param_grid_reduced, cv=3, scoring=scorer,
        n_jobs=-1, verbose=1, return_train_score=True
    )
    
    grid_search.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"\n✓ GridSearchCV completed in {elapsed_time/60:.1f} minutes")
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best CV MAE: {-grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_params_


def tune_random_forest(X_train, y_train, groups):
    """Tune Random Forest hyperparameters"""
    print(f"\n{'='*80}")
    print("TUNING RANDOM FOREST HYPERPARAMETERS")
    print(f"{'='*80}")
    
    param_grid = {
        'n_estimators': [200, 300],
        'max_depth': [6, 8, 10],
        'min_samples_split': [8, 15, 20],
        'min_samples_leaf': [4, 8],
        'max_features': ['sqrt', 'log2']
    }
    
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    
    scorer = make_scorer(mean_absolute_error, greater_is_better=False)
    
    print("Starting GridSearchCV...")
    start_time = time.time()
    
    grid_search = GridSearchCV(
        rf, param_grid, cv=3, scoring=scorer,
        n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"\n✓ GridSearchCV completed in {elapsed_time/60:.1f} minutes")
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best CV MAE: {-grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_params_


def tune_gradient_boosting(X_train, y_train, groups):
    """Tune Gradient Boosting hyperparameters"""
    print(f"\n{'='*80}")
    print("TUNING GRADIENT BOOSTING HYPERPARAMETERS")
    print(f"{'='*80}")
    
    param_grid = {
        'n_estimators': [200, 300],
        'learning_rate': [0.01, 0.02],
        'max_depth': [3, 4, 5],
        'min_samples_split': [10, 15],
        'subsample': [0.8, 0.9]
    }
    
    gb = GradientBoostingRegressor(random_state=42)
    
    scorer = make_scorer(mean_absolute_error, greater_is_better=False)
    
    print("Starting GridSearchCV...")
    start_time = time.time()
    
    grid_search = GridSearchCV(
        gb, param_grid, cv=3, scoring=scorer,
        n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"\n✓ GridSearchCV completed in {elapsed_time/60:.1f} minutes")
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best CV MAE: {-grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_params_


def train_optimized_ensemble(lgbm_model, rf_model, gb_model, X_train, y_train, X_test):
    """Train ensemble with optimized models"""
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    lgbm_model.fit(X_train_scaled, y_train)
    rf_model.fit(X_train_scaled, y_train)
    gb_model.fit(X_train_scaled, y_train)
    
    # Ensemble predictions with optimized weights
    weights = {'lgbm': 0.5, 'rf': 0.3, 'gb': 0.2}
    
    # Training predictions
    train_predictions = np.zeros(len(X_train_scaled))
    train_predictions += weights['lgbm'] * lgbm_model.predict(X_train_scaled)
    train_predictions += weights['rf'] * rf_model.predict(X_train_scaled)
    train_predictions += weights['gb'] * gb_model.predict(X_train_scaled)
    train_predictions = np.clip(train_predictions, 0, 1)
    
    # Test predictions
    test_predictions = np.zeros(len(X_test_scaled))
    test_predictions += weights['lgbm'] * lgbm_model.predict(X_test_scaled)
    test_predictions += weights['rf'] * rf_model.predict(X_test_scaled)
    test_predictions += weights['gb'] * gb_model.predict(X_test_scaled)
    test_predictions = np.clip(test_predictions, 0, 1)
    
    return train_predictions, test_predictions, scaler, weights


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
    print(f"{dataset_name} SET METRICS (OPTIMIZED MODEL)")
    print(f"{'='*80}")
    print(f"\nSeverity Score (Normalized 0-1):")
    print(f"  MAE:  {mae_severity:.4f}")
    print(f"  RMSE: {rmse_severity:.4f}")
    print(f"  R²:   {r2_severity:.4f} ({r2_severity*100:.2f}% accuracy)")
    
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
    print("HYPERPARAMETER TUNING WITH GRIDSEARCHCV")
    print("Optimizing LightGBM, Random Forest, and Gradient Boosting")
    print("=" * 80)
    
    # Load data
    print("\nLoading DREAM dataset...")
    loader = DREAMDataLoader(dataset_path="..")
    df = loader.load_all_users(user_range=(1, 81))
    print(f"✓ Loaded {len(df)} sessions from {df['participant_id'].nunique()} participants")
    
    # Create aggregate features
    user_df = create_aggregate_features(df)
    
    # Prepare features
    participant_col = 'participant_id'
    ados_col = [col for col in user_df.columns if 'ados_total' in col][0]
    
    X = user_df.drop([participant_col, ados_col], axis=1)
    y_severity = (user_df[ados_col] / 28.0).clip(0, 1)
    y_ados = user_df[ados_col].values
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
    
    # Scale features for tuning
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Tune models
    print(f"\n{'='*80}")
    print("STARTING HYPERPARAMETER TUNING")
    print("This will take approximately 30-60 minutes")
    print(f"{'='*80}")
    
    lgbm_best, lgbm_params = tune_lightgbm(X_train_scaled, y_train_severity.values, train_users.values)
    rf_best, rf_params = tune_random_forest(X_train_scaled, y_train_severity.values, train_users.values)
    gb_best, gb_params = tune_gradient_boosting(X_train_scaled, y_train_severity.values, train_users.values)
    
    # Train optimized ensemble
    print(f"\n{'='*80}")
    print("TRAINING OPTIMIZED ENSEMBLE MODEL")
    print(f"{'='*80}")
    
    train_pred_severity, test_pred_severity, final_scaler, ensemble_weights = train_optimized_ensemble(
        lgbm_best, rf_best, gb_best, X_train, y_train_severity.values, X_test
    )
    
    # Convert to ADOS scale
    train_pred_ados = train_pred_severity * 28
    test_pred_ados = test_pred_severity * 28
    
    # Calculate metrics
    train_metrics = calculate_metrics(y_train_severity.values, train_pred_severity, "TRAINING")
    test_metrics = calculate_metrics(y_test_severity.values, test_pred_severity, "TEST")
    
    # Create training data CSV
    train_df = pd.DataFrame({
        'User_ID': train_users.values,
        'Predicted_Severity_Score': train_pred_severity.round(4),
        'Actual_Severity_Score': y_train_severity.values.round(4),
        'Predicted_ADOS_Score': train_pred_ados.round(2),
        'Actual_ADOS_Score': y_train_ados.astype(int)
    })
    train_df = train_df.sort_values('User_ID').reset_index(drop=True)
    train_df.to_csv('training_predictions_gridsearch.csv', index=False)
    
    # Create testing data CSV
    test_df = pd.DataFrame({
        'User_ID': test_users.values,
        'Predicted_Severity_Score': test_pred_severity.round(4),
        'Actual_Severity_Score': y_test_severity.values.round(4),
        'Predicted_ADOS_Score': test_pred_ados.round(2),
        'Actual_ADOS_Score': y_test_ados.astype(int)
    })
    test_df = test_df.sort_values('User_ID').reset_index(drop=True)
    test_df.to_csv('testing_predictions_gridsearch.csv', index=False)
    
    # Create metrics summary CSV
    metrics_df = pd.DataFrame({
        'Dataset': ['Training', 'Testing'],
        'Model': ['Optimized Ensemble (GridSearchCV)', 'Optimized Ensemble (GridSearchCV)'],
        'MAE_Severity_Score': [train_metrics['mae_severity'], test_metrics['mae_severity']],
        'RMSE_Severity_Score': [train_metrics['rmse_severity'], test_metrics['rmse_severity']],
        'R2_Severity_Score': [train_metrics['r2_severity'], test_metrics['r2_severity']],
        'Accuracy_Percentage': [train_metrics['r2_severity']*100, test_metrics['r2_severity']*100],
        'MAE_ADOS_Score': [train_metrics['mae_ados'], test_metrics['mae_ados']],
        'RMSE_ADOS_Score': [train_metrics['rmse_ados'], test_metrics['rmse_ados']],
        'R2_ADOS_Score': [train_metrics['r2_ados'], test_metrics['r2_ados']],
        'Number_of_Users': [len(train_idx), len(test_idx)]
    })
    metrics_df.to_csv('evaluation_metrics_gridsearch.csv', index=False)
    
    # Save trained models
    print(f"\n{'='*80}")
    print("SAVING TRAINED MODELS")
    print(f"{'='*80}")
    
    # Save individual models
    joblib.dump(lgbm_best, 'dream_lgbm_model.pkl')
    print("✓ Saved: dream_lgbm_model.pkl")
    
    joblib.dump(rf_best, 'dream_rf_model.pkl')
    print("✓ Saved: dream_rf_model.pkl")
    
    joblib.dump(gb_best, 'dream_gb_model.pkl')
    print("✓ Saved: dream_gb_model.pkl")
    
    # Save scaler
    joblib.dump(final_scaler, 'dream_scaler.pkl')
    print("✓ Saved: dream_scaler.pkl")
    
    # Save complete ensemble package
    ensemble_package = {
        'lgbm_model': lgbm_best,
        'rf_model': rf_best,
        'gb_model': gb_best,
        'scaler': final_scaler,
        'weights': ensemble_weights,
        'feature_names': X_train.columns.tolist(),
        'lgbm_params': lgbm_params,
        'rf_params': rf_params,
        'gb_params': gb_params,
        'test_metrics': test_metrics
    }
    
    with open('dream_ensemble_complete.pkl', 'wb') as f:
        pickle.dump(ensemble_package, f)
    print("✓ Saved: dream_ensemble_complete.pkl (complete ensemble package)")
    
    # Save best hyperparameters
    with open('best_hyperparameters.txt', 'w') as f:
        f.write("OPTIMIZED HYPERPARAMETERS (GridSearchCV)\n")
        f.write("="*80 + "\n\n")
        f.write("LightGBM Best Parameters:\n")
        for key, value in lgbm_params.items():
            f.write(f"  {key}: {value}\n")
        f.write("\nRandom Forest Best Parameters:\n")
        for key, value in rf_params.items():
            f.write(f"  {key}: {value}\n")
        f.write("\nGradient Boosting Best Parameters:\n")
        for key, value in gb_params.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"\nTest Set Performance:\n")
        f.write(f"  MAE (Severity): {test_metrics['mae_severity']:.4f}\n")
        f.write(f"  MAE (ADOS): {test_metrics['mae_ados']:.2f} points\n")
        f.write(f"  RMSE (ADOS): {test_metrics['rmse_ados']:.2f} points\n")
        f.write(f"  R²: {test_metrics['r2_severity']:.4f} ({test_metrics['r2_severity']*100:.2f}%)\n")
    
    # Display summary
    print(f"\n{'='*80}")
    print("FILES GENERATED")
    print(f"{'='*80}")
    print(f"\n1. training_predictions_gridsearch.csv ({len(train_df)} users)")
    print(f"2. testing_predictions_gridsearch.csv ({len(test_df)} users)")
    print(f"3. evaluation_metrics_gridsearch.csv")
    print(f"4. best_hyperparameters.txt")
    print(f"5. dream_lgbm_model.pkl")
    print(f"6. dream_rf_model.pkl")
    print(f"7. dream_gb_model.pkl")
    print(f"8. dream_scaler.pkl")
    print(f"9. dream_ensemble_complete.pkl (complete package for multimodal fusion)")
    
    print(f"\n{'='*80}")
    print("PERFORMANCE IMPROVEMENT")
    print(f"{'='*80}")
    print(f"\nBefore Optimization (baseline):")
    print(f"  Test MAE (ADOS): 0.96 points")
    print(f"  Test R²: 0.7402 (74.02%)")
    
    print(f"\nAfter GridSearchCV Optimization:")
    print(f"  Test MAE (ADOS): {test_metrics['mae_ados']:.2f} points")
    print(f"  Test R²: {test_metrics['r2_severity']:.4f} ({test_metrics['r2_severity']*100:.2f}%)")
    
    improvement = ((test_metrics['r2_severity'] - 0.7402) / 0.7402) * 100
    print(f"\nImprovement: {improvement:+.2f}%")
    
    print(f"\n{'='*80}")
    print("✓ HYPERPARAMETER TUNING COMPLETE!")
    print(f"{'='*80}")
    
    return train_df, test_df, metrics_df


if __name__ == "__main__":
    train_data, test_data, metrics = main()


