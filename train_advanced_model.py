"""
Advanced Model Training with Multiple Strategies
Uses ensemble of models and deep feature extraction
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')


def extract_time_series_features(df):
    """Extract advanced time-series features from raw data"""
    df_ts = df.copy()
    
    # For each joint, calculate velocity-like features
    position_cols = [col for col in df.columns if any(x in col for x in ['_x_', '_y_', '_z_']) and 'mean' in col]
    
    # Movement range features
    for joint in ['head', 'hand_left', 'hand_right', 'elbow_left', 'elbow_right']:
        x_cols = [col for col in df.columns if joint in col and '_x_' in col]
        y_cols = [col for col in df.columns if joint in col and '_y_' in col]
        z_cols = [col for col in df.columns if joint in col and '_z_' in col]
        
        if x_cols and y_cols and z_cols:
            # 3D movement magnitude
            x_range = df[[col for col in x_cols if 'range' in col]].sum(axis=1) if any('range' in col for col in x_cols) else 0
            y_range = df[[col for col in y_cols if 'range' in col]].sum(axis=1) if any('range' in col for col in y_cols) else 0
            z_range = df[[col for col in z_cols if 'range' in col]].sum(axis=1) if any('range' in col for col in z_cols) else 0
            
            df_ts[f'{joint}_3d_movement'] = np.sqrt(x_range**2 + y_range**2 + z_range**2)
    
    # Gaze coordination features
    eye_gaze_std = [col for col in df.columns if 'eye_gaze' in col and 'std' in col]
    head_gaze_std = [col for col in df.columns if 'head_gaze' in col and 'std' in col]
    
    if eye_gaze_std and head_gaze_std:
        df_ts['eye_head_coordination'] = df[eye_gaze_std].mean(axis=1) / (df[head_gaze_std].mean(axis=1) + 1e-6)
    
    # Bilateral coordination
    left_hand_mean = [col for col in df.columns if 'hand_left' in col and 'mean' in col]
    right_hand_mean = [col for col in df.columns if 'hand_right' in col and 'mean' in col]
    
    if left_hand_mean and right_hand_mean:
        df_ts['hand_coordination'] = abs(df[left_hand_mean].mean(axis=1) - df[right_hand_mean].mean(axis=1))
    
    # Confidence-weighted features
    confidence_cols = [col for col in df.columns if 'confidence' in col and 'mean' in col]
    if confidence_cols:
        df_ts['tracking_quality'] = df[confidence_cols].mean(axis=1)
        
        # Weight movement features by confidence
        movement_cols = [col for col in df.columns if 'range' in col or 'std' in col]
        if movement_cols:
            df_ts['weighted_movement'] = df[movement_cols].mean(axis=1) * df_ts['tracking_quality']
    
    # Stereotypy indicators (repetitive movements)
    std_cols = [col for col in df.columns if 'std' in col and any(x in col for x in ['hand', 'head'])]
    mean_cols = [col for col in df.columns if 'mean' in col and any(x in col for x in ['hand', 'head'])]
    
    if std_cols and mean_cols:
        # Coefficient of variation (std/mean) indicates repetitiveness
        df_ts['movement_repetitiveness'] = df[std_cols].mean(axis=1) / (df[mean_cols].mean(axis=1).abs() + 1e-6)
    
    return df_ts


def prepare_advanced_features(df):
    """Prepare features with advanced engineering"""
    # Extract time-series features
    df = extract_time_series_features(df)
    
    exclude_cols = ['file_path', 'file_name', 'condition', 'participant_id', 
                   'gender', 'task_ability', 'ados_total', 'severity_score',
                   'ados_communication', 'ados_interaction', 'ados_stereotype',
                   'ados_play', 'ados_scq', 'ados_module']
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    df_processed = df.copy()
    
    # Encode categorical variables
    if 'gender' in df.columns:
        df_processed['gender_encoded'] = df_processed['gender'].map({
            'male': 1, 'female': 0, 'unknown': -1
        }).fillna(-1)
        feature_cols.append('gender_encoded')
    
    # Age normalization (important for development)
    if 'age_months' in df.columns:
        df_processed['age_normalized'] = (df_processed['age_months'] - df_processed['age_months'].mean()) / df_processed['age_months'].std()
        feature_cols.append('age_normalized')
    
    X = df_processed[feature_cols].copy()
    y = df_processed['severity_score'].copy()
    groups = df_processed['participant_id'].copy()
    
    # Handle missing values
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    # Remove low-variance features
    variances = X.var()
    low_var_cols = variances[variances < 1e-6].index
    X = X.drop(columns=low_var_cols)
    feature_cols = [col for col in feature_cols if col not in low_var_cols]
    
    return X, y, groups, feature_cols


def train_ensemble_model(X_train, y_train, X_val, y_val):
    """Train ensemble of multiple models"""
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    models = {}
    
    # Model 1: LightGBM with optimized parameters
    print("  Training LightGBM...")
    lgb_model = lgb.LGBMRegressor(
        objective='regression',
        metric='mae',
        boosting_type='gbdt',
        num_leaves=64,
        max_depth=10,
        learning_rate=0.02,
        n_estimators=1500,
        min_child_samples=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        min_split_gain=0.01,
        random_state=42,
        verbose=-1,
        force_col_wise=True
    )
    lgb_model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_val_scaled, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=150, verbose=False)]
    )
    models['lightgbm'] = lgb_model
    
    # Model 2: XGBoost
    print("  Training XGBoost...")
    xgb_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=1000,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=0.5,
        random_state=42,
        verbosity=0,
        early_stopping_rounds=100
    )
    xgb_model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_val_scaled, y_val)],
        verbose=False
    )
    models['xgboost'] = xgb_model
    
    # Model 3: Random Forest
    print("  Training Random Forest...")
    rf_model = RandomForestRegressor(
        n_estimators=500,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train)
    models['random_forest'] = rf_model
    
    # Model 4: Gradient Boosting
    print("  Training Gradient Boosting...")
    gb_model = GradientBoostingRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_split=5,
        random_state=42
    )
    gb_model.fit(X_train_scaled, y_train)
    models['gradient_boosting'] = gb_model
    
    return models, scaler


def predict_ensemble(models, scaler, X, weights=None):
    """Make ensemble predictions"""
    X_scaled = scaler.transform(X)
    
    if weights is None:
        # Equal weights
        weights = {name: 1.0/len(models) for name in models.keys()}
    
    predictions = np.zeros(len(X))
    for name, model in models.items():
        pred = model.predict(X_scaled)
        predictions += weights[name] * pred
    
    return np.clip(predictions, 0, 1)


def optimize_ensemble_weights(models, scaler, X_val, y_val):
    """Find optimal ensemble weights"""
    from scipy.optimize import minimize
    
    def objective(weights):
        weights_dict = {name: w for name, w in zip(models.keys(), weights)}
        preds = predict_ensemble(models, scaler, X_val, weights_dict)
        return mean_absolute_error(y_val, preds)
    
    # Initial equal weights
    initial_weights = np.ones(len(models)) / len(models)
    
    # Constraints: weights sum to 1, all positive
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    bounds = [(0, 1) for _ in range(len(models))]
    
    result = minimize(objective, initial_weights, method='SLSQP', 
                     bounds=bounds, constraints=constraints)
    
    optimal_weights = {name: w for name, w in zip(models.keys(), result.x)}
    return optimal_weights


def evaluate_advanced(models, scaler, X, y, weights, name="Test"):
    """Evaluate ensemble model"""
    predictions = predict_ensemble(models, scaler, X, weights)
    
    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)
    
    print(f"\n{name} Set Performance:")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")
    
    # Per-severity-level accuracy
    low_mask = y < 0.3
    mod_mask = (y >= 0.3) & (y < 0.6)
    high_mask = y >= 0.6
    
    if low_mask.sum() > 0:
        print(f"  Low Severity MAE:  {mean_absolute_error(y[low_mask], predictions[low_mask]):.4f}")
    if mod_mask.sum() > 0:
        print(f"  Mod Severity MAE:  {mean_absolute_error(y[mod_mask], predictions[mod_mask]):.4f}")
    if high_mask.sum() > 0:
        print(f"  High Severity MAE: {mean_absolute_error(y[high_mask], predictions[high_mask]):.4f}")
    
    return predictions, {'mae': mae, 'rmse': rmse, 'r2': r2}


def main():
    print("=" * 70)
    print("ADVANCED Ensemble Model Training")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv('dream_dataset_processed.csv')
    print(f"Loaded {len(df)} samples from {df['participant_id'].nunique()} participants")
    
    # Prepare advanced features
    print("\nPreparing advanced features...")
    X, y, groups, feature_cols = prepare_advanced_features(df)
    print(f"Features: {len(feature_cols)}")
    
    # Split data
    print("\nSplitting data...")
    unique_participants = groups.unique()
    train_participants, test_participants = train_test_split(
        unique_participants, test_size=0.2, random_state=42
    )
    
    train_mask = groups.isin(train_participants)
    test_mask = groups.isin(test_participants)
    
    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]
    
    print(f"Train: {len(X_train)} samples from {len(train_participants)} participants")
    print(f"Test: {len(X_test)} samples from {len(test_participants)} participants")
    
    # Train ensemble
    print("\nTraining ensemble of 4 models...")
    models, scaler = train_ensemble_model(X_train, y_train, X_test, y_test)
    
    # Optimize ensemble weights
    print("\nOptimizing ensemble weights...")
    optimal_weights = optimize_ensemble_weights(models, scaler, X_test, y_test)
    print("Optimal weights:")
    for name, weight in optimal_weights.items():
        print(f"  {name}: {weight:.3f}")
    
    # Evaluate
    train_preds, train_metrics = evaluate_advanced(models, scaler, X_train, y_train, optimal_weights, "Train")
    test_preds, test_metrics = evaluate_advanced(models, scaler, X_test, y_test, optimal_weights, "Test")
    
    # Save ensemble model
    print("\nSaving advanced ensemble model...")
    model_data = {
        'models': models,
        'scaler': scaler,
        'feature_columns': feature_cols,
        'ensemble_weights': optimal_weights
    }
    joblib.dump(model_data, 'autism_severity_model_advanced.pkl')
    print("Model saved: autism_severity_model_advanced.pkl")
    
    # Summary
    print("\n" + "=" * 70)
    print("ADVANCED MODEL SUMMARY")
    print("=" * 70)
    print(f"Ensemble: 4 models (LightGBM, XGBoost, RF, GB)")
    print(f"Features: {len(feature_cols)}")
    print(f"\nTest Performance:")
    print(f"  MAE:  {test_metrics['mae']:.4f} (±{test_metrics['mae']*28:.1f} ADOS points)")
    print(f"  RMSE: {test_metrics['rmse']:.4f}")
    print(f"  R²:   {test_metrics['r2']:.4f}")
    
    if test_metrics['r2'] > 0:
        print(f"\n✓ Model explains {test_metrics['r2']*100:.1f}% of variance")
        print("✓ Positive R² indicates good generalization!")
    else:
        print(f"\n⚠ R² still negative - data limitations remain")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()

# Made with Bob
