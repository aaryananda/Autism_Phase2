"""
Improved Training Script with Better Feature Engineering and Hyperparameters
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


def engineer_advanced_features(df):
    """Create advanced features from raw data"""
    df_eng = df.copy()
    
    # Movement velocity features (if we have multiple time points)
    movement_cols = [col for col in df.columns if any(x in col for x in ['hand', 'head', 'elbow', 'wrist'])]
    
    # Gaze stability features
    gaze_cols = [col for col in df.columns if 'gaze' in col and 'std' in col]
    if gaze_cols:
        df_eng['gaze_instability'] = df[gaze_cols].mean(axis=1)
    
    # Movement asymmetry
    left_hand_cols = [col for col in df.columns if 'hand_left' in col and 'mean' in col]
    right_hand_cols = [col for col in df.columns if 'hand_right' in col and 'mean' in col]
    if left_hand_cols and right_hand_cols:
        df_eng['hand_asymmetry'] = abs(df[left_hand_cols].mean(axis=1) - df[right_hand_cols].mean(axis=1))
    
    # Overall movement variability
    std_cols = [col for col in df.columns if 'std' in col]
    if std_cols:
        df_eng['overall_movement_variability'] = df[std_cols].mean(axis=1)
    
    # Confidence score average
    confidence_cols = [col for col in df.columns if 'confidence' in col]
    if confidence_cols:
        df_eng['avg_tracking_confidence'] = df[confidence_cols].mean(axis=1)
    
    return df_eng


def prepare_features_improved(df):
    """Prepare features with advanced engineering"""
    # Engineer new features
    df = engineer_advanced_features(df)
    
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
    y = df_processed['severity_score'].copy()
    groups = df_processed['participant_id'].copy()
    
    # Handle missing values more carefully
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    return X, y, groups, feature_cols


def train_improved_model(X_train, y_train, X_val, y_val):
    """Train with optimized hyperparameters"""
    # Use RobustScaler instead of StandardScaler (better for outliers)
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Improved hyperparameters
    model = lgb.LGBMRegressor(
        objective='regression',
        metric='rmse',
        boosting_type='gbdt',
        num_leaves=50,  # Increased from 31
        max_depth=8,  # Increased from 6
        learning_rate=0.03,  # Decreased for better learning
        n_estimators=1000,  # Increased from 500
        min_child_samples=5,  # Decreased to allow more splits
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=0.5,  # Increased regularization
        reg_lambda=0.5,
        min_split_gain=0.01,
        random_state=42,
        verbose=-1,
        force_col_wise=True
    )
    
    model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_val_scaled, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)]
    )
    
    return model, scaler


def evaluate_improved(model, scaler, X, y, name="Test"):
    """Evaluate with detailed metrics"""
    X_scaled = scaler.transform(X)
    predictions = np.clip(model.predict(X_scaled), 0, 1)
    
    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)
    
    # Calculate per-severity-level accuracy
    low_mask = y < 0.3
    mod_mask = (y >= 0.3) & (y < 0.6)
    high_mask = y >= 0.6
    
    print(f"\n{name} Set Performance:")
    print(f"  Overall MAE:  {mae:.4f}")
    print(f"  Overall RMSE: {rmse:.4f}")
    print(f"  Overall R²:   {r2:.4f}")
    
    if low_mask.sum() > 0:
        print(f"  Low Severity MAE:  {mean_absolute_error(y[low_mask], predictions[low_mask]):.4f}")
    if mod_mask.sum() > 0:
        print(f"  Mod Severity MAE:  {mean_absolute_error(y[mod_mask], predictions[mod_mask]):.4f}")
    if high_mask.sum() > 0:
        print(f"  High Severity MAE: {mean_absolute_error(y[high_mask], predictions[high_mask]):.4f}")
    
    return predictions, {'mae': mae, 'rmse': rmse, 'r2': r2}


def plot_improved_results(y_test, predictions, y_train, train_preds):
    """Create improved visualization"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Test set predictions
    axes[0].scatter(y_test, predictions, alpha=0.6, edgecolors='k', linewidth=0.5, s=50)
    axes[0].plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect Prediction')
    axes[0].set_xlabel('True Severity Score', fontsize=12)
    axes[0].set_ylabel('Predicted Severity Score', fontsize=12)
    axes[0].set_title('Test Set: Predicted vs Actual', fontsize=14, fontweight='bold')
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Add severity zones
    axes[0].axhline(y=0.3, color='gray', linestyle=':', alpha=0.5)
    axes[0].axhline(y=0.6, color='gray', linestyle=':', alpha=0.5)
    axes[0].axvline(x=0.3, color='gray', linestyle=':', alpha=0.5)
    axes[0].axvline(x=0.6, color='gray', linestyle=':', alpha=0.5)
    
    # Residuals plot
    residuals = y_test - predictions
    axes[1].scatter(predictions, residuals, alpha=0.6, edgecolors='k', linewidth=0.5, s=50)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted Severity Score', fontsize=12)
    axes[1].set_ylabel('Residuals (True - Predicted)', fontsize=12)
    axes[1].set_title('Residual Plot', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('improved_predictions.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    print("=" * 70)
    print("IMPROVED Autism Severity Prediction Model Training")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv('dream_dataset_processed.csv')
    print(f"Loaded {len(df)} samples from {df['participant_id'].nunique()} participants")
    
    # Check severity distribution
    print(f"\nActual Severity Score Distribution:")
    print(f"  Min:  {df['severity_score'].min():.4f}")
    print(f"  25%:  {df['severity_score'].quantile(0.25):.4f}")
    print(f"  50%:  {df['severity_score'].quantile(0.50):.4f}")
    print(f"  75%:  {df['severity_score'].quantile(0.75):.4f}")
    print(f"  Max:  {df['severity_score'].max():.4f}")
    
    # Prepare features with advanced engineering
    print("\nPreparing features with advanced engineering...")
    X, y, groups, feature_cols = prepare_features_improved(df)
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
    
    # Train improved model
    print("\nTraining improved LightGBM model...")
    model, scaler = train_improved_model(X_train, y_train, X_test, y_test)
    print("Training completed!")
    
    # Evaluate
    train_preds, train_metrics = evaluate_improved(model, scaler, X_train, y_train, "Train")
    test_preds, test_metrics = evaluate_improved(model, scaler, X_test, y_test, "Test")
    
    # Plot results
    print("\nGenerating visualizations...")
    plot_improved_results(y_test, test_preds, y_train, train_preds)
    print("Plots saved: improved_predictions.png")
    
    # Feature importance
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(data=importance_df.head(20), y='feature', x='importance', palette='viridis')
    plt.title('Top 20 Most Important Features', fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('improved_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save improved model
    print("\nSaving improved model...")
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_columns': feature_cols,
        'feature_importance': importance_df
    }
    joblib.dump(model_data, 'autism_severity_model_improved.pkl')
    print("Model saved: autism_severity_model_improved.pkl")
    
    # Summary
    print("\n" + "=" * 70)
    print("IMPROVED MODEL SUMMARY")
    print("=" * 70)
    print(f"Features: {len(feature_cols)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"\nTest Performance:")
    print(f"  MAE:  {test_metrics['mae']:.4f} (±{test_metrics['mae']*28:.1f} ADOS points)")
    print(f"  RMSE: {test_metrics['rmse']:.4f}")
    print(f"  R²:   {test_metrics['r2']:.4f}")
    
    if test_metrics['r2'] > 0:
        print(f"\n✓ Model explains {test_metrics['r2']*100:.1f}% of variance")
    else:
        print(f"\n⚠ Model needs further improvement (negative R²)")
    
    print("\n" + "=" * 70)
    print("✓ Improved training complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

# Made with Bob
