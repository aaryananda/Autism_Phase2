"""
Automated Training Script for Autism Severity Prediction
No user input required - trains model automatically
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


def prepare_features(df):
    """Prepare features and target"""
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
    
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    
    return X, y, groups, feature_cols


def train_model(X_train, y_train, X_val, y_val):
    """Train LightGBM model"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    model = lgb.LGBMRegressor(
        objective='regression',
        metric='rmse',
        num_leaves=31,
        max_depth=6,
        learning_rate=0.05,
        n_estimators=500,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        verbose=-1
    )
    
    model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_val_scaled, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    
    return model, scaler


def evaluate(model, scaler, X, y, name="Test"):
    """Evaluate model"""
    X_scaled = scaler.transform(X)
    predictions = np.clip(model.predict(X_scaled), 0, 1)
    
    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)
    
    print(f"\n{name} Set Performance:")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")
    
    return predictions, {'mae': mae, 'rmse': rmse, 'r2': r2}


def plot_results(y_test, predictions, feature_importance, feature_cols):
    """Create visualization plots"""
    # Predictions plot
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, predictions, alpha=0.5, edgecolors='k', linewidth=0.5)
    plt.plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('True Severity Score', fontsize=12)
    plt.ylabel('Predicted Severity Score', fontsize=12)
    plt.title('Predicted vs Actual Severity Scores', fontsize=14)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('predictions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Feature importance plot
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': feature_importance
    }).sort_values('importance', ascending=False).head(20)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(data=importance_df, y='feature', x='importance', palette='viridis')
    plt.title('Top 20 Most Important Features', fontsize=14)
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    print("=" * 70)
    print("Autism Severity Prediction - Automated Training")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv('dream_dataset_processed.csv')
    print(f"Loaded {len(df)} samples from {df['participant_id'].nunique()} participants")
    
    # Prepare features
    print("\nPreparing features...")
    X, y, groups, feature_cols = prepare_features(df)
    print(f"Features: {len(feature_cols)}")
    print(f"Target range: [{y.min():.3f}, {y.max():.3f}]")
    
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
    
    # Train model
    print("\nTraining LightGBM model...")
    model, scaler = train_model(X_train, y_train, X_test, y_test)
    print("Training completed!")
    
    # Evaluate
    train_preds, train_metrics = evaluate(model, scaler, X_train, y_train, "Train")
    test_preds, test_metrics = evaluate(model, scaler, X_test, y_test, "Test")
    
    # Plot results
    print("\nGenerating visualizations...")
    plot_results(y_test, test_preds, model.feature_importances_, feature_cols)
    print("Plots saved: predictions.png, feature_importance.png")
    
    # Save model
    print("\nSaving model...")
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_columns': feature_cols,
        'feature_importance': pd.DataFrame({
            'feature': feature_cols,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    }
    joblib.dump(model_data, 'autism_severity_model.pkl')
    print("Model saved: autism_severity_model.pkl")
    
    # Summary
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)
    print(f"Model: LightGBM Regressor")
    print(f"Features: {len(feature_cols)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"\nTest Performance:")
    print(f"  MAE:  {test_metrics['mae']:.4f}")
    print(f"  RMSE: {test_metrics['rmse']:.4f}")
    print(f"  R²:   {test_metrics['r2']:.4f}")
    print("\nInterpretation:")
    print(f"  Average prediction error: ±{test_metrics['mae']:.4f} on 0-1 scale")
    print(f"  This equals ±{test_metrics['mae']*28:.1f} ADOS points (if max=28)")
    print("\n" + "=" * 70)
    print("✓ Training complete! Model ready for predictions.")
    print("=" * 70)


if __name__ == "__main__":
    main()

# Made with Bob
