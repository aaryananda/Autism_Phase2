"""
Train Model with Cross-Validation for More Robust Performance Evaluation
Uses K-Fold Cross-Validation to split dataset and evaluate model performance
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from data_loader import DREAMDataLoader
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)


def classify_severity(score):
    """Convert continuous score to severity class"""
    if score < 0.3:
        return 'Low'
    elif score < 0.6:
        return 'Moderate'
    else:
        return 'High'


def prepare_features(df):
    """Prepare features for training"""
    df_processed = df.copy()
    
    # Encode gender
    if 'gender' in df.columns:
        df_processed['gender_encoded'] = df_processed['gender'].map({
            'male': 1, 'female': 0, 'unknown': -1
        }).fillna(-1)
    
    # Age normalization
    if 'age_months' in df.columns:
        age_mean = df_processed['age_months'].mean()
        age_std = df_processed['age_months'].std()
        if age_std > 0:
            df_processed['age_normalized'] = (df_processed['age_months'] - age_mean) / age_std
        else:
            df_processed['age_normalized'] = 0
    
    # Feature engineering
    # 3D movement magnitude
    for joint in ['head', 'left_hand', 'right_hand']:
        for coord in ['x', 'y', 'z']:
            col = f'{joint}_{coord}_mean'
            if col in df_processed.columns:
                df_processed[f'{joint}_movement_magnitude'] = np.sqrt(
                    df_processed.get(f'{joint}_x_mean', 0)**2 +
                    df_processed.get(f'{joint}_y_mean', 0)**2 +
                    df_processed.get(f'{joint}_z_mean', 0)**2
                )
    
    # Eye-head coordination
    if 'eye_gaze_rx_mean' in df_processed.columns and 'head_gaze_rx_mean' in df_processed.columns:
        df_processed['eye_head_coordination_x'] = abs(
            df_processed['eye_gaze_rx_mean'] - df_processed['head_gaze_rx_mean']
        )
        df_processed['eye_head_coordination_y'] = abs(
            df_processed.get('eye_gaze_ry_mean', 0) - df_processed.get('head_gaze_ry_mean', 0)
        )
    
    # Hand coordination
    if 'left_hand_x_mean' in df_processed.columns and 'right_hand_x_mean' in df_processed.columns:
        df_processed['hand_coordination'] = abs(
            df_processed['left_hand_x_mean'] - df_processed['right_hand_x_mean']
        )
    
    return df_processed


def train_ensemble_fold(X_train, y_train, X_test):
    """Train ensemble model for one fold"""
    # Scale features
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {}
    
    # LightGBM
    models['lgbm'] = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    models['lgbm'].fit(X_train_scaled, y_train)
    
    # Random Forest
    models['rf'] = RandomForestRegressor(
        n_estimators=150,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    models['rf'].fit(X_train_scaled, y_train)
    
    # Gradient Boosting
    models['gb'] = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=10,
        random_state=42
    )
    models['gb'].fit(X_train_scaled, y_train)
    
    # Ensemble predictions
    weights = {'lgbm': 0.65, 'rf': 0.25, 'gb': 0.10}
    predictions = np.zeros(len(X_test_scaled))
    for name, model in models.items():
        pred = model.predict(X_test_scaled)
        predictions += weights[name] * pred
    
    predictions = np.clip(predictions, 0, 1)
    
    return predictions, models, scaler


def main():
    print("=" * 80)
    print("CROSS-VALIDATION TRAINING AND EVALUATION")
    print("=" * 80)
    
    # Load data
    print("\nLoading DREAM dataset...")
    loader = DREAMDataLoader(dataset_path=".")
    df = loader.load_all_users(user_range=(1, 81))
    print(f"✓ Loaded {len(df)} sessions from {df['participant_id'].nunique()} participants")
    
    # Prepare features
    print("\nPreparing features...")
    df = prepare_features(df)
    
    # Define feature columns
    feature_cols = [col for col in df.columns if col not in [
        'participant_id', 'session_id', 'ados_total', 'severity_score',
        'gender', 'condition', 'file_path'
    ]]
    
    X = df[feature_cols].copy()
    y = (df['ados_total'] / 28.0).clip(0, 1)
    
    # Select only numeric columns
    X = X.select_dtypes(include=[np.number])
    
    # Handle missing values
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    print(f"✓ Using {len(X.columns)} numeric features")
    
    print(f"✓ Features prepared: {len(feature_cols)} features")
    print(f"✓ Target variable: ADOS severity score (0-1 scale)")
    
    # Cross-validation setup
    n_splits = 5
    print(f"\nPerforming {n_splits}-Fold Cross-Validation...")
    
    # Use regular KFold (not stratified since we have continuous target)
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Store results
    fold_results = {
        'fold': [],
        'mae': [],
        'rmse': [],
        'r2': [],
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': []
    }
    
    all_y_true = []
    all_y_pred = []
    
    # Perform cross-validation
    for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(X), 1):
        print(f"\n{'='*80}")
        print(f"FOLD {fold_idx}/{n_splits}")
        print(f"{'='*80}")
        
        # Split data
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
        
        # Train model
        y_pred, models, scaler = train_ensemble_fold(X_train, y_train, X_test)
        
        # Regression metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nRegression Metrics:")
        print(f"  MAE:  {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R²:   {r2:.4f}")
        
        # Classification metrics
        y_test_class = [classify_severity(s) for s in y_test]
        y_pred_class = [classify_severity(s) for s in y_pred]
        
        acc = accuracy_score(y_test_class, y_pred_class)
        prec = precision_score(y_test_class, y_pred_class, average='weighted', zero_division=0)
        rec = recall_score(y_test_class, y_pred_class, average='weighted', zero_division=0)
        f1 = f1_score(y_test_class, y_pred_class, average='weighted', zero_division=0)
        
        print(f"\nClassification Metrics:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        # Store results
        fold_results['fold'].append(fold_idx)
        fold_results['mae'].append(mae)
        fold_results['rmse'].append(rmse)
        fold_results['r2'].append(r2)
        fold_results['accuracy'].append(acc)
        fold_results['precision'].append(prec)
        fold_results['recall'].append(rec)
        fold_results['f1'].append(f1)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
    
    # Calculate overall statistics
    print(f"\n{'='*80}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*80}")
    
    results_df = pd.DataFrame(fold_results)
    
    print(f"\nRegression Metrics (Mean ± Std):")
    print(f"  MAE:  {results_df['mae'].mean():.4f} ± {results_df['mae'].std():.4f}")
    print(f"  RMSE: {results_df['rmse'].mean():.4f} ± {results_df['rmse'].std():.4f}")
    print(f"  R²:   {results_df['r2'].mean():.4f} ± {results_df['r2'].std():.4f}")
    
    print(f"\nClassification Metrics (Mean ± Std):")
    print(f"  Accuracy:  {results_df['accuracy'].mean():.4f} ± {results_df['accuracy'].std():.4f}")
    print(f"  Precision: {results_df['precision'].mean():.4f} ± {results_df['precision'].std():.4f}")
    print(f"  Recall:    {results_df['recall'].mean():.4f} ± {results_df['recall'].std():.4f}")
    print(f"  F1-Score:  {results_df['f1'].mean():.4f} ± {results_df['f1'].std():.4f}")
    
    # Save results
    results_df.to_csv('cross_validation_results.csv', index=False)
    print(f"\n✓ Results saved to: cross_validation_results.csv")
    
    # Create visualizations
    fig = plt.figure(figsize=(18, 12))
    
    # 1. MAE across folds
    ax1 = plt.subplot(2, 3, 1)
    plt.bar(results_df['fold'], results_df['mae'], color='#3498db', alpha=0.7, edgecolor='black')
    plt.axhline(y=results_df['mae'].mean(), color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {results_df["mae"].mean():.4f}')
    plt.xlabel('Fold', fontsize=12)
    plt.ylabel('MAE', fontsize=12)
    plt.title('Mean Absolute Error Across Folds', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # 2. Accuracy across folds
    ax2 = plt.subplot(2, 3, 2)
    plt.bar(results_df['fold'], results_df['accuracy'], color='#2ecc71', alpha=0.7, edgecolor='black')
    plt.axhline(y=results_df['accuracy'].mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {results_df["accuracy"].mean():.4f}')
    plt.xlabel('Fold', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Classification Accuracy Across Folds', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # 3. F1-Score across folds
    ax3 = plt.subplot(2, 3, 3)
    plt.bar(results_df['fold'], results_df['f1'], color='#f39c12', alpha=0.7, edgecolor='black')
    plt.axhline(y=results_df['f1'].mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {results_df["f1"].mean():.4f}')
    plt.xlabel('Fold', fontsize=12)
    plt.ylabel('F1-Score', fontsize=12)
    plt.title('F1-Score Across Folds', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # 4. All metrics comparison
    ax4 = plt.subplot(2, 3, 4)
    metrics = ['MAE', 'Accuracy', 'Precision', 'Recall', 'F1']
    means = [results_df['mae'].mean(), results_df['accuracy'].mean(),
             results_df['precision'].mean(), results_df['recall'].mean(),
             results_df['f1'].mean()]
    stds = [results_df['mae'].std(), results_df['accuracy'].std(),
            results_df['precision'].std(), results_df['recall'].std(),
            results_df['f1'].std()]
    
    x_pos = np.arange(len(metrics))
    plt.bar(x_pos, means, yerr=stds, capsize=5, color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12'],
            alpha=0.7, edgecolor='black')
    plt.xticks(x_pos, metrics, rotation=45)
    plt.ylabel('Score', fontsize=12)
    plt.title('Mean Metrics with Standard Deviation', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    # 5. Predicted vs Actual (all folds combined)
    ax5 = plt.subplot(2, 3, 5)
    plt.scatter(all_y_true, all_y_pred, alpha=0.5, s=50, edgecolors='black', linewidth=0.5)
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
    plt.xlabel('Actual Severity Score', fontsize=12)
    plt.ylabel('Predicted Severity Score', fontsize=12)
    plt.title('Predicted vs Actual (All Folds)', fontsize=14, fontweight='bold')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    
    # 6. Metric stability
    ax6 = plt.subplot(2, 3, 6)
    for metric in ['mae', 'accuracy', 'f1']:
        plt.plot(results_df['fold'], results_df[metric], marker='o', linewidth=2, 
                label=metric.upper(), markersize=8)
    plt.xlabel('Fold', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title('Metric Stability Across Folds', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cross_validation_visualization.png', dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved to: cross_validation_visualization.png")
    
    print(f"\n{'='*80}")
    print("✓ CROSS-VALIDATION COMPLETE!")
    print(f"{'='*80}")
    
    return results_df


if __name__ == "__main__":
    results = main()

# Made with Bob
