"""
User-Level Cross-Validation with Aggregate Features
Properly evaluates model performance on NEW USERS (not just new sessions)
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score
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
    for col in feature_cols[:20]:  # Top 20 features to avoid too many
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
    
    # Train models with regularization to prevent overfitting
    models = {}
    
    # LightGBM with stronger regularization
    models['lgbm'] = LGBMRegressor(
        n_estimators=100,  # Reduced from 200
        learning_rate=0.03,  # Reduced from 0.05
        max_depth=4,  # Reduced from 6
        num_leaves=15,  # Reduced from 31
        min_child_samples=5,  # Reduced from 20
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=0.1,  # L1 regularization
        reg_lambda=0.1,  # L2 regularization
        random_state=42,
        verbose=-1
    )
    models['lgbm'].fit(X_train_scaled, y_train)
    
    # Random Forest with regularization
    models['rf'] = RandomForestRegressor(
        n_estimators=100,  # Reduced from 150
        max_depth=6,  # Reduced from 10
        min_samples_split=15,  # Increased from 10
        min_samples_leaf=8,  # Increased from 5
        max_features='sqrt',  # Added
        random_state=42,
        n_jobs=-1
    )
    models['rf'].fit(X_train_scaled, y_train)
    
    # Gradient Boosting with regularization
    models['gb'] = GradientBoostingRegressor(
        n_estimators=100,  # Reduced from 150
        learning_rate=0.03,  # Reduced from 0.05
        max_depth=3,  # Reduced from 5
        min_samples_split=15,  # Increased from 10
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
    
    return predictions, models, scaler


def main():
    print("=" * 80)
    print("USER-LEVEL CROSS-VALIDATION")
    print("Evaluating Model Performance on NEW USERS")
    print("=" * 80)
    
    # Load data
    print("\nLoading DREAM dataset...")
    loader = DREAMDataLoader(dataset_path=".")
    df = loader.load_all_users(user_range=(1, 81))
    print(f"✓ Loaded {len(df)} sessions from {df['participant_id'].nunique()} participants")
    
    # Create aggregate features
    user_df = create_aggregate_features(df)
    
    # Prepare features and target
    # Find the correct column names after aggregation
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
    print(f"✓ Target: ADOS severity score (0-1 scale)")
    
    # User-level cross-validation
    n_splits = 5
    print(f"\nPerforming {n_splits}-Fold USER-LEVEL Cross-Validation...")
    print("(Each fold tests on completely NEW users)")
    
    # Use GroupKFold to ensure users are not split across train/test
    gkf = GroupKFold(n_splits=n_splits)
    
    # Store results
    fold_results = {
        'fold': [],
        'train_users': [],
        'test_users': [],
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
    all_test_users = []
    
    # Perform cross-validation
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), 1):
        print(f"\n{'='*80}")
        print(f"FOLD {fold_idx}/{n_splits}")
        print(f"{'='*80}")
        
        # Split data
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        train_users = groups.iloc[train_idx].unique()
        test_users = groups.iloc[test_idx].unique()
        
        print(f"Train: {len(train_users)} users ({len(X_train)} samples)")
        print(f"Test:  {len(test_users)} users ({len(X_test)} samples)")
        print(f"Test users: {sorted(test_users)[:5]}... (showing first 5)")
        
        # Train model
        y_pred, models, scaler = train_ensemble_fold(X_train, y_train, X_test)
        
        # Regression metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nRegression Metrics:")
        print(f"  MAE:  {mae:.4f} (±{mae*28:.1f} ADOS points)")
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
        print(f"  Accuracy:  {acc:.4f} ({acc*100:.1f}%)")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        # Store results
        fold_results['fold'].append(fold_idx)
        fold_results['train_users'].append(len(train_users))
        fold_results['test_users'].append(len(test_users))
        fold_results['mae'].append(mae)
        fold_results['rmse'].append(rmse)
        fold_results['r2'].append(r2)
        fold_results['accuracy'].append(acc)
        fold_results['precision'].append(prec)
        fold_results['recall'].append(rec)
        fold_results['f1'].append(f1)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_test_users.extend(test_users)
    
    # Calculate overall statistics
    print(f"\n{'='*80}")
    print("USER-LEVEL CROSS-VALIDATION SUMMARY")
    print("(Performance on COMPLETELY NEW USERS)")
    print(f"{'='*80}")
    
    results_df = pd.DataFrame(fold_results)
    
    print(f"\nRegression Metrics (Mean ± Std):")
    print(f"  MAE:  {results_df['mae'].mean():.4f} ± {results_df['mae'].std():.4f}")
    print(f"        (±{results_df['mae'].mean()*28:.1f} ADOS points)")
    print(f"  RMSE: {results_df['rmse'].mean():.4f} ± {results_df['rmse'].std():.4f}")
    print(f"  R²:   {results_df['r2'].mean():.4f} ± {results_df['r2'].std():.4f}")
    
    print(f"\nClassification Metrics (Mean ± Std):")
    print(f"  Accuracy:  {results_df['accuracy'].mean():.4f} ± {results_df['accuracy'].std():.4f}")
    print(f"             ({results_df['accuracy'].mean()*100:.1f}% ± {results_df['accuracy'].std()*100:.1f}%)")
    print(f"  Precision: {results_df['precision'].mean():.4f} ± {results_df['precision'].std():.4f}")
    print(f"  Recall:    {results_df['recall'].mean():.4f} ± {results_df['recall'].std():.4f}")
    print(f"  F1-Score:  {results_df['f1'].mean():.4f} ± {results_df['f1'].std():.4f}")
    
    # Save results
    results_df.to_csv('user_level_cv_results.csv', index=False)
    print(f"\n✓ Results saved to: user_level_cv_results.csv")
    
    # Create visualizations
    fig = plt.figure(figsize=(18, 12))
    
    # 1. MAE across folds
    ax1 = plt.subplot(2, 3, 1)
    plt.bar(results_df['fold'], results_df['mae'], color='#3498db', alpha=0.7, edgecolor='black')
    plt.axhline(y=results_df['mae'].mean(), color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {results_df["mae"].mean():.4f}')
    plt.xlabel('Fold', fontsize=12)
    plt.ylabel('MAE', fontsize=12)
    plt.title('MAE Across Folds (User-Level CV)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # 2. Accuracy across folds
    ax2 = plt.subplot(2, 3, 2)
    plt.bar(results_df['fold'], results_df['accuracy']*100, color='#2ecc71', alpha=0.7, edgecolor='black')
    plt.axhline(y=results_df['accuracy'].mean()*100, color='red', linestyle='--', linewidth=2,
                label=f'Mean: {results_df["accuracy"].mean()*100:.1f}%')
    plt.xlabel('Fold', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Classification Accuracy (User-Level CV)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # 3. F1-Score across folds
    ax3 = plt.subplot(2, 3, 3)
    plt.bar(results_df['fold'], results_df['f1'], color='#f39c12', alpha=0.7, edgecolor='black')
    plt.axhline(y=results_df['f1'].mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {results_df["f1"].mean():.4f}')
    plt.xlabel('Fold', fontsize=12)
    plt.ylabel('F1-Score', fontsize=12)
    plt.title('F1-Score (User-Level CV)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # 4. Comparison of metrics
    ax4 = plt.subplot(2, 3, 4)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
    means = [results_df['accuracy'].mean(), results_df['precision'].mean(),
             results_df['recall'].mean(), results_df['f1'].mean()]
    stds = [results_df['accuracy'].std(), results_df['precision'].std(),
            results_df['recall'].std(), results_df['f1'].std()]
    
    x_pos = np.arange(len(metrics))
    plt.bar(x_pos, means, yerr=stds, capsize=5, 
            color=['#2ecc71', '#e74c3c', '#9b59b6', '#f39c12'],
            alpha=0.7, edgecolor='black')
    plt.xticks(x_pos, metrics, rotation=45)
    plt.ylabel('Score', fontsize=12)
    plt.title('Mean Metrics (User-Level CV)', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    # 5. Predicted vs Actual
    ax5 = plt.subplot(2, 3, 5)
    plt.scatter(all_y_true, all_y_pred, alpha=0.6, s=100, edgecolors='black', linewidth=0.5)
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
    plt.xlabel('Actual Severity Score', fontsize=12)
    plt.ylabel('Predicted Severity Score', fontsize=12)
    plt.title('Predicted vs Actual (All Folds)', fontsize=14, fontweight='bold')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    
    # 6. Error distribution
    ax6 = plt.subplot(2, 3, 6)
    errors = np.array(all_y_pred) - np.array(all_y_true)
    plt.hist(errors, bins=15, color='#9b59b6', alpha=0.7, edgecolor='black')
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    plt.axvline(x=errors.mean(), color='green', linestyle='--', linewidth=2, 
               label=f'Mean: {errors.mean():.4f}')
    plt.xlabel('Prediction Error', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Error Distribution (User-Level CV)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('user_level_cv_visualization.png', dpi=300, bbox_inches='tight')
    print(f"✓ Visualization saved to: user_level_cv_visualization.png")
    
    print(f"\n{'='*80}")
    print("✓ USER-LEVEL CROSS-VALIDATION COMPLETE!")
    print(f"{'='*80}")
    print("\nThis represents the REALISTIC accuracy for predicting NEW users!")
    
    return results_df


if __name__ == "__main__":
    results = main()

# Made with Bob
