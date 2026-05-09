"""
Create a Single Train/Test Split (80/20)
Generate separate CSVs for training and test data
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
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
    print("SINGLE TRAIN/TEST SPLIT (80/20)")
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
    y = (user_df[ados_col] / 28.0).clip(0, 1)
    user_ids = user_df[participant_col]
    
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    print(f"✓ Using {len(X.columns)} features")
    
    # Split by users (80/20)
    print("\nSplitting data: 80% train, 20% test...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=user_ids))
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_users = user_ids.iloc[train_idx]
    test_users = user_ids.iloc[test_idx]
    
    print(f"✓ Training set: {len(train_users)} users")
    print(f"✓ Test set: {len(test_users)} users")
    print(f"\nTest users: {sorted(test_users.tolist())}")
    
    # Train model
    print("\nTraining ensemble model...")
    y_pred, models, scaler = train_ensemble(X_train, y_train, X_test)
    
    # Calculate metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n{'='*80}")
    print("TEST SET PERFORMANCE")
    print(f"{'='*80}")
    print(f"MAE:  {mae:.4f} (±{mae*28:.1f} ADOS points)")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}")
    
    # Create training data CSV
    train_df = pd.DataFrame({
        'User_ID': train_users.values,
        'Actual_Severity_Score': y_train.values.round(4)
    })
    train_df = train_df.sort_values('User_ID').reset_index(drop=True)
    train_df.to_csv('training_data.csv', index=False)
    print(f"\n✓ Training data saved: training_data.csv ({len(train_df)} users)")
    
    # Create test data CSV with predictions
    test_df = pd.DataFrame({
        'User_ID': test_users.values,
        'Actual_Severity_Score': y_test.values.round(4),
        'Predicted_Severity_Score': y_pred.round(4),
        'Absolute_Error': np.abs(y_pred - y_test.values).round(4)
    })
    test_df = test_df.sort_values('User_ID').reset_index(drop=True)
    test_df.to_csv('test_data_with_predictions.csv', index=False)
    print(f"✓ Test data saved: test_data_with_predictions.csv ({len(test_df)} users)")
    
    # Display test results
    print(f"\n{'='*80}")
    print("TEST DATA PREDICTIONS")
    print(f"{'='*80}")
    print(test_df.to_string(index=False))
    
    print(f"\n{'='*80}")
    print("✓ TRAIN/TEST SPLIT COMPLETE!")
    print(f"{'='*80}")
    print(f"\nFiles created:")
    print(f"  1. training_data.csv - {len(train_df)} users (training set)")
    print(f"  2. test_data_with_predictions.csv - {len(test_df)} users (test set)")
    print(f"\nTest set accuracy: {mae:.4f} MAE (±{mae*28:.1f} ADOS points)")
    
    return train_df, test_df


if __name__ == "__main__":
    train_data, test_data = main()

# Made with Bob
