import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, r2_score
from lightgbm import LGBMRegressor
from GRIDSEARCH.data_loader import DREAMDataLoader

# -----------------------------
# 1. Aggregate Features
# -----------------------------
def create_aggregate_features(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in [
        'participant_id', 'session_id', 'ados_total'
    ]]
    
    agg_dict = {col: ['mean', 'std'] for col in feature_cols}
    agg_dict['ados_total'] = 'first'
    
    user_df = df.groupby('participant_id').agg(agg_dict).reset_index()
    user_df.columns = ['_'.join(col).strip('_') for col in user_df.columns.values]
    
    return user_df


# -----------------------------
# 2. Main Pipeline
# -----------------------------
def main():
    print("Loading data...")
    loader = DREAMDataLoader(dataset_path=".")
    df = loader.load_all_users(user_range=(1, 61))   # only 61 users
    
    user_df = create_aggregate_features(df)
    
    # Features & Target
    X = user_df.drop(['participant_id', 'ados_total_first'], axis=1)
    y = (user_df['ados_total_first'] / 28.0).clip(0, 1)
    groups = user_df['participant_id']
    
    # Clean data
    X = X.select_dtypes(include=[np.number]).fillna(0)
    
    # Scaling
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    # -----------------------------
    # 3. LightGBM + Small Grid
    # -----------------------------
    model = LGBMRegressor(random_state=42)
    
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [4, 6],
        'learning_rate': [0.01, 0.05]
    }
    
    cv = GroupKFold(n_splits=5)
    
    grid = GridSearchCV(
        model,
        param_grid,
        cv=cv.split(X_scaled, y, groups),
        scoring='neg_mean_absolute_error',
        n_jobs=-1
    )
    
    print("Training model...")
    grid.fit(X_scaled, y)
    
    best_model = grid.best_estimator_
    
    print("\nBest Parameters:", grid.best_params_)
    
    # -----------------------------
    # 4. Evaluation
    # -----------------------------
    y_pred = best_model.predict(X_scaled)
    y_pred = np.clip(y_pred, 0, 1)
    
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    
    print("\nPerformance:")
    print(f"MAE: {mae:.4f}")
    print(f"R²: {r2:.4f}")
    
    # Convert to ADOS scale
    print(f"MAE (ADOS): {(mae*28):.2f} points")
    
    return best_model


if __name__ == "__main__":
    model = main()