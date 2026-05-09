"""
Optimized Feature Selection with SelectKBest, Mutual Information, and Model-based Importance
Memory-efficient implementation for improved model accuracy
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression, RFE, VarianceThreshold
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
    
    # Add coefficient of variation features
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
    
    exclude_patterns = ['age', 'gender', 'session_count', 'ados', 'participant']
    include_patterns = [
        'head', 'hand', 'elbow', 'wrist', 'shoulder', 'sholder',
        'eye_gaze', 'head_gaze', 'movement', 'coordination', 'symmetry', 'cv'
    ]
    
    selected_features = []
    for i, name in enumerate(feature_names):
        name_lower = name.lower()
        if any(pattern in name_lower for pattern in exclude_patterns):
            continue
        if any(pattern in name_lower for pattern in include_patterns):
            selected_features.append(i)
    
    X_behavioral = X.iloc[:, selected_features]
    behavioral_names = [feature_names[i] for i in selected_features]
    
    print(f"✓ Selected {len(behavioral_names)} behavioral features")
    return X_behavioral, behavioral_names


def remove_low_variance_features(X, feature_names, threshold=0.01):
    """Remove features with low variance"""
    print(f"\nRemoving low variance features (threshold={threshold})...")
    
    selector = VarianceThreshold(threshold=threshold)
    X_filtered = selector.fit_transform(X)
    
    selected_mask = selector.get_support()
    selected_names = [name for name, selected in zip(feature_names, selected_mask) if selected]
    
    removed_count = len(feature_names) - len(selected_names)
    print(f"✓ Removed {removed_count} low variance features")
    print(f"✓ Remaining: {len(selected_names)} features")
    
    return pd.DataFrame(X_filtered, columns=selected_names, index=X.index), selected_names


def mutual_information_selection(X_train, y_train, X_test, feature_names, k=100):
    """Select top K features using Mutual Information"""
    print(f"\n{'='*80}")
    print(f"METHOD 1: Mutual Information (SelectKBest)")
    print(f"{'='*80}")
    
    k = min(k, X_train.shape[1])
    selector = SelectKBest(mutual_info_regression, k=k)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    selected_indices = selector.get_support(indices=True)
    selected_names = [feature_names[i] for i in selected_indices]
    scores = selector.scores_
    
    # Create feature importance dataframe
    feature_importance = pd.DataFrame({
        'feature': [feature_names[i] for i in selected_indices],
        'mi_score': [scores[i] for i in selected_indices]
    }).sort_values('mi_score', ascending=False)
    
    print(f"✓ Selected {len(selected_names)} features")
    print(f"\nTop 10 features by Mutual Information:")
    for idx, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['mi_score']:.4f}")
    
    return X_train_selected, X_test_selected, selected_names, feature_importance


def model_based_importance(X_train, y_train, X_test, feature_names, top_k=100):
    """Use LightGBM feature importance (faster than SHAP)"""
    print(f"\n{'='*80}")
    print(f"METHOD 2: Model-Based Feature Importance (LightGBM)")
    print(f"{'='*80}")
    
    # Train LightGBM model
    model = LGBMRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=5,
        num_leaves=20, random_state=42, verbose=-1
    )
    model.fit(X_train, y_train)
    
    # Get feature importance
    importance = model.feature_importances_
    
    # Create feature importance dataframe
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    # Select top K features
    top_features = feature_importance.head(top_k)['feature'].tolist()
    feature_indices = [i for i, name in enumerate(feature_names) if name in top_features]
    
    X_train_selected = X_train[:, feature_indices]
    X_test_selected = X_test[:, feature_indices]
    
    print(f"✓ Selected top {len(top_features)} features by model importance")
    print(f"\nTop 10 features by LightGBM importance:")
    for idx, row in feature_importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.2f}")
    
    return X_train_selected, X_test_selected, top_features, feature_importance


def rfe_selection(X_train, y_train, X_test, feature_names, n_features=75):
    """Recursive Feature Elimination with LightGBM"""
    print(f"\n{'='*80}")
    print(f"METHOD 3: Recursive Feature Elimination (RFE)")
    print(f"{'='*80}")
    
    n_features = min(n_features, X_train.shape[1])
    estimator = LGBMRegressor(n_estimators=50, random_state=42, verbose=-1)
    
    selector = RFE(estimator, n_features_to_select=n_features, step=10)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    selected_mask = selector.get_support()
    selected_names = [name for name, selected in zip(feature_names, selected_mask) if selected]
    
    print(f"✓ Selected {len(selected_names)} features using RFE")
    
    return X_train_selected, X_test_selected, selected_names


def ensemble_feature_selection(mi_features, model_features, rfe_features, feature_names, top_k=75):
    """Combine multiple feature selection methods using voting"""
    print(f"\n{'='*80}")
    print(f"METHOD 4: Ensemble Feature Selection (Voting)")
    print(f"{'='*80}")
    
    # Count votes for each feature
    feature_votes = {}
    for feature in feature_names:
        votes = 0
        if feature in mi_features:
            votes += 1
        if feature in model_features:
            votes += 1
        if feature in rfe_features:
            votes += 1
        if votes > 0:
            feature_votes[feature] = votes
    
    # Sort by votes
    sorted_features = sorted(feature_votes.items(), key=lambda x: x[1], reverse=True)
    
    # Select features with at least 2 votes, or top K
    ensemble_features = []
    for feature, votes in sorted_features:
        if votes >= 2 or len(ensemble_features) < top_k:
            ensemble_features.append(feature)
        if len(ensemble_features) >= top_k:
            break
    
    print(f"✓ Selected {len(ensemble_features)} features by ensemble voting")
    print(f"\nVoting distribution:")
    vote_counts = {}
    for feature, votes in sorted_features:
        vote_counts[votes] = vote_counts.get(votes, 0) + 1
    for votes in sorted([3, 2, 1]):
        if votes in vote_counts:
            print(f"  {votes} votes: {vote_counts[votes]} features")
    
    print(f"\nTop 15 features by votes:")
    for feature, votes in sorted_features[:15]:
        print(f"  {feature}: {votes} votes")
    
    return ensemble_features


def train_ensemble_model(X_train, y_train, X_test):
    """Train ensemble of models with optimized hyperparameters"""
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    
    # LightGBM - optimized for better performance
    models['lgbm'] = LGBMRegressor(
        n_estimators=200, learning_rate=0.02, max_depth=6,
        num_leaves=25, min_child_samples=5, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
        random_state=42, verbose=-1
    )
    models['lgbm'].fit(X_train_scaled, y_train)
    
    # Random Forest
    models['rf'] = RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_split=8,
        min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    models['rf'].fit(X_train_scaled, y_train)
    
    # Gradient Boosting
    models['gb'] = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.02, max_depth=5,
        min_samples_split=8, subsample=0.8, random_state=42
    )
    models['gb'].fit(X_train_scaled, y_train)
    
    # Weighted ensemble
    weights = {'lgbm': 0.5, 'rf': 0.3, 'gb': 0.2}
    predictions = np.zeros(len(X_test_scaled))
    for name, model in models.items():
        pred = model.predict(X_test_scaled)
        predictions += weights[name] * pred
    
    return np.clip(predictions, 0, 1), models, scaler


def evaluate_feature_selection(X_train, y_train, X_test, y_test, feature_names, method_name):
    """Evaluate a feature selection method"""
    print(f"\nEvaluating {method_name}...")
    
    y_pred, models, scaler = train_ensemble_model(X_train, y_train, X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"  Features: {len(feature_names)}")
    print(f"  MAE:  {mae:.4f} (±{mae*28:.1f} ADOS points)")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")
    
    return {
        'method': method_name,
        'n_features': len(feature_names),
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'predictions': y_pred,
        'models': models,
        'scaler': scaler
    }


def plot_feature_importance_comparison(mi_importance, model_importance, save_path='feature_importance_comparison.png'):
    """Plot comparison of feature importance methods"""
    print("\nGenerating feature importance comparison plot...")
    
    # Get top 15 features from each method
    top_mi = mi_importance.head(15).copy()
    top_model = model_importance.head(15).copy()
    
    # Normalize scores for comparison
    top_mi['normalized_score'] = (top_mi['mi_score'] - top_mi['mi_score'].min()) / (top_mi['mi_score'].max() - top_mi['mi_score'].min())
    top_model['normalized_score'] = (top_model['importance'] - top_model['importance'].min()) / (top_model['importance'].max() - top_model['importance'].min())
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Mutual Information
    axes[0].barh(range(len(top_mi)), top_mi['normalized_score'], color='steelblue')
    axes[0].set_yticks(range(len(top_mi)))
    axes[0].set_yticklabels(top_mi['feature'], fontsize=9)
    axes[0].set_xlabel('Normalized MI Score', fontsize=11)
    axes[0].set_title('Top 15 Features by Mutual Information', fontsize=12, fontweight='bold')
    axes[0].invert_yaxis()
    
    # Model-based
    axes[1].barh(range(len(top_model)), top_model['normalized_score'], color='coral')
    axes[1].set_yticks(range(len(top_model)))
    axes[1].set_yticklabels(top_model['feature'], fontsize=9)
    axes[1].set_xlabel('Normalized Model Importance', fontsize=11)
    axes[1].set_title('Top 15 Features by LightGBM Importance', fontsize=12, fontweight='bold')
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot: {save_path}")
    plt.close()


def main():
    print("=" * 80)
    print("OPTIMIZED FEATURE SELECTION")
    print("Methods: SelectKBest (MI), Model-Based Importance, RFE, Ensemble Voting")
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
    
    # Remove low variance features
    X, behavioral_names = remove_low_variance_features(X, behavioral_names, threshold=0.01)
    
    # Split data
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=user_ids))
    
    X_train, X_test = X.iloc[train_idx].values, X.iloc[test_idx].values
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    test_users = user_ids.iloc[test_idx]
    
    print(f"\nTraining set: {len(train_idx)} users")
    print(f"Test set: {len(test_idx)} users")
    
    # Apply different feature selection methods
    results = []
    
    # Method 1: Mutual Information
    X_train_mi, X_test_mi, mi_features, mi_importance = mutual_information_selection(
        X_train, y_train, X_test, behavioral_names, k=100
    )
    result_mi = evaluate_feature_selection(X_train_mi, y_train, X_test_mi, y_test, mi_features, "Mutual Information (Top 100)")
    results.append(result_mi)
    
    # Method 2: Model-based importance
    X_train_model, X_test_model, model_features, model_importance = model_based_importance(
        X_train, y_train, X_test, behavioral_names, top_k=100
    )
    result_model = evaluate_feature_selection(X_train_model, y_train, X_test_model, y_test, model_features, "Model-Based Importance (Top 100)")
    results.append(result_model)
    
    # Method 3: RFE
    X_train_rfe, X_test_rfe, rfe_features = rfe_selection(
        X_train, y_train, X_test, behavioral_names, n_features=75
    )
    result_rfe = evaluate_feature_selection(X_train_rfe, y_train, X_test_rfe, y_test, rfe_features, "RFE (Top 75)")
    results.append(result_rfe)
    
    # Method 4: Ensemble Voting
    ensemble_features = ensemble_feature_selection(mi_features, model_features, rfe_features, behavioral_names, top_k=75)
    feature_indices = [i for i, name in enumerate(behavioral_names) if name in ensemble_features]
    X_train_ensemble = X_train[:, feature_indices]
    X_test_ensemble = X_test[:, feature_indices]
    result_ensemble = evaluate_feature_selection(X_train_ensemble, y_train, X_test_ensemble, y_test, ensemble_features, "Ensemble Voting (Top 75)")
    results.append(result_ensemble)
    
    # Summary comparison
    print(f"\n{'='*80}")
    print("RESULTS COMPARISON")
    print(f"{'='*80}")
    print(f"\n{'Method':<40} {'Features':<12} {'MAE':<10} {'RMSE':<10} {'R²':<10}")
    print("-" * 80)
    for result in results:
        print(f"{result['method']:<40} {result['n_features']:<12} {result['mae']:<10.4f} {result['rmse']:<10.4f} {result['r2']:<10.4f}")
    
    # Find best method
    best_result = min(results, key=lambda x: x['mae'])
    print(f"\n✓ Best method: {best_result['method']}")
    print(f"  MAE: {best_result['mae']:.4f} (±{best_result['mae']*28:.1f} ADOS points)")
    print(f"  R²: {best_result['r2']:.4f}")
    
    # Plot feature importance comparison
    plot_feature_importance_comparison(mi_importance, model_importance)
    
    # Save results
    if best_result['method'] == "Mutual Information (Top 100)":
        best_features = mi_features
    elif best_result['method'] == "Model-Based Importance (Top 100)":
        best_features = model_features
    elif best_result['method'] == "RFE (Top 75)":
        best_features = rfe_features
    else:
        best_features = ensemble_features
    
    test_df = pd.DataFrame({
        'User_ID': test_users.values,
        'Actual_Severity_Score': y_test.values.round(4),
        'Predicted_Severity_Score': best_result['predictions'].round(4),
        'Absolute_Error': np.abs(best_result['predictions'] - y_test.values).round(4)
    })
    test_df = test_df.sort_values('User_ID').reset_index(drop=True)
    test_df.to_csv('test_data_optimized_selection.csv', index=False)
    
    # Save feature importance
    feature_importance_df = pd.DataFrame({
        'Feature': best_features,
        'MI_Score': [mi_importance[mi_importance['feature'] == f]['mi_score'].values[0] if f in mi_importance['feature'].values else 0 for f in best_features],
        'Model_Importance': [model_importance[model_importance['feature'] == f]['importance'].values[0] if f in model_importance['feature'].values else 0 for f in best_features]
    })
    feature_importance_df.to_csv('feature_importance_scores.csv', index=False)
    
    # Save selected features
    with open('optimized_selected_features.txt', 'w') as f:
        f.write(f"Best Method: {best_result['method']}\n")
        f.write(f"Number of Features: {len(best_features)}\n")
        f.write(f"MAE: {best_result['mae']:.4f}\n")
        f.write(f"R²: {best_result['r2']:.4f}\n\n")
        f.write("Selected Features:\n")
        for feat in best_features:
            f.write(f"  - {feat}\n")
    
    print(f"\n✓ Test predictions saved: test_data_optimized_selection.csv")
    print(f"✓ Feature importance saved: feature_importance_scores.csv")
    print(f"✓ Feature list saved: optimized_selected_features.txt")
    print(f"✓ Visualization saved: feature_importance_comparison.png")
    
    print(f"\n{'='*80}")
    print("✓ OPTIMIZED FEATURE SELECTION COMPLETE!")
    print(f"{'='*80}")
    
    return test_df, best_features, results


if __name__ == "__main__":
    test_data, features, results = main()


