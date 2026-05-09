"""
Train LightGBM Model for Autism Severity Prediction
Predicts severity score (0-1) from DREAM dataset behavioral features
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split, cross_val_score, LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class AutismSeverityModel:
    """
    LightGBM model for predicting autism severity scores (0-1)
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.feature_importance = None
        
    def prepare_features(self, df: pd.DataFrame) -> tuple:
        """
        Prepare features and target for training
        
        Args:
            df: DataFrame with processed DREAM data
            
        Returns:
            Tuple of (X, y, groups) where groups is participant_id for cross-validation
        """
        # Remove non-feature columns
        exclude_cols = ['file_path', 'file_name', 'condition', 'participant_id', 
                       'gender', 'task_ability', 'ados_total', 'severity_score',
                       'ados_communication', 'ados_interaction', 'ados_stereotype',
                       'ados_play', 'ados_scq', 'ados_module']
        
        # Get feature columns
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Handle categorical variables
        df_processed = df.copy()
        
        # Encode gender if present
        if 'gender' in df.columns:
            df_processed['gender_encoded'] = df_processed['gender'].map({
                'male': 1, 'female': 0, 'unknown': -1
            }).fillna(-1)
            feature_cols.append('gender_encoded')
        
        # Extract features and target
        X = df_processed[feature_cols].copy()
        y = df_processed['severity_score'].copy()
        groups = df_processed['participant_id'].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Remove any remaining infinite values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        self.feature_columns = feature_cols
        
        print(f"Features prepared: {len(feature_cols)} features")
        print(f"Samples: {len(X)}")
        print(f"Target range: [{y.min():.3f}, {y.max():.3f}]")
        
        return X, y, groups
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train LightGBM model
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
        """
        print("\nTraining LightGBM model...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # LightGBM parameters optimized for regression
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'max_depth': 6,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'min_child_samples': 10,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'random_state': 42,
            'verbose': -1
        }
        
        # Create and train model
        self.model = lgb.LGBMRegressor(**params)
        
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_val_scaled, y_val)],
                eval_metric='rmse',
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )
        else:
            self.model.fit(X_train_scaled, y_train)
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("Model training completed!")
        
    def predict(self, X):
        """
        Predict severity scores
        
        Args:
            X: Features
            
        Returns:
            Predicted severity scores (0-1)
        """
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        # Clip to ensure 0-1 range
        predictions = np.clip(predictions, 0, 1)
        return predictions
    
    def evaluate(self, X, y, dataset_name="Test"):
        """
        Evaluate model performance
        
        Args:
            X: Features
            y: True target values
            dataset_name: Name of dataset for display
            
        Returns:
            Dictionary of metrics
        """
        predictions = self.predict(X)
        
        mae = mean_absolute_error(y, predictions)
        rmse = np.sqrt(mean_squared_error(y, predictions))
        r2 = r2_score(y, predictions)
        
        print(f"\n{dataset_name} Set Performance:")
        print(f"  MAE:  {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R²:   {r2:.4f}")
        
        return {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'predictions': predictions
        }
    
    def cross_validate_loso(self, X, y, groups):
        """
        Leave-One-Subject-Out Cross-Validation
        
        Args:
            X: Features
            y: Target
            groups: Participant IDs
            
        Returns:
            Dictionary of cross-validation metrics
        """
        print("\nPerforming Leave-One-Subject-Out Cross-Validation...")
        
        logo = LeaveOneGroupOut()
        mae_scores = []
        rmse_scores = []
        r2_scores = []
        
        for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
            X_train_fold = X.iloc[train_idx]
            y_train_fold = y.iloc[train_idx]
            X_test_fold = X.iloc[test_idx]
            y_test_fold = y.iloc[test_idx]
            
            # Train temporary model
            temp_scaler = StandardScaler()
            X_train_scaled = temp_scaler.fit_transform(X_train_fold)
            X_test_scaled = temp_scaler.transform(X_test_fold)
            
            temp_model = lgb.LGBMRegressor(
                objective='regression',
                num_leaves=31,
                max_depth=6,
                learning_rate=0.05,
                n_estimators=300,
                random_state=42,
                verbose=-1
            )
            temp_model.fit(X_train_scaled, y_train_fold)
            
            # Predict and evaluate
            predictions = np.clip(temp_model.predict(X_test_scaled), 0, 1)
            
            mae_scores.append(mean_absolute_error(y_test_fold, predictions))
            rmse_scores.append(np.sqrt(mean_squared_error(y_test_fold, predictions)))
            r2_scores.append(r2_score(y_test_fold, predictions))
            
            if (fold + 1) % 10 == 0:
                print(f"  Completed {fold + 1} folds...")
        
        print(f"\nLOSO Cross-Validation Results ({len(mae_scores)} folds):")
        print(f"  MAE:  {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}")
        print(f"  RMSE: {np.mean(rmse_scores):.4f} ± {np.std(rmse_scores):.4f}")
        print(f"  R²:   {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")
        
        return {
            'mae_mean': np.mean(mae_scores),
            'mae_std': np.std(mae_scores),
            'rmse_mean': np.mean(rmse_scores),
            'rmse_std': np.std(rmse_scores),
            'r2_mean': np.mean(r2_scores),
            'r2_std': np.std(r2_scores)
        }
    
    def plot_feature_importance(self, top_n=20, save_path='feature_importance.png'):
        """
        Plot top feature importances
        
        Args:
            top_n: Number of top features to display
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 8))
        top_features = self.feature_importance.head(top_n)
        
        sns.barplot(data=top_features, y='feature', x='importance', palette='viridis')
        plt.title(f'Top {top_n} Most Important Features for Autism Severity Prediction')
        plt.xlabel('Importance Score')
        plt.ylabel('Feature')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nFeature importance plot saved to: {save_path}")
        plt.close()
    
    def plot_predictions(self, y_true, y_pred, dataset_name="Test", save_path='predictions.png'):
        """
        Plot predicted vs actual severity scores
        
        Args:
            y_true: True severity scores
            y_pred: Predicted severity scores
            dataset_name: Name of dataset
            save_path: Path to save plot
        """
        plt.figure(figsize=(8, 8))
        plt.scatter(y_true, y_pred, alpha=0.5, edgecolors='k', linewidth=0.5)
        plt.plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect Prediction')
        
        plt.xlabel('True Severity Score', fontsize=12)
        plt.ylabel('Predicted Severity Score', fontsize=12)
        plt.title(f'{dataset_name} Set: Predicted vs Actual Severity Scores', fontsize=14)
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions plot saved to: {save_path}")
        plt.close()
    
    def save_model(self, model_path='autism_severity_model.pkl'):
        """
        Save trained model and scaler
        
        Args:
            model_path: Path to save model
        """
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'feature_importance': self.feature_importance
        }
        joblib.dump(model_data, model_path)
        print(f"\nModel saved to: {model_path}")
    
    def load_model(self, model_path='autism_severity_model.pkl'):
        """
        Load trained model and scaler
        
        Args:
            model_path: Path to model file
        """
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.feature_importance = model_data['feature_importance']
        print(f"Model loaded from: {model_path}")


def main():
    """
    Main training pipeline
    """
    print("=" * 70)
    print("Autism Severity Prediction Model Training")
    print("=" * 70)
    
    # Load processed data
    print("\nLoading processed data...")
    df = pd.read_csv('dream_dataset_processed.csv')
    print(f"Loaded {len(df)} samples from {df['participant_id'].nunique()} participants")
    
    # Initialize model
    model = AutismSeverityModel()
    
    # Prepare features
    X, y, groups = model.prepare_features(df)
    
    # Split data (80-20 train-test split, stratified by participant)
    print("\nSplitting data into train and test sets...")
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
    
    print(f"Train set: {len(X_train)} samples from {len(train_participants)} participants")
    print(f"Test set: {len(X_test)} samples from {len(test_participants)} participants")
    
    # Train model
    model.train(X_train, y_train, X_test, y_test)
    
    # Evaluate on train and test sets
    train_metrics = model.evaluate(X_train, y_train, "Train")
    test_metrics = model.evaluate(X_test, y_test, "Test")
    
    # Perform LOSO cross-validation (optional, can be slow)
    print("\nNote: LOSO cross-validation can take several minutes...")
    user_input = input("Run LOSO cross-validation? (y/n): ").lower()
    if user_input == 'y':
        cv_metrics = model.cross_validate_loso(X, y, groups)
    
    # Plot feature importance
    model.plot_feature_importance(top_n=20)
    
    # Plot predictions
    model.plot_predictions(y_test, test_metrics['predictions'], "Test")
    
    # Save model
    model.save_model('autism_severity_model.pkl')
    
    # Print summary
    print("\n" + "=" * 70)
    print("Training Summary")
    print("=" * 70)
    print(f"Model: LightGBM Regressor")
    print(f"Features: {len(model.feature_columns)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"\nTest Performance:")
    print(f"  MAE:  {test_metrics['mae']:.4f} (lower is better)")
    print(f"  RMSE: {test_metrics['rmse']:.4f} (lower is better)")
    print(f"  R²:   {test_metrics['r2']:.4f} (higher is better)")
    print("\nTop 10 Most Important Features:")
    print(model.feature_importance.head(10).to_string(index=False))
    print("\n" + "=" * 70)
    
    return model


if __name__ == "__main__":
    model = main()

# Made with Bob
