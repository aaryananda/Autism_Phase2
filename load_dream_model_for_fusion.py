"""
Load DREAM Model for Multimodal Fusion
This script demonstrates how to load the saved DREAM ensemble model
and use it for predictions in a multimodal fusion system.
"""

import pickle
import joblib
import numpy as np
import pandas as pd
import json


class DREAMModelLoader:
    """Load and use the trained DREAM ensemble model"""
    
    def __init__(self, model_path='dream_ensemble_complete.pkl'):
        """
        Load the complete ensemble package
        
        Args:
            model_path: Path to the saved ensemble model
        """
        print("Loading DREAM ensemble model...")
        with open(model_path, 'rb') as f:
            self.ensemble = pickle.load(f)
        
        self.lgbm_model = self.ensemble['lgbm_model']
        self.rf_model = self.ensemble['rf_model']
        self.gb_model = self.ensemble['gb_model']
        self.scaler = self.ensemble['scaler']
        self.weights = self.ensemble['weights']
        self.feature_names = self.ensemble['feature_names']
        
        print(f"✓ Model loaded successfully")
        print(f"  - Features: {len(self.feature_names)}")
        print(f"  - Ensemble weights: LGBM={self.weights['lgbm']}, RF={self.weights['rf']}, GB={self.weights['gb']}")
    
    def predict_from_features(self, features):
        """
        Make prediction from feature array
        
        Args:
            features: numpy array or pandas DataFrame with features
            
        Returns:
            dict: Prediction results with severity score and ADOS score
        """
        # Convert to DataFrame if needed
        if isinstance(features, np.ndarray):
            features = pd.DataFrame(features, columns=self.feature_names)
        
        # Ensure correct feature order
        features = features[self.feature_names]
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Get predictions from each model
        lgbm_pred = self.lgbm_model.predict(features_scaled)
        rf_pred = self.rf_model.predict(features_scaled)
        gb_pred = self.gb_model.predict(features_scaled)
        
        # Ensemble prediction
        ensemble_pred = (
            self.weights['lgbm'] * lgbm_pred +
            self.weights['rf'] * rf_pred +
            self.weights['gb'] * gb_pred
        )
        
        # Clip to valid range
        severity_score = np.clip(ensemble_pred, 0, 1)
        ados_score = severity_score * 28
        
        return {
            'severity_score': float(severity_score[0]),
            'ados_score': float(ados_score[0]),
            'individual_predictions': {
                'lgbm': float(lgbm_pred[0]),
                'rf': float(rf_pred[0]),
                'gb': float(gb_pred[0])
            }
        }
    
    def predict_from_behavioral_data(self, behavioral_json_path):
        """
        Make prediction from DREAM behavioral JSON file
        
        Args:
            behavioral_json_path: Path to behavioral data JSON file
            
        Returns:
            dict: Prediction results
        """
        # Load behavioral data
        with open(behavioral_json_path, 'r') as f:
            data = json.load(f)
        
        # Extract features (you'll need to implement feature engineering)
        # This is a placeholder - implement based on your feature engineering pipeline
        print("Note: Feature engineering from raw JSON needs to be implemented")
        print("Use the feature engineering pipeline from your training script")
        
        return None
    
    def get_model_info(self):
        """Get information about the loaded model"""
        return {
            'feature_count': len(self.feature_names),
            'ensemble_weights': self.weights,
            'lgbm_params': self.ensemble['lgbm_params'],
            'rf_params': self.ensemble['rf_params'],
            'gb_params': self.ensemble['gb_params'],
            'test_metrics': self.ensemble['test_metrics']
        }


def load_individual_models():
    """
    Alternative: Load individual model components separately
    Useful if you want more control over the ensemble
    """
    print("\nLoading individual model components...")
    
    lgbm_model = joblib.load('dream_lgbm_model.pkl')
    rf_model = joblib.load('dream_rf_model.pkl')
    gb_model = joblib.load('dream_gb_model.pkl')
    scaler = joblib.load('dream_scaler.pkl')
    
    print("✓ Individual models loaded:")
    print("  - LightGBM model")
    print("  - Random Forest model")
    print("  - Gradient Boosting model")
    print("  - Feature scaler")
    
    return lgbm_model, rf_model, gb_model, scaler


def example_usage():
    """Example of how to use the loaded model"""
    
    # Method 1: Load complete ensemble package
    print("="*80)
    print("METHOD 1: Load Complete Ensemble Package")
    print("="*80)
    
    dream_model = DREAMModelLoader('dream_ensemble_complete.pkl')
    
    # Get model info
    info = dream_model.get_model_info()
    print(f"\nModel Information:")
    print(f"  Test MAE (ADOS): {info['test_metrics']['mae_ados']:.2f} points")
    print(f"  Test R²: {info['test_metrics']['r2_severity']:.4f}")
    
    # Example prediction (you need actual feature data)
    # features = np.random.rand(1, len(dream_model.feature_names))  # Placeholder
    # result = dream_model.predict_from_features(features)
    # print(f"\nPrediction:")
    # print(f"  Severity Score: {result['severity_score']:.4f}")
    # print(f"  ADOS Score: {result['ados_score']:.2f}")
    
    # Method 2: Load individual models
    print("\n" + "="*80)
    print("METHOD 2: Load Individual Models")
    print("="*80)
    
    lgbm, rf, gb, scaler = load_individual_models()
    
    print("\n" + "="*80)
    print("READY FOR MULTIMODAL FUSION")
    print("="*80)
    print("\nYou can now use these models in your multimodal fusion system:")
    print("1. Video modality → video_model.pkl")
    print("2. Audio modality → audio_model.h5")
    print("3. DREAM modality → dream_ensemble_complete.pkl")
    print("\nCombine predictions using weighted fusion for final autism severity score.")


if __name__ == "__main__":
    example_usage()

# Made with Bob
