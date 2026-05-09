"""
Predict Autism Severity Score from DREAM Dataset JSON File
Takes a JSON file as input and outputs a severity score (0-1)
"""

import json
import numpy as np
import pandas as pd
import joblib
import sys
from pathlib import Path
from data_loader import DREAMDataLoader


class SeverityPredictor:
    """
    Predict autism severity score from DREAM dataset JSON files
    """
    
    def __init__(self, model_path='autism_severity_model.pkl'):
        """
        Initialize predictor with trained model
        
        Args:
            model_path: Path to trained model file
        """
        print(f"Loading model from {model_path}...")
        model_data = joblib.load(model_path)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        
        print(f"Model loaded successfully!")
        print(f"Features: {len(self.feature_columns)}")
    
    def predict_from_json(self, json_file_path: str) -> dict:
        """
        Predict severity score from a DREAM dataset JSON file
        
        Args:
            json_file_path: Path to JSON file
            
        Returns:
            Dictionary with prediction results
        """
        # Load and process the JSON file
        loader = DREAMDataLoader()
        features = loader.process_file(Path(json_file_path))
        
        if features is None:
            raise ValueError(f"Failed to process file: {json_file_path}")
        
        # Convert to DataFrame
        df = pd.DataFrame([features])
        
        # Prepare features (same as training)
        X = self._prepare_features(df)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Predict
        severity_score = self.model.predict(X_scaled)[0]
        severity_score = np.clip(severity_score, 0, 1)
        
        # Interpret severity level
        if severity_score < 0.3:
            severity_level = "Low"
            interpretation = "Minimal autism symptoms"
        elif severity_score < 0.6:
            severity_level = "Moderate"
            interpretation = "Moderate autism symptoms"
        else:
            severity_level = "High"
            interpretation = "Significant autism symptoms"
        
        # Get ADOS score if available
        ados_total = features.get('ados_total', None)
        
        return {
            'severity_score': float(severity_score),
            'severity_level': severity_level,
            'interpretation': interpretation,
            'ados_total': ados_total,
            'participant_id': features.get('participant_id', 'Unknown'),
            'age_months': features.get('age_months', 'Unknown'),
            'gender': features.get('gender', 'Unknown'),
            'file_name': features.get('file_name', 'Unknown')
        }
    
    def predict_from_features(self, features_dict: dict) -> float:
        """
        Predict severity score from extracted features dictionary
        
        Args:
            features_dict: Dictionary of features
            
        Returns:
            Severity score (0-1)
        """
        df = pd.DataFrame([features_dict])
        X = self._prepare_features(df)
        X_scaled = self.scaler.transform(X)
        severity_score = self.model.predict(X_scaled)[0]
        return float(np.clip(severity_score, 0, 1))
    
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for prediction (same as training)
        
        Args:
            df: DataFrame with raw features
            
        Returns:
            DataFrame with prepared features
        """
        df_processed = df.copy()
        
        # Encode gender if present
        if 'gender' in df.columns:
            df_processed['gender_encoded'] = df_processed['gender'].map({
                'male': 1, 'female': 0, 'unknown': -1
            }).fillna(-1)
        
        # Select only the features used in training
        available_features = [col for col in self.feature_columns if col in df_processed.columns]
        missing_features = [col for col in self.feature_columns if col not in df_processed.columns]
        
        if missing_features:
            print(f"Warning: {len(missing_features)} features missing, filling with 0")
            for col in missing_features:
                df_processed[col] = 0
        
        X = df_processed[self.feature_columns].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)
        
        return X
    
    def predict_batch(self, json_files: list) -> pd.DataFrame:
        """
        Predict severity scores for multiple JSON files
        
        Args:
            json_files: List of JSON file paths
            
        Returns:
            DataFrame with predictions for all files
        """
        results = []
        
        for json_file in json_files:
            try:
                result = self.predict_from_json(json_file)
                results.append(result)
            except Exception as e:
                print(f"Error processing {json_file}: {e}")
        
        return pd.DataFrame(results)


def main():
    """
    Command-line interface for severity prediction
    """
    print("=" * 70)
    print("DREAM Dataset Autism Severity Predictor")
    print("=" * 70)
    
    if len(sys.argv) < 2:
        print("\nUsage: python predict_severity.py <json_file_path>")
        print("Example: python predict_severity.py 'User 12/User 12_0_diagnosis abilities_20170313_140832.371000.json'")
        sys.exit(1)
    
    json_file_path = sys.argv[1]
    
    # Check if file exists
    if not Path(json_file_path).exists():
        print(f"\nError: File not found: {json_file_path}")
        sys.exit(1)
    
    # Load predictor
    try:
        predictor = SeverityPredictor('autism_severity_model.pkl')
    except FileNotFoundError:
        print("\nError: Model file 'autism_severity_model.pkl' not found!")
        print("Please train the model first by running: python train_model.py")
        sys.exit(1)
    
    # Make prediction
    print(f"\nProcessing file: {json_file_path}")
    print("-" * 70)
    
    try:
        result = predictor.predict_from_json(json_file_path)
        
        print("\n" + "=" * 70)
        print("PREDICTION RESULTS")
        print("=" * 70)
        print(f"\nFile: {result['file_name']}")
        print(f"Participant ID: {result['participant_id']}")
        print(f"Age (months): {result['age_months']}")
        print(f"Gender: {result['gender']}")
        
        if result['ados_total'] is not None and not np.isnan(result['ados_total']):
            print(f"ADOS Total Score: {result['ados_total']}")
        
        print("\n" + "-" * 70)
        print(f"SEVERITY SCORE: {result['severity_score']:.4f}")
        print(f"SEVERITY LEVEL: {result['severity_level']}")
        print(f"INTERPRETATION: {result['interpretation']}")
        print("-" * 70)
        
        print("\nSeverity Score Scale:")
        print("  0.0 - 0.3: Low severity (minimal symptoms)")
        print("  0.3 - 0.6: Moderate severity")
        print("  0.6 - 1.0: High severity (significant symptoms)")
        
        print("\n" + "=" * 70)
        
    except Exception as e:
        print(f"\nError during prediction: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

# Made with Bob
