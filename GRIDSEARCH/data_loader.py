"""
DREAM Dataset Data Loader
Loads and processes JSON files from the DREAM dataset for autism severity prediction
"""

import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class DREAMDataLoader:
    """
    Load and process DREAM dataset JSON files
    """
    
    def __init__(self, dataset_path: str = "."):
        """
        Initialize the data loader
        
        Args:
            dataset_path: Path to the directory containing User folders
        """
        self.dataset_path = Path(dataset_path)
        self.data = []
        self.metadata = []
        
    def load_json_file(self, file_path: Path) -> Optional[Dict]:
        """
        Load a single JSON file
        
        Args:
            file_path: Path to JSON file
            
        Returns:
            Dictionary containing the JSON data or None if error
        """
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            return data
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None
    
    def extract_ados_scores(self, data: Dict) -> Dict:
        """
        Extract ADOS scores from JSON data
        
        Args:
            data: JSON data dictionary
            
        Returns:
            Dictionary with ADOS scores
        """
        try:
            ados = data.get('ados', {}).get('preTest', {})
            return {
                'ados_communication': ados.get('communication', np.nan),
                'ados_interaction': ados.get('interaction', np.nan),
                'ados_stereotype': ados.get('stereotype', np.nan),
                'ados_play': ados.get('play', np.nan),
                'ados_total': ados.get('total', np.nan),
                'ados_scq': ados.get('socialCommunicationQuestionnaire', np.nan),
                'ados_module': ados.get('module', np.nan)
            }
        except Exception as e:
            print(f"Error extracting ADOS scores: {e}")
            return {}
    
    def extract_participant_info(self, data: Dict) -> Dict:
        """
        Extract participant information
        
        Args:
            data: JSON data dictionary
            
        Returns:
            Dictionary with participant info
        """
        try:
            participant = data.get('participant', {})
            return {
                'participant_id': participant.get('id', np.nan),
                'age_months': participant.get('ageInMonths', np.nan),
                'gender': participant.get('gender', 'unknown')
            }
        except Exception as e:
            print(f"Error extracting participant info: {e}")
            return {}
    
    def extract_task_info(self, data: Dict) -> Dict:
        """
        Extract task information
        
        Args:
            data: JSON data dictionary
            
        Returns:
            Dictionary with task info
        """
        try:
            task = data.get('task', {})
            return {
                'task_ability': task.get('ability', 'unknown'),
                'task_difficulty': task.get('difficultyLevel', np.nan),
                'task_duration': task.get('end', 0) - task.get('start', 0),
                'task_index': task.get('index', np.nan)
            }
        except Exception as e:
            print(f"Error extracting task info: {e}")
            return {}
    
    def extract_skeleton_features(self, data: Dict) -> Dict:
        """
        Extract statistical features from skeleton data
        
        Args:
            data: JSON data dictionary
            
        Returns:
            Dictionary with skeleton features
        """
        features = {}
        
        try:
            skeleton = data.get('skeleton', {})
            joints = ['head', 'sholder_center', 'sholder_left', 'sholder_right',
                     'elbow_left', 'elbow_right', 'wrist_left', 'wrist_right',
                     'hand_left', 'hand_right']
            
            for joint in joints:
                joint_data = skeleton.get(joint, {})
                
                # Extract x, y, z coordinates
                for coord in ['x', 'y', 'z']:
                    values = joint_data.get(coord, [])
                    # Filter out None values
                    values = [v for v in values if v is not None]
                    
                    if values:
                        features[f'{joint}_{coord}_mean'] = np.mean(values)
                        features[f'{joint}_{coord}_std'] = np.std(values)
                        features[f'{joint}_{coord}_min'] = np.min(values)
                        features[f'{joint}_{coord}_max'] = np.max(values)
                        features[f'{joint}_{coord}_range'] = np.max(values) - np.min(values)
                    else:
                        features[f'{joint}_{coord}_mean'] = np.nan
                        features[f'{joint}_{coord}_std'] = np.nan
                        features[f'{joint}_{coord}_min'] = np.nan
                        features[f'{joint}_{coord}_max'] = np.nan
                        features[f'{joint}_{coord}_range'] = np.nan
                
                # Confidence scores
                confidence = joint_data.get('confidence', [])
                confidence = [c for c in confidence if c is not None]
                if confidence:
                    features[f'{joint}_confidence_mean'] = np.mean(confidence)
                    features[f'{joint}_confidence_std'] = np.std(confidence)
                else:
                    features[f'{joint}_confidence_mean'] = np.nan
                    features[f'{joint}_confidence_std'] = np.nan
        
        except Exception as e:
            print(f"Error extracting skeleton features: {e}")
        
        return features
    
    def extract_gaze_features(self, data: Dict) -> Dict:
        """
        Extract statistical features from eye and head gaze data
        
        Args:
            data: JSON data dictionary
            
        Returns:
            Dictionary with gaze features
        """
        features = {}
        
        try:
            # Eye gaze
            eye_gaze = data.get('eye_gaze', {})
            for axis in ['rx', 'ry', 'rz']:
                values = eye_gaze.get(axis, [])
                values = [v for v in values if v is not None]
                
                if values:
                    features[f'eye_gaze_{axis}_mean'] = np.mean(values)
                    features[f'eye_gaze_{axis}_std'] = np.std(values)
                    features[f'eye_gaze_{axis}_range'] = np.max(values) - np.min(values)
                else:
                    features[f'eye_gaze_{axis}_mean'] = np.nan
                    features[f'eye_gaze_{axis}_std'] = np.nan
                    features[f'eye_gaze_{axis}_range'] = np.nan
            
            # Head gaze
            head_gaze = data.get('head_gaze', {})
            for axis in ['rx', 'ry', 'rz']:
                values = head_gaze.get(axis, [])
                values = [v for v in values if v is not None]
                
                if values:
                    features[f'head_gaze_{axis}_mean'] = np.mean(values)
                    features[f'head_gaze_{axis}_std'] = np.std(values)
                    features[f'head_gaze_{axis}_range'] = np.max(values) - np.min(values)
                else:
                    features[f'head_gaze_{axis}_mean'] = np.nan
                    features[f'head_gaze_{axis}_std'] = np.nan
                    features[f'head_gaze_{axis}_range'] = np.nan
        
        except Exception as e:
            print(f"Error extracting gaze features: {e}")
        
        return features
    
    def process_file(self, file_path: Path) -> Optional[Dict]:
        """
        Process a single JSON file and extract all features
        
        Args:
            file_path: Path to JSON file
            
        Returns:
            Dictionary with all extracted features
        """
        data = self.load_json_file(file_path)
        if data is None:
            return None
        
        # Extract all features
        features = {}
        
        # Add file metadata
        features['file_path'] = str(file_path)
        features['file_name'] = file_path.name
        features['condition'] = data.get('condition', 'unknown')
        features['frame_rate'] = data.get('frame_rate', np.nan)
        
        # Extract features from different sections
        features.update(self.extract_ados_scores(data))
        features.update(self.extract_participant_info(data))
        features.update(self.extract_task_info(data))
        features.update(self.extract_skeleton_features(data))
        features.update(self.extract_gaze_features(data))
        
        return features
    
    def load_all_users(self, user_range: Tuple[int, int] = (1, 81)) -> pd.DataFrame:
        """
        Load data from all user directories
        
        Args:
            user_range: Tuple of (start_user, end_user) inclusive
            
        Returns:
            DataFrame with all extracted features
        """
        all_features = []
        
        start_user, end_user = user_range
        
        for user_num in range(start_user, end_user + 1):
            user_dir = self.dataset_path / f"User {user_num}"
            
            if not user_dir.exists():
                print(f"User {user_num} directory not found, skipping...")
                continue
            
            print(f"Processing User {user_num}...")
            
            # Get all JSON files in user directory
            json_files = list(user_dir.glob("*.json"))
            
            for json_file in json_files:
                features = self.process_file(json_file)
                if features:
                    all_features.append(features)
        
        # Convert to DataFrame
        df = pd.DataFrame(all_features)
        
        print(f"\nLoaded {len(df)} files from {len(df['participant_id'].unique())} unique participants")
        print(f"Total features extracted: {len(df.columns)}")
        
        return df
    
    def get_diagnosis_sessions(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter to only diagnosis sessions (contain ADOS scores)
        
        Args:
            df: DataFrame with all sessions
            
        Returns:
            DataFrame with only diagnosis sessions
        """
        diagnosis_df = df[df['ados_total'].notna()].copy()
        print(f"Found {len(diagnosis_df)} diagnosis sessions with ADOS scores")
        return diagnosis_df
    
    def normalize_ados_scores(self, df: pd.DataFrame, max_score: int = 28) -> pd.DataFrame:
        """
        Normalize ADOS total scores to 0-1 range
        
        Args:
            df: DataFrame with ADOS scores
            max_score: Maximum possible ADOS score (default 28)
            
        Returns:
            DataFrame with normalized severity score
        """
        df = df.copy()
        df['severity_score'] = df['ados_total'] / max_score
        df['severity_score'] = df['severity_score'].clip(0, 1)
        
        print(f"\nSeverity Score Statistics:")
        print(f"Mean: {df['severity_score'].mean():.3f}")
        print(f"Std: {df['severity_score'].std():.3f}")
        print(f"Min: {df['severity_score'].min():.3f}")
        print(f"Max: {df['severity_score'].max():.3f}")
        
        return df


def main():
    """
    Example usage of the data loader
    """
    print("=" * 60)
    print("DREAM Dataset Data Loader")
    print("=" * 60)
    
    # Initialize loader
    loader = DREAMDataLoader(dataset_path=".")
    
    # Load all user data
    print("\nLoading data from all users...")
    df = loader.load_all_users(user_range=(1, 81))
    
    # Filter to diagnosis sessions only
    print("\nFiltering to diagnosis sessions...")
    diagnosis_df = loader.get_diagnosis_sessions(df)
    
    # Normalize ADOS scores to severity scores (0-1)
    print("\nNormalizing ADOS scores to severity scores (0-1)...")
    diagnosis_df = loader.normalize_ados_scores(diagnosis_df)
    
    # Save processed data
    output_file = "dream_dataset_processed.csv"
    diagnosis_df.to_csv(output_file, index=False)
    print(f"\nProcessed data saved to: {output_file}")
    
    # Display summary
    print("\n" + "=" * 60)
    print("Data Loading Summary")
    print("=" * 60)
    print(f"Total sessions loaded: {len(df)}")
    print(f"Diagnosis sessions: {len(diagnosis_df)}")
    print(f"Unique participants: {diagnosis_df['participant_id'].nunique()}")
    print(f"Features extracted: {len(diagnosis_df.columns)}")
    print(f"\nFirst few rows:")
    print(diagnosis_df[['participant_id', 'age_months', 'gender', 
                        'ados_total', 'severity_score']].head(10))
    
    return diagnosis_df


if __name__ == "__main__":
    df = main()


