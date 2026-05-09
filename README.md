# DREAM Dataset Autism Severity Prediction

Machine learning project for predicting autism behavioral severity scores (0-1 scale) from the DREAM dataset using Robot-Enhanced Therapy (RET) behavioral data.

## Project Overview

This project uses LightGBM regression to predict normalized autism severity scores from multimodal behavioral data collected during robot-enhanced therapy sessions. The model analyzes:

- **Skeleton tracking data**: 10 body joints with 3D coordinates
- **Gaze patterns**: Eye and head rotation data
- **Clinical assessments**: ADOS (Autism Diagnostic Observation Schedule) scores
- **Session metadata**: Participant demographics, task information

## Output

The model predicts a **severity score between 0 and 1**:
- **0.0 - 0.3**: Low severity (minimal autism symptoms)
- **0.3 - 0.6**: Moderate severity
- **0.6 - 1.0**: High severity (significant autism symptoms)

**Higher score = Higher severity** (as requested)

## Project Structure

```
DREAMdataset/
├── data_loader.py              # Load and process DREAM JSON files
├── train_model.py              # Train LightGBM model
├── predict_severity.py         # Predict severity from new JSON files
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── dream_dataset_processed.csv # Processed training data
├── autism_severity_model.pkl   # Trained model (after training)
├── feature_importance.png      # Feature importance plot
├── predictions.png             # Prediction visualization
└── User X/                     # User data directories
    └── *.json                  # DREAM dataset JSON files
```

## Installation

### 1. Prerequisites

- Python 3.8+
- macOS/Linux/Windows

### 2. Install Dependencies

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install required packages
pip install -r requirements.txt

# For macOS users (if LightGBM fails):
brew install libomp
```

### 3. Verify Installation

```bash
python -c "import lightgbm; print('LightGBM version:', lightgbm.__version__)"
```

## Usage

### Step 1: Load and Process Data

```bash
python data_loader.py
```

This will:
- Load all JSON files from User 1 to User 81
- Extract behavioral features (skeleton, gaze, etc.)
- Extract ADOS scores and normalize to 0-1 severity scores
- Save processed data to `dream_dataset_processed.csv`

**Output:**
- Processed data with 207 features
- ~3000+ sessions from 61 participants
- Severity scores normalized from ADOS total scores

### Step 2: Train the Model

```bash
python train_model.py
```

This will:
- Load processed data
- Split into train/test sets (80/20 by participant)
- Train LightGBM regression model
- Evaluate performance (MAE, RMSE, R²)
- Optionally run Leave-One-Subject-Out cross-validation
- Save trained model to `autism_severity_model.pkl`
- Generate visualizations

**Expected Performance:**
- MAE: ~0.05-0.10 (on 0-1 scale)
- RMSE: ~0.08-0.12
- R²: ~0.60-0.80

### Step 3: Predict Severity Scores

```bash
# Predict from a single JSON file
python predict_severity.py "User 12/User 12_0_diagnosis abilities_20170313_140832.371000.json"
```

**Example Output:**
```
PREDICTION RESULTS
======================================================================
File: User 12_0_diagnosis abilities_20170313_140832.371000.json
Participant ID: 12
Age (months): 62
Gender: male
ADOS Total Score: 18

----------------------------------------------------------------------
SEVERITY SCORE: 0.6429
SEVERITY LEVEL: High
INTERPRETATION: Significant autism symptoms
----------------------------------------------------------------------
```

## Python API Usage

### Load and Process Data

```python
from data_loader import DREAMDataLoader

# Initialize loader
loader = DREAMDataLoader(dataset_path=".")

# Load all users
df = loader.load_all_users(user_range=(1, 81))

# Get diagnosis sessions only
diagnosis_df = loader.get_diagnosis_sessions(df)

# Normalize ADOS scores to 0-1
diagnosis_df = loader.normalize_ados_scores(diagnosis_df)
```

### Train Model

```python
from train_model import AutismSeverityModel
import pandas as pd

# Load data
df = pd.read_csv('dream_dataset_processed.csv')

# Initialize and train model
model = AutismSeverityModel()
X, y, groups = model.prepare_features(df)
model.train(X_train, y_train, X_val, y_val)

# Evaluate
metrics = model.evaluate(X_test, y_test)

# Save model
model.save_model('autism_severity_model.pkl')
```

### Predict Severity

```python
from predict_severity import SeverityPredictor

# Load predictor
predictor = SeverityPredictor('autism_severity_model.pkl')

# Predict from JSON file
result = predictor.predict_from_json('path/to/file.json')

print(f"Severity Score: {result['severity_score']:.4f}")
print(f"Severity Level: {result['severity_level']}")
print(f"Interpretation: {result['interpretation']}")
```

## Features Extracted

### Skeleton Features (150 features)
- 10 body joints: head, shoulders, elbows, wrists, hands
- For each joint: x, y, z coordinates
- Statistics: mean, std, min, max, range
- Confidence scores

### Gaze Features (18 features)
- Eye gaze: rotation (rx, ry, rz)
- Head gaze: rotation (rx, ry, rz)
- Statistics: mean, std, range

### Metadata Features (39 features)
- Participant: age, gender
- Task: ability, difficulty, duration
- Session: frame rate, condition

## Model Details

### Algorithm
- **LightGBM Regressor** (Gradient Boosting Decision Trees)
- Optimized for tabular data with missing values
- Handles non-linear relationships

### Hyperparameters
```python
{
    'objective': 'regression',
    'num_leaves': 31,
    'max_depth': 6,
    'learning_rate': 0.05,
    'n_estimators': 500,
    'min_child_samples': 10,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1
}
```

### Evaluation Strategy
- **Train/Test Split**: 80/20 by participant (prevents data leakage)
- **Cross-Validation**: Leave-One-Subject-Out (LOSO)
- **Metrics**: MAE, RMSE, R² score

## Dataset Information

### DREAM Dataset
- **Source**: Robot-Enhanced Therapy sessions for children with autism
- **Participants**: 61 children (User 3-81, not all consecutive)
- **Sessions**: Multiple diagnosis and intervention sessions per participant
- **Data Types**: Skeleton tracking, gaze patterns, ADOS assessments

### ADOS Scores
- **Communication**: Communication deficits
- **Interaction**: Social interaction difficulties
- **Stereotype**: Repetitive/stereotyped behaviors
- **Play**: Play behavior patterns
- **Total**: Overall severity (0-28, normalized to 0-1)

## Troubleshooting

### LightGBM Installation Issues (macOS)

```bash
# Install OpenMP library
brew install libomp

# Reinstall LightGBM
pip uninstall lightgbm
pip install lightgbm --no-cache-dir
```

### Missing Data

The model handles missing values automatically:
- Fills with median values
- Uses LightGBM's built-in missing value handling

### Low Performance

If model performance is poor:
1. Check data quality (missing values, outliers)
2. Increase training data (use more sessions)
3. Tune hyperparameters
4. Try feature engineering (add derived features)

## Citation

If you use this code or the DREAM dataset, please cite:

```
DREAM Dataset: Development of Robot-Enhanced therapy for children with AutisM spectrum disorders
```

## License

This project is for educational and research purposes.

## Contact

For questions or issues, please open an issue on the repository.

---

**Note**: This model is for research purposes only and should not be used for clinical diagnosis without proper validation and approval from medical professionals.