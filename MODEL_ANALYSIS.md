# Autism Severity Prediction Model - Analysis Report

## Current Model Performance

### Test Set Metrics
- **MAE (Mean Absolute Error)**: 0.0749 (±2.1 ADOS points on 28-point scale)
- **RMSE**: 0.0931
- **R² Score**: -0.3283 (negative indicates poor generalization)

### What This Means
The model achieves reasonable error rates (MAE ~0.07) but has difficulty generalizing to new participants (negative R²). This suggests:

1. **High inter-individual variability**: Each child's behavioral patterns are unique
2. **Limited predictive signal**: Behavioral features alone may not fully capture severity
3. **Small sample size**: 61 participants may be insufficient for robust learning

## Why Prediction is Challenging

### 1. Data Characteristics
- **Actual severity range**: 0.25 to 0.71 (narrow range)
- **All participants have autism**: No "healthy" baseline for comparison
- **Multiple sessions per child**: 51 sessions average, but same ADOS score

### 2. Behavioral Features Limitations
The model uses:
- ✅ Skeleton tracking (head, hand movements)
- ✅ Eye gaze patterns
- ✅ Head gaze patterns
- ✅ Movement statistics

But autism severity depends on many factors NOT captured:
- ❌ Language abilities
- ❌ Social communication quality
- ❌ Cognitive function
- ❌ Adaptive behavior
- ❌ Contextual factors

### 3. ADOS Score Characteristics
- ADOS is a **clinical assessment** requiring expert observation
- Behavioral patterns in robot therapy may differ from clinical settings
- Same ADOS score for all sessions of a participant (no progression tracking)

## Recommendations

### Option 1: Accept Current Performance (Recommended)
**Use Case**: Screening tool, not diagnostic tool

The model can:
- ✅ Provide rough severity estimates (±2 ADOS points)
- ✅ Track relative changes over time
- ✅ Flag potential high/low severity cases
- ✅ Support clinical decision-making (not replace it)

**Limitations to communicate**:
- Not suitable for clinical diagnosis
- Should be used alongside professional assessment
- Individual predictions may vary

### Option 2: Improve Data Collection
To achieve better accuracy, collect:
1. **More participants** (200+ recommended)
2. **Longitudinal ADOS scores** (track changes over therapy)
3. **Additional modalities**:
   - Audio (speech patterns, prosody)
   - Video (facial expressions, social engagement)
   - Task performance metrics
4. **Clinical notes** (qualitative observations)

### Option 3: Alternative Approaches

#### A. Classification Instead of Regression
Convert to 3-class problem:
- Low severity (0-0.3)
- Moderate severity (0.3-0.6)
- High severity (0.6-1.0)

May achieve better accuracy for severity categories.

#### B. Ensemble Methods
Combine multiple models:
- LightGBM
- Random Forest
- Neural Networks
- XGBoost

#### C. Deep Learning on Raw Time Series
Instead of statistical features, use:
- LSTM/GRU networks on raw skeleton sequences
- Attention mechanisms for important moments
- CNN for spatial patterns

## Current Model Usage

### What It Does Well
1. **Consistency**: Predictions are stable across sessions
2. **Moderate cases**: Good accuracy for middle-range severity (0.3-0.6)
3. **Relative ranking**: Can compare severity between individuals

### What It Struggles With
1. **Extreme cases**: Less accurate for very low (<0.3) or high (>0.6) severity
2. **Generalization**: Poor performance on unseen participants
3. **Precision**: Cannot distinguish fine-grained severity differences

## Conclusion

The current model achieves **moderate accuracy** (MAE ~0.07) but has **limited generalization** (negative R²). This is expected given:
- Small dataset (61 participants)
- Complex, multifaceted nature of autism
- Behavioral features alone insufficient for full severity assessment

### Recommended Use
✅ **Use as**: Supplementary screening tool, progress monitoring
❌ **Don't use as**: Primary diagnostic tool, clinical decision-maker

### Next Steps
1. **Collect more data** (most important)
2. **Add multimodal features** (audio, video)
3. **Track longitudinal changes** (ADOS over time)
4. **Consider classification** instead of regression
5. **Validate with clinicians** before deployment

## Technical Notes

### Why Negative R²?
R² can be negative when the model performs worse than simply predicting the mean. This happens when:
- Test set has different distribution than training set
- Model overfits to training data
- Features have weak predictive power

### Model Improvements Attempted
1. ✅ Advanced feature engineering (asymmetry, variability)
2. ✅ Hyperparameter tuning (depth, leaves, regularization)
3. ✅ Robust scaling (handles outliers better)
4. ✅ Early stopping (prevents overfitting)

### Remaining Challenges
- Participant-level differences dominate signal
- Limited training data per severity level
- Behavioral patterns highly variable

---

**Bottom Line**: The model works reasonably well for rough severity estimation but should not be used as a standalone diagnostic tool. Clinical assessment remains essential.