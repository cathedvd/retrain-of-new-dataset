# ============================================================
#   IMPORT LIBRARIES
# ============================================================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, classification_report, 
                            confusion_matrix, f1_score)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import joblib
import time
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# ============================================================
#   CONFIGURATION
# ============================================================
CONFIG = {
    'data_path': 'new-dataset.csv',
    'test_size': 0.20,
    'val_size': 0.10,  # 10% of training for validation
    'random_state': 42,
    'n_estimators': 100,
    'model_path': 'url_classifier_model.pkl',
    'scaler_path': 'url_scaler.pkl',
    'label_encoder_path': 'label_encoder.pkl'
}

# ============================================================
#   LOAD DATASET
# ============================================================
print("\n" + "="*60)
print("   LOADING DATA")
print("="*60)

missing_values = ["n/a", "na", "NaN", "Infinity", "-Infinity"]

df = pd.read_csv(CONFIG['data_path'], 
                 na_values=missing_values,
                 skipinitialspace=True)

print(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ============================================================
#   DATA CLEANING
# ============================================================
print("\n" + "="*60)
print("   DATA CLEANING")
print("="*60)

# Check for missing values
print("\nMissing values per column:")
missing_counts = df.isnull().sum()
if missing_counts.sum() > 0:
    print(missing_counts[missing_counts > 0])
else:
    print("No missing values found")

# Drop rows with missing label
label_col = df.columns[-1]
initial_rows = len(df)
df = df.dropna(subset=[label_col])
print(f"\nRows dropped due to missing labels: {initial_rows - len(df)}")

# Fill missing numeric values with 0
df = df.fillna(0)

# Replace any remaining infinite values
df = df.replace([np.inf, -np.inf], 0)

print(f"Final dataset shape: {df.shape}")

# ============================================================
#   CLASS DISTRIBUTION ANALYSIS
# ============================================================
print("\n" + "="*60)
print("   CLASS DISTRIBUTION")
print("="*60)

class_dist = df[label_col].value_counts()
print("\nOriginal class distribution:")
for class_name, count in class_dist.items():
    percentage = (count / len(df)) * 100
    print(f"  {class_name}: {count} ({percentage:.2f}%)")

# ============================================================
#   FEATURES + LABEL PREPARATION
# ============================================================
print("\n" + "="*60)
print("   FEATURE PREPARATION")
print("="*60)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

feature_names = list(df.columns[:-1])
print(f"\nTotal features: {len(feature_names)}")

# Encode labels if they are strings
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print(f"\nLabel encoding:")
for i, class_name in enumerate(label_encoder.classes_):
    print(f"  {class_name} -> {i}")

# ============================================================
#   TRAIN-TEST SPLIT (BEFORE SMOTE!)
# ============================================================
print("\n" + "="*60)
print("   SPLITTING DATA")
print("="*60)

# First split: Train+Val vs Test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y_encoded, 
    test_size=CONFIG['test_size'], 
    random_state=CONFIG['random_state'],
    stratify=y_encoded  # Maintain class distribution
)

# Second split: Train vs Validation
val_size_adjusted = CONFIG['val_size'] / (1 - CONFIG['test_size'])
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=val_size_adjusted,
    random_state=CONFIG['random_state'],
    stratify=y_temp
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Validation set: {X_val.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

print("\nTraining set class distribution:")
for class_idx, count in sorted(Counter(y_train).items()):
    class_name = label_encoder.classes_[class_idx]
    print(f"  {class_name}: {count}")

# ============================================================
#   APPLY SMOTE (ONLY ON TRAINING DATA!)
# ============================================================
print("\n" + "="*60)
print("   APPLYING SMOTE TO TRAINING DATA")
print("="*60)

print(f"Before SMOTE: {len(y_train)} training samples")

oversample = SMOTE(random_state=CONFIG['random_state'])
X_train_resampled, y_train_resampled = oversample.fit_resample(X_train, y_train)

print(f"After SMOTE: {len(y_train_resampled)} training samples")
print("\nResampled training set class distribution:")
for class_idx, count in sorted(Counter(y_train_resampled).items()):
    class_name = label_encoder.classes_[class_idx]
    print(f"  {class_name}: {count}")

# ============================================================
#   FEATURE SCALING
# ============================================================
print("\n" + "="*60)
print("   FEATURE SCALING")
print("="*60)

# Note: Random Forest doesn't require scaling, but it doesn't hurt
# and allows easy model swapping later
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("Scaling applied using StandardScaler")
print(f"Feature means (sample): {scaler.mean_[:5]}")
print(f"Feature stds (sample): {scaler.scale_[:5]}")

# ============================================================
#   TRAIN RANDOM FOREST
# ============================================================
print("\n" + "="*60)
print("   TRAINING RANDOM FOREST CLASSIFIER")
print("="*60)

classifier = RandomForestClassifier(
    n_estimators=CONFIG['n_estimators'],
    criterion='entropy',
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=CONFIG['random_state'],
    n_jobs=-1,  # Use all CPU cores
    verbose=1
)

print(f"\nModel parameters:")
print(f"  n_estimators: {CONFIG['n_estimators']}")
print(f"  criterion: entropy")
print(f"  n_jobs: -1 (all cores)")

start_time = time.time()
classifier.fit(X_train_scaled, y_train_resampled)
training_time = time.time() - start_time

print(f"\nTraining completed in {training_time:.2f} seconds")

# ============================================================
#   VALIDATION SET EVALUATION
# ============================================================
print("\n" + "="*60)
print("   VALIDATION SET EVALUATION")
print("="*60)

y_val_pred = classifier.predict(X_val_scaled)
val_accuracy = accuracy_score(y_val, y_val_pred)
val_f1 = f1_score(y_val, y_val_pred, average='weighted')

print(f"Validation Accuracy: {val_accuracy:.4f}")
print(f"Validation F1-Score (weighted): {val_f1:.4f}")

# ============================================================
#   CROSS-VALIDATION
# ============================================================
print("\n" + "="*60)
print("   CROSS-VALIDATION ON TRAINING DATA")
print("="*60)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CONFIG['random_state'])
cv_scores = cross_val_score(classifier, X_train_scaled, y_train_resampled, 
                            cv=cv, scoring='accuracy', n_jobs=-1)

print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"Individual fold scores: {[f'{s:.4f}' for s in cv_scores]}")

# ============================================================
#   TEST SET EVALUATION
# ============================================================
print("\n" + "="*60)
print("   TEST SET EVALUATION")
print("="*60)

start_time = time.time()
y_test_pred = classifier.predict(X_test_scaled)
inference_time = time.time() - start_time

test_accuracy = accuracy_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred, average='weighted')

print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test F1-Score (weighted): {test_f1:.4f}")
print(f"Inference time: {inference_time:.4f} seconds")
print(f"Average time per sample: {(inference_time / len(y_test)) * 1000:.4f} ms")

print("\n" + "-"*60)
print("CLASSIFICATION REPORT")
print("-"*60)
print(classification_report(y_test, y_test_pred, 
                          target_names=label_encoder.classes_,
                          digits=4))

# ============================================================
#   CONFUSION MATRIX
# ============================================================
print("\n" + "="*60)
print("   CONFUSION MATRIX")
print("="*60)

cm = confusion_matrix(y_test, y_test_pred)
print("\nConfusion Matrix:")
print(cm)

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.title('Confusion Matrix - Test Set')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\nConfusion matrix saved as 'confusion_matrix.png'")

# ============================================================
#   FEATURE IMPORTANCE
# ============================================================
print("\n" + "="*60)
print("   FEATURE IMPORTANCE ANALYSIS")
print("="*60)

feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': classifier.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 20 Most Important Features:")
print(feature_importance.head(20).to_string(index=False))

# Plot feature importance
plt.figure(figsize=(10, 8))
top_features = feature_importance.head(20)
plt.barh(range(len(top_features)), top_features['importance'])
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Importance')
plt.title('Top 20 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("\nFeature importance plot saved as 'feature_importance.png'")

# Save full feature importance to CSV
feature_importance.to_csv('feature_importance.csv', index=False)
print("Full feature importance saved as 'feature_importance.csv'")

# ============================================================
#   PER-CLASS PERFORMANCE ANALYSIS
# ============================================================
print("\n" + "="*60)
print("   PER-CLASS PERFORMANCE ANALYSIS")
print("="*60)

for i, class_name in enumerate(label_encoder.classes_):
    class_mask = (y_test == i)
    if class_mask.sum() > 0:
        class_acc = accuracy_score(y_test[class_mask], y_test_pred[class_mask])
        tp = ((y_test == i) & (y_test_pred == i)).sum()
        fp = ((y_test != i) & (y_test_pred == i)).sum()
        fn = ((y_test == i) & (y_test_pred != i)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        print(f"\n{class_name}:")
        print(f"  Samples: {class_mask.sum()}")
        print(f"  Accuracy: {class_acc:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")

# ============================================================
#   MODEL INFORMATION
# ============================================================
print("\n" + "="*60)
print("   MODEL INFORMATION")
print("="*60)

print(f"Model type: {type(classifier).__name__}")
print(f"Number of features: {classifier.n_features_in_}")
print(f"Number of classes: {len(classifier.classes_)}")
print(f"Number of trees: {classifier.n_estimators}")
print(f"Classes: {label_encoder.classes_}")

# ============================================================
#   SAVE MODEL, SCALER, AND LABEL ENCODER
# ============================================================
print("\n" + "="*60)
print("   SAVING MODEL ARTIFACTS")
print("="*60)

joblib.dump(classifier, CONFIG['model_path'])
joblib.dump(scaler, CONFIG['scaler_path'])
joblib.dump(label_encoder, CONFIG['label_encoder_path'])

print(f"Model saved to: {CONFIG['model_path']}")
print(f"Scaler saved to: {CONFIG['scaler_path']}")
print(f"Label encoder saved to: {CONFIG['label_encoder_path']}")

# Verify saved models can be loaded
try:
    loaded_model = joblib.load(CONFIG['model_path'])
    loaded_scaler = joblib.load(CONFIG['scaler_path'])
    loaded_encoder = joblib.load(CONFIG['label_encoder_path'])
    print("\n✓ Model artifacts verified - all files load correctly")
except Exception as e:
    print(f"\n✗ Error loading saved artifacts: {e}")

# ============================================================
#   SUMMARY
# ============================================================
print("\n" + "="*60)
print("   TRAINING SUMMARY")
print("="*60)

summary = f"""
Dataset: {CONFIG['data_path']}
Total samples: {len(df)}
Features: {len(feature_names)}
Classes: {len(label_encoder.classes_)}

Data Split:
  Training: {len(y_train_resampled)} (after SMOTE)
  Validation: {len(y_val)}
  Test: {len(y_test)}

Model Performance:
  Training CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})
  Validation Accuracy: {val_accuracy:.4f}
  Test Accuracy: {test_accuracy:.4f}
  Test F1-Score: {test_f1:.4f}

Training Time: {training_time:.2f}s
Inference Time: {(inference_time / len(y_test)) * 1000:.4f}ms per sample

Model saved to: {CONFIG['model_path']}
"""

print(summary)

# Save summary to file
with open('training_summary.txt', 'w') as f:
    f.write(summary)

print("="*60)
print("   TRAINING COMPLETE!")
print("="*60)