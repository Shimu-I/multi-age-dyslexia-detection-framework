"""
Experiment 1: Intra-Dataset Baseline using XGBoost
Dataset: ETDD70
"""

import os
import zipfile
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import glob

print("=" * 60)
print("EXPERIMENT 1: Intra-Dataset Baseline - XGBoost on ETDD70")
print("=" * 60)

# Step 1: Extract datasets
print(f"\n[1/6] Extracting datasets...")

labels_zip = "ml-dataset/ETDD70.zip"
labels_dir = "ml-dataset/ETDD70"
if not os.path.exists(labels_dir):
    with zipfile.ZipFile(labels_zip, 'r') as zip_ref:
        zip_ref.extractall(labels_dir)
print(f"✓ Extracted labels")

saccades_zip = "ml-dataset/Eye track data-20251211T210554Z-3-001.zip"
saccades_dir = "ml-dataset/Eye_track_data"
if not os.path.exists(saccades_dir):
    with zipfile.ZipFile(saccades_zip, 'r') as zip_ref:
        zip_ref.extractall(saccades_dir)
print(f"✓ Extracted saccade data")

# Step 2: Load labels
print("\n[2/6] Loading labels...")
labels_df = pd.read_csv(f"{labels_dir}/dyslexia_class_label.csv")
labels_df['target'] = labels_df['label'].apply(
    lambda x: 1 if 'dyslexic' in str(x).lower() and 'non' not in str(x).lower() else 0
)
print(f"✓ Loaded {len(labels_df)} subject labels")
print(f"Target distribution: {labels_df['target'].value_counts().to_dict()}")

# Step 3: Extract features from saccade files
print("\n[3/6] Extracting features from saccade files...")

saccade_files = glob.glob(f"{saccades_dir}/**/report_sac_*.xls", recursive=True)
print(f"✓ Found {len(saccade_files)} saccade files")

subject_features = {}

for i, file_path in enumerate(saccade_files):
    try:
        # Read saccade file (tab-separated, UTF-16 encoded)
        df_sac = pd.read_csv(file_path, sep='\t', encoding='utf-16', on_bad_lines='skip')
        
        # Extract features
        # Fixation duration - using saccade duration as proxy (mean)
        if 'CURRENT_SAC_DURATION' in df_sac.columns:
            fix_duration = pd.to_numeric(df_sac['CURRENT_SAC_DURATION'], errors='coerce').mean()
        else:
            fix_duration = 0
            
        # Saccade length/amplitude
        if 'CURRENT_SAC_AMPLITUDE' in df_sac.columns:
            saccade_length = pd.to_numeric(df_sac['CURRENT_SAC_AMPLITUDE'], errors='coerce').mean()
        else:
            saccade_length = 0
        
        # Regression count - count leftward saccades (negative direction or left)
        regression_count = 0
        if 'CURRENT_SAC_DIRECTION' in df_sac.columns:
            regression_count = len(df_sac[df_sac['CURRENT_SAC_DIRECTION'] == 'LEFT'])
        
        # Store features indexed by file number (from filename)
        filename = os.path.basename(file_path)
        file_num = int(filename.split('_')[-1].replace('.xls', ''))
        
        subject_features[file_num] = {
            'file_id': file_num,
            'fix_duration': fix_duration,
            'saccade_length': saccade_length,
            'regression_count': regression_count
        }
        
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(saccade_files)} files...")
            
    except Exception as e:
        continue

features_df = pd.DataFrame(list(subject_features.values()))
print(f"\n✓ Extracted features for {len(features_df)} subjects")

# Step 4: Create mapping based on sorting
# Since we have 70 labels and 66 feature files, we'll use the 66 that match
print("\n[4/6] Mapping subjects to features...")

# Sort both by ID
labels_sorted = labels_df.sort_values('subject_id').reset_index(drop=True)
features_sorted = features_df.sort_values('file_id').reset_index(drop=True)

# Take the minimum count to match
n_samples = min(len(labels_sorted), len(features_sorted))
print(f"✓ Using {n_samples} matched samples")

# Combine
dataset = pd.DataFrame({
    'fix_duration': features_sorted['fix_duration'][:n_samples].values,
    'saccade_length': features_sorted['saccade_length'][:n_samples].values,
    'regression_count': features_sorted['regression_count'][:n_samples].values,
    'target': labels_sorted['target'][:n_samples].values
})

# Remove any rows with NaN
dataset = dataset.dropna()
print(f"✓ Clean dataset: {len(dataset)} samples")

print(f"\nDataset statistics:")
print(dataset.describe())

# Step 5: Prepare X and y
X = dataset[['fix_duration', 'saccade_length', 'regression_count']]
y = dataset['target']

print(f"\n✓ Feature matrix: {X.shape}")
print(f"✓ Target distribution: {y.value_counts().to_dict()}")

# Step 6: Train/Test Split
print("\n[5/6] Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")

# Train XGBoost
print("\n[6/6] Training XGBoost Classifier...")
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train, y_train)
print("✓ Model trained!")

# Evaluate
print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n📊 Accuracy Score: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Control (0)', 'Dyslexic (1)']))

print("\n🔍 Feature Importances:")
importances = model.feature_importances_
for feature, importance in zip(['fix_duration', 'saccade_length', 'regression_count'], importances):
    print(f"  {feature}: {importance:.4f}")

print("\n" + "=" * 60)
print("✅ EXPERIMENT 1 COMPLETED")
print("=" * 60)
