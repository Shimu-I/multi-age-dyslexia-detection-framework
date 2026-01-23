"""
Visualizations for Experiment 1: XGBoost on ETDD70
"""

import os
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc
import xgboost as xgb
import glob

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("Loading and processing data...")

# Extract and load data (same as experiment script)
labels_zip = "ml-dataset/ETDD70.zip"
labels_dir = "ml-dataset/ETDD70"
saccades_zip = "ml-dataset/Eye track data-20251211T210554Z-3-001.zip"
saccades_dir = "ml-dataset/Eye_track_data"

if not os.path.exists(labels_dir):
    with zipfile.ZipFile(labels_zip, 'r') as zip_ref:
        zip_ref.extractall(labels_dir)

if not os.path.exists(saccades_dir):
    with zipfile.ZipFile(saccades_zip, 'r') as zip_ref:
        zip_ref.extractall(saccades_dir)

# Load labels
labels_df = pd.read_csv(f"{labels_dir}/dyslexia_class_label.csv")
labels_df['target'] = labels_df['label'].apply(
    lambda x: 1 if 'dyslexic' in str(x).lower() and 'non' not in str(x).lower() else 0
)

# Extract features
saccade_files = glob.glob(f"{saccades_dir}/**/report_sac_*.xls", recursive=True)
subject_features = {}

for file_path in saccade_files:
    try:
        df_sac = pd.read_csv(file_path, sep='\t', encoding='utf-16', on_bad_lines='skip')
        
        fix_duration = pd.to_numeric(df_sac['CURRENT_SAC_DURATION'], errors='coerce').mean()
        saccade_length = pd.to_numeric(df_sac['CURRENT_SAC_AMPLITUDE'], errors='coerce').mean()
        regression_count = len(df_sac[df_sac['CURRENT_SAC_DIRECTION'] == 'LEFT'])
        
        filename = os.path.basename(file_path)
        file_num = int(filename.split('_')[-1].replace('.xls', ''))
        
        subject_features[file_num] = {
            'file_id': file_num,
            'fix_duration': fix_duration,
            'saccade_length': saccade_length,
            'regression_count': regression_count
        }
    except:
        continue

features_df = pd.DataFrame(list(subject_features.values()))
labels_sorted = labels_df.sort_values('subject_id').reset_index(drop=True)
features_sorted = features_df.sort_values('file_id').reset_index(drop=True)

n_samples = min(len(labels_sorted), len(features_sorted))
dataset = pd.DataFrame({
    'fix_duration': features_sorted['fix_duration'][:n_samples].values,
    'saccade_length': features_sorted['saccade_length'][:n_samples].values,
    'regression_count': features_sorted['regression_count'][:n_samples].values,
    'target': labels_sorted['target'][:n_samples].values
})
dataset = dataset.dropna()

X = dataset[['fix_duration', 'saccade_length', 'regression_count']]
y = dataset['target']

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

print("Generating visualizations...")

# Create output directory
os.makedirs('visualizations/exp-1-visualizations', exist_ok=True)

# 1. Feature Distributions by Class
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
features = ['fix_duration', 'saccade_length', 'regression_count']
titles = ['Fixation Duration', 'Saccade Length', 'Regression Count']

for idx, (feature, title) in enumerate(zip(features, titles)):
    ax = axes[idx]
    dataset[dataset['target'] == 0][feature].hist(ax=ax, alpha=0.6, bins=15, label='Control', color='blue')
    dataset[dataset['target'] == 1][feature].hist(ax=ax, alpha=0.6, bins=15, label='Dyslexic', color='red')
    ax.set_xlabel(title, fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(f'{title} Distribution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/exp-1-visualizations/1_feature_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/exp-1-visualizations/1_feature_distributions.png")
plt.close()

# 2. Feature Correlation Heatmap
fig, ax = plt.subplots(figsize=(8, 6))
correlation = dataset[features + ['target']].corr()
sns.heatmap(correlation, annot=True, fmt='.3f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('visualizations/exp-1-visualizations/2_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/exp-1-visualizations/2_correlation_heatmap.png")
plt.close()

# 3. Confusion Matrix
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Control', 'Dyslexic'],
            yticklabels=['Control', 'Dyslexic'], ax=ax)
ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
ax.set_title('Confusion Matrix - Test Set', fontsize=16, fontweight='bold', pad=20)

# Add accuracy text
accuracy = (cm[0,0] + cm[1,1]) / cm.sum()
plt.text(0.5, -0.15, f'Accuracy: {accuracy:.2%}', 
         ha='center', transform=ax.transAxes, fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/exp-1-visualizations/3_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/exp-1-visualizations/3_confusion_matrix.png")
plt.close()

# 4. Feature Importance
fig, ax = plt.subplots(figsize=(10, 6))
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
bars = ax.barh([titles[i] for i in indices], importances[indices], color=colors)
ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
ax.set_title('Feature Importance (XGBoost)', fontsize=16, fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, axis='x')

# Add value labels
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, 
            f'{width:.3f}', ha='left', va='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('visualizations/exp-1-visualizations/4_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/exp-1-visualizations/4_feature_importance.png")
plt.close()

# 5. ROC Curve
fig, ax = plt.subplots(figsize=(8, 8))
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

ax.plot(fpr, tpr, color='darkorange', lw=3, label=f'ROC curve (AUC = {roc_auc:.3f})')
ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc="lower right", fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('visualizations/exp-1-visualizations/5_roc_curve.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/exp-1-visualizations/5_roc_curve.png")
plt.close()

# 6. Box Plots by Class
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, (feature, title) in enumerate(zip(features, titles)):
    ax = axes[idx]
    data_to_plot = [
        dataset[dataset['target'] == 0][feature],
        dataset[dataset['target'] == 1][feature]
    ]
    bp = ax.boxplot(data_to_plot, labels=['Control', 'Dyslexic'], 
                     patch_artist=True, widths=0.6)
    
    # Color the boxes
    bp['boxes'][0].set_facecolor('lightblue')
    bp['boxes'][1].set_facecolor('lightcoral')
    
    ax.set_ylabel(title, fontsize=12, fontweight='bold')
    ax.set_title(f'{title} by Class', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('visualizations/exp-1-visualizations/6_boxplots_by_class.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/exp-1-visualizations/6_boxplots_by_class.png")
plt.close()

# 7. Scatter Plot Matrix
fig, axes = plt.subplots(3, 3, figsize=(15, 15))

for i in range(3):
    for j in range(3):
        ax = axes[i, j]
        if i == j:
            # Diagonal: histogram
            dataset[dataset['target'] == 0][features[i]].hist(ax=ax, alpha=0.6, bins=15, color='blue', label='Control')
            dataset[dataset['target'] == 1][features[i]].hist(ax=ax, alpha=0.6, bins=15, color='red', label='Dyslexic')
            if i == 0:
                ax.legend()
        else:
            # Off-diagonal: scatter plot
            control = dataset[dataset['target'] == 0]
            dyslexic = dataset[dataset['target'] == 1]
            ax.scatter(control[features[j]], control[features[i]], alpha=0.6, s=50, c='blue', label='Control')
            ax.scatter(dyslexic[features[j]], dyslexic[features[i]], alpha=0.6, s=50, c='red', label='Dyslexic')
            if i == 0 and j == 1:
                ax.legend()
        
        if i == 2:
            ax.set_xlabel(titles[j], fontsize=11)
        if j == 0:
            ax.set_ylabel(titles[i], fontsize=11)
        ax.grid(True, alpha=0.3)

plt.suptitle('Feature Scatter Plot Matrix', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('visualizations/exp-1-visualizations/7_scatter_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/exp-1-visualizations/7_scatter_matrix.png")
plt.close()

# 8. Summary Dashboard
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# Confusion Matrix (top left)
ax1 = fig.add_subplot(gs[0:2, 0])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Control', 'Dyslexic'],
            yticklabels=['Control', 'Dyslexic'], ax=ax1)
ax1.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('True')

# Feature Importance (top middle-right)
ax2 = fig.add_subplot(gs[0:2, 1:])
indices = np.argsort(importances)[::-1]
bars = ax2.barh([titles[i] for i in indices], importances[indices], color=colors)
ax2.set_title('Feature Importance', fontsize=12, fontweight='bold')
ax2.set_xlabel('Importance')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax2.text(width, bar.get_y() + bar.get_height()/2, 
            f'{width:.3f}', ha='left', va='center', fontsize=10, fontweight='bold')

# Performance Metrics (bottom left)
ax3 = fig.add_subplot(gs[2, 0])
ax3.axis('off')
metrics_text = f"""
Performance Metrics
━━━━━━━━━━━━━━━━━
Accuracy:  {accuracy:.2%}
ROC AUC:   {roc_auc:.3f}

Samples:   {len(dataset)}
Train:     {len(X_train)}
Test:      {len(X_test)}
"""
ax3.text(0.1, 0.5, metrics_text, fontsize=11, verticalalignment='center',
         family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

# Class Distribution (bottom middle)
ax4 = fig.add_subplot(gs[2, 1])
class_counts = dataset['target'].value_counts()
ax4.bar(['Control', 'Dyslexic'], [class_counts[0], class_counts[1]], 
        color=['lightblue', 'lightcoral'], edgecolor='black', linewidth=1.5)
ax4.set_title('Class Distribution', fontsize=12, fontweight='bold')
ax4.set_ylabel('Count')
ax4.grid(True, alpha=0.3, axis='y')
for i, v in enumerate([class_counts[0], class_counts[1]]):
    ax4.text(i, v + 1, str(v), ha='center', fontweight='bold')

# ROC Curve (bottom right)
ax5 = fig.add_subplot(gs[2, 2])
ax5.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.3f}')
ax5.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
ax5.set_xlabel('False Positive Rate', fontsize=10)
ax5.set_ylabel('True Positive Rate', fontsize=10)
ax5.set_title('ROC Curve', fontsize=12, fontweight='bold')
ax5.legend(loc="lower right", fontsize=9)
ax5.grid(True, alpha=0.3)

plt.suptitle('Experiment 1: XGBoost on ETDD70 - Results Dashboard', 
             fontsize=16, fontweight='bold', y=0.995)
plt.savefig('visualizations/exp-1-visualizations/8_dashboard.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/exp-1-visualizations/8_dashboard.png")
plt.close()

print("\n" + "=" * 60)
print("✅ ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
print("=" * 60)
print("\nSaved files in 'visualizations/exp-1-visualizations/' directory:")
print("  1. 1_feature_distributions.png")
print("  2. 2_correlation_heatmap.png")
print("  3. 3_confusion_matrix.png")
print("  4. 4_feature_importance.png")
print("  5. 5_roc_curve.png")
print("  6. 6_boxplots_by_class.png")
print("  7. 7_scatter_matrix.png")
print("  8. 8_dashboard.png (comprehensive summary)")
print("=" * 60)
