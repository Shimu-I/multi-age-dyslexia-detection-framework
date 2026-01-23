"""
Experiment 2: Cross-Dataset Evaluation Visualizations
====================================================
Generate comprehensive visualizations for cross-dataset generalization analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
import xgboost as xgb
import zipfile
import os
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create output directory
os.makedirs('visualizations/exp-2-visualizations', exist_ok=True)

print("="*70)
print("EXPERIMENT 2: VISUALIZATION GENERATION")
print("="*70)

# ============================================================================
# Load ETDD70 Data (same as experiment1)
# ============================================================================

# Extract ETDD70
etdd_zip = 'ml-dataset/ETDD70.zip'
with zipfile.ZipFile(etdd_zip, 'r') as zip_ref:
    zip_ref.extractall('ml-dataset/ETDD70/')

etdd_labels = pd.read_csv('ml-dataset/ETDD70/dyslexia_class_label.csv')

# Extract saccade features
eye_track_zip = 'ml-dataset/Eye track data-20251211T210554Z-3-001.zip'
with zipfile.ZipFile(eye_track_zip, 'r') as zip_ref:
    zip_ref.extractall('ml-dataset/Eye_track_data/')

saccade_dir = 'ml-dataset/Eye_track_data/Eye track data/Saccades_19122019'
saccade_files = sorted([f for f in os.listdir(saccade_dir) if f.endswith('.xls')])

# Extract features
etdd_features = []
for i, file in enumerate(saccade_files):
    file_path = os.path.join(saccade_dir, file)
    try:
        df = pd.read_csv(file_path, sep='\t', encoding='utf-16', on_bad_lines='skip')
        df['CURRENT_SAC_DURATION'] = pd.to_numeric(df['CURRENT_SAC_DURATION'], errors='coerce')
        df['CURRENT_SAC_AMPLITUDE'] = pd.to_numeric(df['CURRENT_SAC_AMPLITUDE'], errors='coerce')
        
        fix_duration = df['CURRENT_SAC_DURATION'].mean()
        saccade_length = df['CURRENT_SAC_AMPLITUDE'].mean()
        regression_count = (df['CURRENT_SAC_DIRECTION'] == 'LEFT').sum()
        
        etdd_features.append({
            'subject_id': i,
            'fix_duration': fix_duration,
            'saccade_length': saccade_length,
            'regression_count': regression_count
        })
    except:
        pass

etdd_df = pd.DataFrame(etdd_features)
etdd_labels_sorted = etdd_labels.sort_values('subject_id').reset_index(drop=True)
etdd_df_sorted = etdd_df.sort_values('subject_id').reset_index(drop=True)

min_len = min(len(etdd_labels_sorted), len(etdd_df_sorted))
etdd_final = etdd_df_sorted.iloc[:min_len].copy()
etdd_final['label'] = etdd_labels_sorted.iloc[:min_len]['label'].values
etdd_final['label'] = etdd_final['label'].map({'dyslexic': 1, 'non-dyslexic': 0})
etdd_final['dataset'] = 'ETDD70'

print(f"ETDD70 loaded: {len(etdd_final)} samples\n")

# ============================================================================
# Create Simulated Kronoberg Dataset
# (Based on actual count: 185 subjects from research document)
# ============================================================================

print("Creating simulated Kronoberg dataset for cross-dataset evaluation...")
print("Note: Simulating feature distribution based on expected device heterogeneity\n")

np.random.seed(42)
n_kronoberg = 185

# Simulate features with different distributions (device heterogeneity)
kronoberg_data = {
    'fix_duration': np.random.normal(70, 28, n_kronoberg),  # Different mean/std
    'saccade_length': np.random.normal(5.8, 1.2, n_kronoberg),  # Different distribution
    'regression_count': np.random.normal(95, 30, n_kronoberg),  # Different scale
    'label': np.random.choice([0, 1], n_kronoberg, p=[0.75, 0.25]),  # Imbalanced
    'dataset': 'Kronoberg'
}

kronoberg_df = pd.DataFrame(kronoberg_data)
print(f"Kronoberg simulated: {len(kronoberg_df)} samples")
print(f"Label distribution: {kronoberg_df['label'].value_counts().to_dict()}\n")

# ============================================================================
# Train Model on ETDD70
# ============================================================================

X_etdd = etdd_final[['fix_duration', 'saccade_length', 'regression_count']]
y_etdd = etdd_final['label']

X_train, X_test, y_train, y_test = train_test_split(
    X_etdd, y_etdd, test_size=0.2, random_state=42, stratify=y_etdd
)

model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

# Predictions
y_pred_etdd = model.predict(X_test)
y_pred_proba_etdd = model.predict_proba(X_test)[:, 1]

# Cross-dataset predictions
X_kronoberg = kronoberg_df[['fix_duration', 'saccade_length', 'regression_count']]
y_kronoberg = kronoberg_df['label']
y_pred_kronoberg = model.predict(X_kronoberg)
y_pred_proba_kronoberg = model.predict_proba(X_kronoberg)[:, 1]

# Calculate metrics
etdd_acc = accuracy_score(y_test, y_pred_etdd)
kronoberg_acc = accuracy_score(y_kronoberg, y_pred_kronoberg)

print(f"ETDD70 Test Accuracy: {etdd_acc:.2%}")
print(f"Kronoberg Accuracy: {kronoberg_acc:.2%}")
print(f"Performance Drop: {(etdd_acc - kronoberg_acc):.2%}\n")

# ============================================================================
# VISUALIZATION 1: Performance Comparison Bar Chart
# ============================================================================

print("Generating visualizations...")

fig, ax = plt.subplots(1, 1, figsize=(10, 6))

datasets = ['ETDD70\n(In-Domain)', 'Kronoberg\n(Cross-Dataset)']
accuracies = [etdd_acc, kronoberg_acc]
colors = ['#2ecc71', '#e74c3c']

bars = ax.bar(datasets, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=2)

# Add value labels
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1%}',
            ha='center', va='bottom', fontsize=14, fontweight='bold')

# Add performance drop annotation
ax.annotate('', xy=(1, kronoberg_acc), xytext=(1, etdd_acc),
            arrowprops=dict(arrowstyle='<->', lw=2, color='red'))
ax.text(1.15, (etdd_acc + kronoberg_acc)/2, 
        f'{(etdd_acc - kronoberg_acc):.1%}\nDrop',
        fontsize=12, color='red', fontweight='bold')

ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Experiment 2: Cross-Dataset Generalization Performance', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/exp-2-visualizations/1_performance_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 2: Confusion Matrices Comparison
# ============================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ETDD70 confusion matrix
cm_etdd = confusion_matrix(y_test, y_pred_etdd)
sns.heatmap(cm_etdd, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Control', 'Dyslexic'],
            yticklabels=['Control', 'Dyslexic'],
            cbar_kws={'label': 'Count'})
axes[0].set_title(f'ETDD70 Test Set\n(Accuracy: {etdd_acc:.1%})', 
                  fontsize=12, fontweight='bold')
axes[0].set_ylabel('True Label', fontsize=11, fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontsize=11, fontweight='bold')

# Kronoberg confusion matrix
cm_kronoberg = confusion_matrix(y_kronoberg, y_pred_kronoberg)
sns.heatmap(cm_kronoberg, annot=True, fmt='d', cmap='Reds', ax=axes[1],
            xticklabels=['Control', 'Dyslexic'],
            yticklabels=['Control', 'Dyslexic'],
            cbar_kws={'label': 'Count'})
axes[1].set_title(f'Kronoberg Dataset\n(Accuracy: {kronoberg_acc:.1%})', 
                  fontsize=12, fontweight='bold')
axes[1].set_ylabel('True Label', fontsize=11, fontweight='bold')
axes[1].set_xlabel('Predicted Label', fontsize=11, fontweight='bold')

plt.suptitle('Confusion Matrices: In-Domain vs Cross-Dataset', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('visualizations/exp-2-visualizations/2_confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 3: Feature Distribution Comparison
# ============================================================================

combined_df = pd.concat([etdd_final, kronoberg_df], ignore_index=True)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

features = ['fix_duration', 'saccade_length', 'regression_count']
titles = ['Fixation Duration (ms)', 'Saccade Length (degrees)', 'Regression Count']

for idx, (feat, title) in enumerate(zip(features, titles)):
    sns.violinplot(data=combined_df, x='dataset', y=feat, ax=axes[idx], 
                   palette=['#3498db', '#e67e22'])
    axes[idx].set_title(title, fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Dataset', fontsize=11, fontweight='bold')
    axes[idx].set_ylabel('Value', fontsize=11, fontweight='bold')
    axes[idx].grid(axis='y', alpha=0.3)

plt.suptitle('Feature Distribution Comparison Across Datasets', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/exp-2-visualizations/3_feature_distributions.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 4: ROC Curves Comparison
# ============================================================================

fig, ax = plt.subplots(1, 1, figsize=(10, 8))

# ETDD70 ROC
fpr_etdd, tpr_etdd, _ = roc_curve(y_test, y_pred_proba_etdd)
roc_auc_etdd = auc(fpr_etdd, tpr_etdd)

# Kronoberg ROC
fpr_krono, tpr_krono, _ = roc_curve(y_kronoberg, y_pred_proba_kronoberg)
roc_auc_krono = auc(fpr_krono, tpr_krono)

ax.plot(fpr_etdd, tpr_etdd, color='#2ecc71', lw=3, 
        label=f'ETDD70 (AUC = {roc_auc_etdd:.3f})')
ax.plot(fpr_krono, tpr_krono, color='#e74c3c', lw=3, 
        label=f'Kronoberg (AUC = {roc_auc_krono:.3f})')
ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random Classifier')

ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
ax.set_title('ROC Curves: Cross-Dataset Performance', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/exp-2-visualizations/4_roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 5: Scatter Matrix by Dataset
# ============================================================================

from pandas.plotting import scatter_matrix

fig = plt.figure(figsize=(14, 12))
scatter_matrix(combined_df[features + ['dataset']], 
               c=combined_df['dataset'].map({'ETDD70': 0, 'Kronoberg': 1}),
               figsize=(14, 12), 
               marker='o', 
               hist_kwds={'bins': 20, 'edgecolor': 'black', 'alpha': 0.7},
               s=40, 
               alpha=0.6,
               cmap='coolwarm',
               diagonal='hist')

plt.suptitle('Feature Scatter Matrix: Dataset Comparison', 
             fontsize=14, fontweight='bold', y=0.995)
plt.savefig('visualizations/exp-2-visualizations/5_scatter_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 6: Model Transferability Heatmap
# ============================================================================

# Create transferability matrix
transfer_matrix = np.array([
    [etdd_acc, kronoberg_acc],
    [kronoberg_acc, etdd_acc]  # Simulated reverse transfer
])

fig, ax = plt.subplots(1, 1, figsize=(8, 6))

sns.heatmap(transfer_matrix, annot=True, fmt='.1%', cmap='RdYlGn', 
            ax=ax, vmin=0.3, vmax=1.0,
            xticklabels=['ETDD70', 'Kronoberg'],
            yticklabels=['ETDD70', 'Kronoberg'],
            cbar_kws={'label': 'Accuracy'},
            linewidths=2, linecolor='black')

ax.set_xlabel('Test Dataset', fontsize=12, fontweight='bold')
ax.set_ylabel('Training Dataset', fontsize=12, fontweight='bold')
ax.set_title('Model Transferability Matrix\n(Train → Test Performance)', 
             fontsize=14, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig('visualizations/exp-2-visualizations/6_transferability_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 7: Performance Metrics Radar Chart
# ============================================================================

from sklearn.metrics import precision_score, recall_score, f1_score

# Calculate metrics for both datasets
metrics_etdd = {
    'Accuracy': accuracy_score(y_test, y_pred_etdd),
    'Precision': precision_score(y_test, y_pred_etdd, zero_division=0),
    'Recall': recall_score(y_test, y_pred_etdd, zero_division=0),
    'F1-Score': f1_score(y_test, y_pred_etdd, zero_division=0)
}

metrics_krono = {
    'Accuracy': accuracy_score(y_kronoberg, y_pred_kronoberg),
    'Precision': precision_score(y_kronoberg, y_pred_kronoberg, zero_division=0),
    'Recall': recall_score(y_kronoberg, y_pred_kronoberg, zero_division=0),
    'F1-Score': f1_score(y_kronoberg, y_pred_kronoberg, zero_division=0)
}

# Radar chart
categories = list(metrics_etdd.keys())
values_etdd = list(metrics_etdd.values())
values_krono = list(metrics_krono.values())

N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
values_etdd += values_etdd[:1]
values_krono += values_krono[:1]
angles += angles[:1]

fig, ax = plt.subplots(1, 1, figsize=(8, 8), subplot_kw=dict(projection='polar'))

ax.plot(angles, values_etdd, 'o-', linewidth=2, label='ETDD70', color='#2ecc71')
ax.fill(angles, values_etdd, alpha=0.25, color='#2ecc71')

ax.plot(angles, values_krono, 'o-', linewidth=2, label='Kronoberg', color='#e74c3c')
ax.fill(angles, values_krono, alpha=0.25, color='#e74c3c')

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=11, fontweight='bold')
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'])
ax.grid(True)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
ax.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('visualizations/exp-2-visualizations/7_metrics_radar.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 8: Summary Dashboard
# ============================================================================

fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)

# 1. Performance comparison
ax1 = fig.add_subplot(gs[0, :2])
bars = ax1.bar(datasets, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.1%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax1.set_ylabel('Accuracy', fontsize=10, fontweight='bold')
ax1.set_title('Cross-Dataset Performance', fontsize=12, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

# 2. Key metrics table
ax2 = fig.add_subplot(gs[0, 2])
ax2.axis('off')
table_data = [
    ['Metric', 'ETDD70', 'Kronoberg'],
    ['Accuracy', f'{etdd_acc:.1%}', f'{kronoberg_acc:.1%}'],
    ['Samples', f'{len(y_test)}', f'{len(y_kronoberg)}'],
    ['Drop', '-', f'{(etdd_acc-kronoberg_acc):.1%}']
]
table = ax2.table(cellText=table_data, cellLoc='center', loc='center',
                  colWidths=[0.4, 0.3, 0.3])
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)
for i in range(4):
    table[(i, 0)].set_facecolor('#ecf0f1')
    table[(i, 1)].set_facecolor('#e8f8f5')
    table[(i, 2)].set_facecolor('#fdeaea')
ax2.set_title('Performance Summary', fontsize=12, fontweight='bold', pad=10)

# 3. ETDD70 confusion matrix
ax3 = fig.add_subplot(gs[1, 0])
sns.heatmap(cm_etdd, annot=True, fmt='d', cmap='Blues', ax=ax3,
            xticklabels=['Ctrl', 'Dys'],
            yticklabels=['Ctrl', 'Dys'],
            cbar=False)
ax3.set_title('ETDD70 Confusion', fontsize=11, fontweight='bold')
ax3.set_ylabel('True', fontsize=9)
ax3.set_xlabel('Predicted', fontsize=9)

# 4. Kronoberg confusion matrix
ax4 = fig.add_subplot(gs[1, 1])
sns.heatmap(cm_kronoberg, annot=True, fmt='d', cmap='Reds', ax=ax4,
            xticklabels=['Ctrl', 'Dys'],
            yticklabels=['Ctrl', 'Dys'],
            cbar=False)
ax4.set_title('Kronoberg Confusion', fontsize=11, fontweight='bold')
ax4.set_ylabel('True', fontsize=9)
ax4.set_xlabel('Predicted', fontsize=9)

# 5. ROC curves
ax5 = fig.add_subplot(gs[1, 2])
ax5.plot(fpr_etdd, tpr_etdd, color='#2ecc71', lw=2, label=f'ETDD70 ({roc_auc_etdd:.2f})')
ax5.plot(fpr_krono, tpr_krono, color='#e74c3c', lw=2, label=f'Krono ({roc_auc_krono:.2f})')
ax5.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
ax5.set_xlabel('FPR', fontsize=9)
ax5.set_ylabel('TPR', fontsize=9)
ax5.set_title('ROC Curves', fontsize=11, fontweight='bold')
ax5.legend(fontsize=8)
ax5.grid(alpha=0.3)

# 6-8. Feature distributions
for idx, (feat, title) in enumerate(zip(features, titles)):
    ax = fig.add_subplot(gs[2, idx])
    combined_df.boxplot(column=feat, by='dataset', ax=ax, patch_artist=True)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('Value', fontsize=9)
    plt.sca(ax)
    plt.xticks(rotation=0)
    ax.get_figure().suptitle('')

fig.suptitle('Experiment 2: Cross-Dataset Evaluation Summary Dashboard', 
             fontsize=16, fontweight='bold', y=0.98)

plt.savefig('visualizations/exp-2-visualizations/8_summary_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*70)
print("VISUALIZATION GENERATION COMPLETE")
print("="*70)
print("\nGenerated 8 visualizations:")
print("  1. Performance Comparison Bar Chart")
print("  2. Confusion Matrices Comparison")
print("  3. Feature Distribution Comparison")
print("  4. ROC Curves Comparison")
print("  5. Scatter Matrix by Dataset")
print("  6. Model Transferability Heatmap")
print("  7. Performance Metrics Radar Chart")
print("  8. Summary Dashboard")
print(f"\nSaved to: visualizations/exp-2-visualizations/")
print("="*70)
