"""
Experiment 3: Adult Analysis Visualizations
==========================================
Generate comprehensive visualizations for multi-age framework analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import os
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create output directory
os.makedirs('visualizations/exp-3-visualizations', exist_ok=True)

print("="*70)
print("EXPERIMENT 3: VISUALIZATION GENERATION")
print("="*70)

# Load preprocessed results
combined_df = pd.read_csv('experiment3_results.csv')
print(f"Loaded {len(combined_df)} subjects\n")

features = ['fix_duration', 'saccade_length', 'regression_count']

# ============================================================================
# VISUALIZATION 1: PCA Scatter Plot by Age Group
# ============================================================================

print("Generating visualizations...")

fig, ax = plt.subplots(1, 1, figsize=(12, 8))

age_groups = combined_df['age_group'].unique()
colors = {'Child (9-10y)': '#3498db', 'Child (7-8y)': '#2ecc71', 'Adult (18+)': '#e74c3c'}
markers = {'Child (9-10y)': 'o', 'Child (7-8y)': 's', 'Adult (18+)': '^'}

for age_group in age_groups:
    mask = combined_df['age_group'] == age_group
    ax.scatter(combined_df.loc[mask, 'pca_1'], 
               combined_df.loc[mask, 'pca_2'],
               c=colors[age_group], 
               marker=markers[age_group],
               s=80, 
               alpha=0.6, 
               edgecolors='black',
               linewidth=0.5,
               label=age_group)

# Add centroids
for age_group in age_groups:
    mask = combined_df['age_group'] == age_group
    centroid_x = combined_df.loc[mask, 'pca_1'].mean()
    centroid_y = combined_df.loc[mask, 'pca_2'].mean()
    ax.scatter(centroid_x, centroid_y, 
               c=colors[age_group], 
               marker='*', 
               s=500, 
               edgecolors='black', 
               linewidth=2,
               zorder=10)

ax.set_xlabel('PC1 (43.39% variance)', fontsize=12, fontweight='bold')
ax.set_ylabel('PC2 (30.23% variance)', fontsize=12, fontweight='bold')
ax.set_title('PCA: Age Group Separation in Eye-Movement Feature Space', 
             fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='best', fontsize=11, framealpha=0.9)
ax.grid(alpha=0.3)
ax.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.5)

plt.tight_layout()
plt.savefig('visualizations/exp-3-visualizations/1_pca_age_separation.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 2: Feature Distributions by Age Group
# ============================================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

titles = ['Fixation Duration (ms)', 'Saccade Length (degrees)', 'Regression Count']

for idx, (feat, title) in enumerate(zip(features, titles)):
    # Violin plot
    parts = axes[idx].violinplot(
        [combined_df[combined_df['age_group'] == ag][feat].values for ag in age_groups],
        positions=range(len(age_groups)),
        showmeans=True,
        showmedians=True
    )
    
    # Color the violins
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(list(colors.values())[i])
        pc.set_alpha(0.6)
    
    axes[idx].set_xticks(range(len(age_groups)))
    axes[idx].set_xticklabels(age_groups, rotation=15, ha='right')
    axes[idx].set_title(title, fontsize=12, fontweight='bold')
    axes[idx].set_ylabel('Value', fontsize=11, fontweight='bold')
    axes[idx].grid(axis='y', alpha=0.3)

plt.suptitle('Feature Distribution Comparison Across Age Groups', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/exp-3-visualizations/2_feature_distributions.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 3: PCA Loadings (Biplot)
# ============================================================================

# Recreate PCA for loadings
X = combined_df[features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(1, 1, figsize=(10, 8))

# Scatter plot
for age_group in age_groups:
    mask = combined_df['age_group'] == age_group
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=colors[age_group], 
               marker=markers[age_group],
               s=50, 
               alpha=0.4, 
               label=age_group)

# Add loading vectors
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
for i, feature in enumerate(features):
    ax.arrow(0, 0, loadings[i, 0]*3, loadings[i, 1]*3,
             head_width=0.15, head_length=0.15, fc='red', ec='red', linewidth=2)
    ax.text(loadings[i, 0]*3.5, loadings[i, 1]*3.5, feature,
            fontsize=11, fontweight='bold', color='darkred',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

ax.set_xlabel('PC1 (43.39% variance)', fontsize=12, fontweight='bold')
ax.set_ylabel('PC2 (30.23% variance)', fontsize=12, fontweight='bold')
ax.set_title('PCA Biplot: Feature Loadings and Age Group Distribution', 
             fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='best', fontsize=10, framealpha=0.9)
ax.grid(alpha=0.3)
ax.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.5)

plt.tight_layout()
plt.savefig('visualizations/exp-3-visualizations/3_pca_biplot.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 4: Cluster Visualization
# ============================================================================

fig, ax = plt.subplots(1, 1, figsize=(12, 8))

# Color by cluster
unique_clusters = sorted(combined_df['cluster'].unique())
cluster_colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))

for i, cluster_id in enumerate(unique_clusters):
    mask = combined_df['cluster'] == cluster_id
    if cluster_id == -1:
        # Noise points
        ax.scatter(combined_df.loc[mask, 'pca_1'], 
                   combined_df.loc[mask, 'pca_2'],
                   c='gray', 
                   marker='x', 
                   s=100, 
                   alpha=0.5,
                   label='Noise')
    else:
        ax.scatter(combined_df.loc[mask, 'pca_1'], 
                   combined_df.loc[mask, 'pca_2'],
                   c=[cluster_colors[i]], 
                   marker='o', 
                   s=80, 
                   alpha=0.6,
                   edgecolors='black',
                   linewidth=0.5,
                   label=f'Cluster {cluster_id}')

ax.set_xlabel('PC1 (43.39% variance)', fontsize=12, fontweight='bold')
ax.set_ylabel('PC2 (30.23% variance)', fontsize=12, fontweight='bold')
ax.set_title('DBSCAN Clustering Results (eps=0.5, min_samples=5)', 
             fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='best', fontsize=11, framealpha=0.9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/exp-3-visualizations/4_cluster_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 5: Feature Correlation Heatmap by Age Group
# ============================================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for idx, age_group in enumerate(age_groups):
    mask = combined_df['age_group'] == age_group
    corr = combined_df.loc[mask, features].corr()
    
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', 
                ax=axes[idx], vmin=-1, vmax=1, center=0,
                cbar_kws={'label': 'Correlation'},
                linewidths=1, linecolor='black')
    
    axes[idx].set_title(f'{age_group}\nFeature Correlations', 
                        fontsize=11, fontweight='bold')
    axes[idx].set_xticklabels(axes[idx].get_xticklabels(), rotation=45, ha='right')

plt.suptitle('Feature Correlation Patterns Across Age Groups', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/exp-3-visualizations/5_correlation_heatmaps.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 6: Box Plot Comparison
# ============================================================================

fig, axes = plt.subplots(3, 1, figsize=(12, 12))

for idx, (feat, title) in enumerate(zip(features, titles)):
    bp = axes[idx].boxplot(
        [combined_df[combined_df['age_group'] == ag][feat].values for ag in age_groups],
        labels=age_groups,
        patch_artist=True,
        notch=True
    )
    
    # Color boxes
    for patch, color in zip(bp['boxes'], colors.values()):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    axes[idx].set_ylabel('Value', fontsize=11, fontweight='bold')
    axes[idx].set_title(title, fontsize=12, fontweight='bold')
    axes[idx].grid(axis='y', alpha=0.3)

plt.suptitle('Feature Distribution Box Plots by Age Group', 
             fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('visualizations/exp-3-visualizations/6_boxplot_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 7: Age Group Centroid Distances
# ============================================================================

from scipy.spatial.distance import euclidean

# Calculate pairwise distances
age_group_list = list(age_groups)
n_groups = len(age_group_list)
distance_matrix = np.zeros((n_groups, n_groups))

for i in range(n_groups):
    for j in range(n_groups):
        mask_i = combined_df['age_group'] == age_group_list[i]
        mask_j = combined_df['age_group'] == age_group_list[j]
        
        centroid_i = combined_df.loc[mask_i, ['pca_1', 'pca_2']].mean().values
        centroid_j = combined_df.loc[mask_j, ['pca_1', 'pca_2']].mean().values
        
        distance_matrix[i, j] = euclidean(centroid_i, centroid_j)

fig, ax = plt.subplots(1, 1, figsize=(10, 8))

sns.heatmap(distance_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
            ax=ax, xticklabels=age_group_list, yticklabels=age_group_list,
            cbar_kws={'label': 'Euclidean Distance'},
            linewidths=2, linecolor='black')

ax.set_title('Centroid Distance Matrix (PCA Space)\nHigher = More Distinct Age Groups', 
             fontsize=14, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig('visualizations/exp-3-visualizations/7_centroid_distances.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# VISUALIZATION 8: Summary Dashboard
# ============================================================================

fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

# 1. PCA scatter (main plot)
ax1 = fig.add_subplot(gs[0:2, 0:2])
for age_group in age_groups:
    mask = combined_df['age_group'] == age_group
    ax1.scatter(combined_df.loc[mask, 'pca_1'], 
                combined_df.loc[mask, 'pca_2'],
                c=colors[age_group], 
                marker=markers[age_group],
                s=60, 
                alpha=0.5, 
                label=age_group)
# Add centroids
for age_group in age_groups:
    mask = combined_df['age_group'] == age_group
    centroid_x = combined_df.loc[mask, 'pca_1'].mean()
    centroid_y = combined_df.loc[mask, 'pca_2'].mean()
    ax1.scatter(centroid_x, centroid_y, 
                c=colors[age_group], 
                marker='*', 
                s=400, 
                edgecolors='black', 
                linewidth=2)
ax1.set_xlabel('PC1 (43.39%)', fontsize=10, fontweight='bold')
ax1.set_ylabel('PC2 (30.23%)', fontsize=10, fontweight='bold')
ax1.set_title('Age Group Separation (PCA)', fontsize=12, fontweight='bold')
ax1.legend(loc='best', fontsize=9)
ax1.grid(alpha=0.3)

# 2. Sample sizes
ax2 = fig.add_subplot(gs[0, 2])
counts = [len(combined_df[combined_df['age_group'] == ag]) for ag in age_groups]
bars = ax2.bar(range(len(age_groups)), counts, color=list(colors.values()), alpha=0.7, edgecolor='black')
ax2.set_xticks(range(len(age_groups)))
ax2.set_xticklabels([ag.split()[0] for ag in age_groups], fontsize=9)
ax2.set_ylabel('Count', fontsize=9, fontweight='bold')
ax2.set_title('Sample Sizes', fontsize=11, fontweight='bold')
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}', ha='center', va='bottom', fontsize=9)
ax2.grid(axis='y', alpha=0.3)

# 3. Variance explained
ax3 = fig.add_subplot(gs[1, 2])
variance = [43.39, 30.23, 26.39]  # PC1, PC2, PC3(residual)
ax3.bar(['PC1', 'PC2', 'Residual'], variance, color=['#3498db', '#2ecc71', '#95a5a6'], 
        alpha=0.7, edgecolor='black')
ax3.set_ylabel('Variance (%)', fontsize=9, fontweight='bold')
ax3.set_title('PCA Variance', fontsize=11, fontweight='bold')
ax3.grid(axis='y', alpha=0.3)
for i, v in enumerate(variance):
    ax3.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontsize=9)

# 4-6. Feature distributions
for idx, (feat, title) in enumerate(zip(features, titles)):
    ax = fig.add_subplot(gs[2, idx])
    for age_group in age_groups:
        mask = combined_df['age_group'] == age_group
        ax.hist(combined_df.loc[mask, feat], bins=15, alpha=0.5, 
                label=age_group.split()[0], color=colors[age_group])
    ax.set_xlabel(title.split('(')[0].strip(), fontsize=9, fontweight='bold')
    ax.set_ylabel('Count', fontsize=9)
    ax.set_title(title, fontsize=10, fontweight='bold')
    if idx == 2:
        ax.legend(fontsize=8, loc='best')
    ax.grid(axis='y', alpha=0.3)

fig.suptitle('Experiment 3: Multi-Age Framework Analysis Dashboard', 
             fontsize=16, fontweight='bold', y=0.98)

plt.savefig('visualizations/exp-3-visualizations/8_summary_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*70)
print("VISUALIZATION GENERATION COMPLETE")
print("="*70)
print("\nGenerated 8 visualizations:")
print("  1. PCA Age Group Separation")
print("  2. Feature Distributions by Age")
print("  3. PCA Biplot with Feature Loadings")
print("  4. DBSCAN Cluster Analysis")
print("  5. Correlation Heatmaps by Age Group")
print("  6. Box Plot Comparison")
print("  7. Centroid Distance Matrix")
print("  8. Summary Dashboard")
print(f"\nSaved to: visualizations/exp-3-visualizations/")
print("="*70)
