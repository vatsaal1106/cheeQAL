
# Unified PCA: Acid Shot + Outlet Temperatures + HTC



import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def twoDbiplot(score, coeff, labels=None):
    '''
    PLot a 2D biplot of the dimensionally reduced data, with scores and
    loading arrows.

    Parameters
    ----------
    score : numpy array like.
        dimensionally reduced data.
    coeff : numpy array like. NxN array where N is the number of original variables
        Components
    labels : array like of string, optional
        Variable names. The default is None.

    Returns
    -------
    fig : Matplotlib figure object
        Figure of the biplot.

    '''
    #Get x and y data
    xs = score[:,0]
    ys = score[:,1]
    #Number of original variables
    n = coeff.shape[0]
    #Scaling factors for x and y
    scalex = 1.0/(xs.max() - xs.min())
    scaley = 1.0/(ys.max() - ys.min())
    #Plot the scaled scores
    fig,ax = plt.subplots()
    ax.scatter(xs * scalex,ys * scaley, c = 'y')
    #Plot the loading arrows
    for i in range(n):
        ax.arrow(0, 0, coeff[i,0], coeff[i,1],color = 'r',alpha = 0.5)
        if labels is None:
            ax.text(coeff[i,0]* 1.15, coeff[i,1] * 1.15, "Var"+str(i+1),
                    color = 'g', ha = 'center', va = 'center')
        else:
            ax.text(coeff[i,0]* 1.15, coeff[i,1] * 1.15, labels[i],
                    color = 'g', ha = 'center', va = 'center')
    #Clean up the plot
    ax.set_xlim(-1,1)
    ax.set_ylim(-1,1)
    ax.set_xlabel(f"PC{1}")
    ax.set_ylabel(f"PC{2}")
    ax.grid()
    return fig


# ============================================================================
# PCA ANALYSIS FUNCTIONS
# ============================================================================

def correlation_analysis(data):
    """
    Generate correlation analysis plots and statistics.
    
    Parameters
    ----------
    data : pd.DataFrame
        Dataframe with numeric columns to correlate
        
    Returns
    -------
    pd.DataFrame : Correlation matrix
    """
    # Heatmap only (pairplots omitted \u2013 infeasible for 30+ columns)\n    fig, ax = plt.subplots(figsize=(10, 8))\n    sns.heatmap(data.corr(), annot=False, cmap='coolwarm', center=0, ax=ax,\n                linewidths=0.3, xticklabels=True, yticklabels=True)\n    ax.set_title('HTC Correlation Heatmap')\n    ax.tick_params(axis='both', labelsize=7)\n    plt.tight_layout()\n    plt.show()
    
    # Print correlation matrix
    corr_matrix = data.corr()
    print(f"Correlation matrix:\n{corr_matrix}\n")
    
    return corr_matrix


def pca_sklearn(data, n_components=None):
    """
    Perform PCA analysis using scikit-learn.
    
    Parameters
    ----------
    data : pd.DataFrame
        Numeric dataframe to analyze
    n_components : int, optional
        Number of components to keep. If None, keeps all.
        
    Returns
    -------
    dict : Dictionary containing PCA model, scores, and analysis results
    """
    # Standardize
    data_standardized = StandardScaler().fit_transform(data)
    
    # Fit PCA
    model = PCA(n_components=n_components)
    model.fit(data_standardized)
    
    # Get scores (transformed data)
    scores = model.transform(data_standardized)
    
    print(f"Explained variance ratio: {model.explained_variance_ratio_}\n")
    print(f"Cumulative explained variance: {np.cumsum(model.explained_variance_ratio_)}\n")
    
    # Scree plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(np.arange(len(model.explained_variance_ratio_)), model.explained_variance_ratio_)
    ax.set_xlabel('PC')
    ax.set_ylabel('Explained variance ratio')
    n_pcs_shown = min(2, len(model.explained_variance_ratio_))
    var_explained = model.explained_variance_ratio_[:n_pcs_shown].sum()
    ax.set_title(f'{var_explained:.0%} variance explained by first {n_pcs_shown} PCs')
    plt.tight_layout()
    plt.show()
    
    # 2D Biplot
    fig = twoDbiplot(scores, np.transpose(model.components_), labels=data.columns)
    plt.tight_layout()
    plt.show()
    
    return {
        'model': model,
        'scores': scores,
        'data_standardized': data_standardized,
        'explained_variance_ratio': model.explained_variance_ratio_,
        'components': model.components_
    }


def optimal_clusters_elbow(scores, max_clusters=15, n_pcs=2):
    """
    Determine optimal number of clusters using elbow method.
    
    Parameters
    ----------
    scores : np.ndarray
        PCA scores (dimensionally reduced data)
    max_clusters : int
        Maximum number of clusters to test
    n_pcs : int
        Number of principal components to use
        
    Returns
    -------
    tuple : (wcss array, figure)
    """
    wcss = []
    for i in range(1, max_clusters):
        kmeans = KMeans(n_clusters=i, random_state=42)
        kmeans.fit(scores[:, :n_pcs])
        wcss.append(kmeans.inertia_)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, max_clusters), wcss, 'bo-')
    ax.set(title='Elbow Method', xlabel='Number of clusters', ylabel='WCSS')
    plt.tight_layout()
    plt.show()
    
    return wcss, fig


def cluster_pca_data(scores, n_clusters, n_pcs=2, model=None):
    """
    Perform K-means clustering on PCA-reduced data and visualize.
    
    Parameters
    ----------
    scores : np.ndarray
        PCA scores (dimensionally reduced data)
    n_clusters : int
        Number of clusters to create
    n_pcs : int
        Number of principal components to use
    model : PCA, optional
        Fitted PCA model for labeling axes
        
    Returns
    -------
    tuple : (kmeans model, cluster assignments)
    """
    # Fit K-means
    kmeans_model = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans_model.fit_predict(scores[:, :n_pcs])
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.scatterplot(x=scores[:, 0], y=scores[:, 1], ax=ax, hue=clusters, 
                   palette='deep', s=100, alpha=0.7)
    
    # Plot cluster centers
    centers = kmeans_model.cluster_centers_
    ax.scatter(centers[:, 0], centers[:, 1], marker='X', s=300, c='red', 
              edgecolors='black', linewidth=2, label='Centroids')
    
    ax.legend(ncol=4, bbox_to_anchor=(0.85, -0.1))
    
    # Labels
    pc1_label = f'PC 1'
    pc2_label = f'PC 2'
    if model is not None:
        pc1_label += f', {model.explained_variance_ratio_[0]:.0%}'
        pc2_label += f', {model.explained_variance_ratio_[1]:.0%}'
    
    ax.set_xlabel(pc1_label)
    ax.set_ylabel(pc2_label)
    ax.set_title(f'K-Means Clustering (k={n_clusters})')
    plt.tight_layout()
    plt.show()
    
    print(f"Cluster assignments: {np.bincount(clusters)}")
    
    return kmeans_model, clusters


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    import sys
    from pathlib import Path as _Path

    _PROJECT_ROOT = _Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_PROJECT_ROOT / 'src'))

    import alumina_optimisation.data_structs as dstruct

    # Acid shot numeric columns to include in PCA
    ACID_NUMERIC_COLS = [
        'dol', 'shot_volume_kl', 'acid_mixing_time_h', 'shot_duration_h',
        'start_strength_t_per_kl', 'finish_strength_t_per_kl',
        'mean_acid_shot_temp_c', 'max_acid_temp_c',
        'scale_removed_t', 'scaling_rate_t_per_d',
    ]

    colours = {'A': 'red', 'B': 'blue', 'C': 'green', 'D': 'magenta', 'Other': 'grey'}

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    heater_df = dstruct.HEATER_DF.copy()
    heater_df['Time'] = pd.to_datetime(heater_df['Time'])

    acid_df = dstruct.ACID_SHOT_DF.copy()
    acid_df['shot_start_time'] = pd.to_datetime(acid_df['shot_start_time'])

    # Derive train label from first character of shot code
    acid_df['Train'] = acid_df['shot'].str[0].str.upper()
    acid_df.loc[~acid_df['Train'].isin(['A', 'B', 'C', 'D']), 'Train'] = 'Other'

    htc_cols = [c for c in heater_df.columns if c.startswith('HTC_')]
    temp_cols = [c for c in heater_df.columns if c.startswith('OUTLET_TEMP_')]

    print(f"Heater data : {len(heater_df)} rows, "
          f"{len(htc_cols)} HTC + {len(temp_cols)} OUTLET_TEMP columns")
    print(f"Acid shots  : {len(acid_df)} events, "
          f"{len(ACID_NUMERIC_COLS)} numeric features\n")

    # ------------------------------------------------------------------
    # Merge acid shots → nearest heater record (within 2 h)
    # ------------------------------------------------------------------
    acid_sorted = acid_df.sort_values('shot_start_time')
    heater_sorted = heater_df.sort_values('Time')

    merged = pd.merge_asof(
        acid_sorted, heater_sorted,
        left_on='shot_start_time', right_on='Time',
        direction='nearest',
        tolerance=pd.Timedelta('2h'),
    )
    print(f"Merged rows : {len(merged)} "
          f"(dropped {len(acid_df) - len(merged)} outside tolerance)\n")

    train_labels_all = merged['Train'].reset_index(drop=True)

    # Build numeric feature matrix — acid + HTC + outlet temp
    feature_cols = ACID_NUMERIC_COLS + htc_cols + temp_cols
    pca_data_all = merged[feature_cols].copy()
    pca_data_all = pca_data_all.dropna(axis=1, how='all')
    pca_data_all = pca_data_all.fillna(pca_data_all.median())
    # Drop any remaining columns that are entirely NaN after median fill
    pca_data_all = pca_data_all.dropna(axis=1)

    print(f"VERSION 1 feature matrix: {pca_data_all.shape[0]} rows x "
          f"{pca_data_all.shape[1]} columns\n")

    # Suppress plots for V1/V2 — only V3 graphs will display
    _orig_show = plt.show
    plt.show = lambda *a, **kw: None

    # ==================================================================
    # VERSION 1: ALL DATA (ungrouped — full column names)
    # ==================================================================
    print("=" * 80)
    print("VERSION 1: ALL DATA — ACID SHOT + OUTLET TEMP + HTC")
    print("=" * 80 + "\n")

    # Correlation heatmap
    print("Correlation heatmap:")
    corr1 = correlation_analysis(pca_data_all)

    # PCA
    print("\nPCA (sklearn):")
    pca1 = pca_sklearn(pca_data_all)

    # Biplot coloured by train
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    for train in ('A', 'B', 'C', 'D', 'Other'):
        mask = train_labels_all == train
        if mask.sum() == 0:
            continue
        ax1.scatter(pca1['scores'][mask, 0], pca1['scores'][mask, 1],
                    label=f'Train {train}', alpha=0.6, s=30,
                    color=colours[train])

    # Loading arrows
    loadings1 = pca1['components'][:2].T
    score_scale = max(np.abs(pca1['scores'][:, :2]).max(), 1)
    load_scale = max(np.abs(loadings1).max(), 1e-9)
    sf = score_scale / load_scale * 0.6
    for i, col in enumerate(pca_data_all.columns):
        ax1.arrow(0, 0, loadings1[i, 0] * sf, loadings1[i, 1] * sf,
                  color='grey', alpha=0.5, head_width=0.05)
        ax1.text(loadings1[i, 0] * sf * 1.12, loadings1[i, 1] * sf * 1.12,
                 col, color='k', fontsize=6, ha='center', va='center')

    ev = pca1['explained_variance_ratio']
    ax1.set_xlabel(f'PC1 ({ev[0]:.1%})')
    ax1.set_ylabel(f'PC2 ({ev[1]:.1%})')
    ax1.set_title('PCA — All Data (Acid Shot + Outlet Temp + HTC)')
    ax1.legend()
    ax1.grid(alpha=0.3)
    fig1.tight_layout()

    # Top loadings
    load_df1 = pd.DataFrame(loadings1, index=pca_data_all.columns,
                            columns=['PC1', 'PC2'])
    load_df1['PC1_abs'] = load_df1['PC1'].abs()
    load_df1['PC2_abs'] = load_df1['PC2'].abs()
    print("\nTop 10 variables driving PC1:")
    print(load_df1.sort_values('PC1_abs', ascending=False)[['PC1']].head(10).to_string())
    print("\nTop 10 variables driving PC2:")
    print(load_df1.sort_values('PC2_abs', ascending=False)[['PC2']].head(10).to_string())

    # Elbow + K-Means
    print("\nElbow method:")
    optimal_clusters_elbow(pca1['scores'], max_clusters=10)
    print("\nK-Means (k=4):")
    cluster_pca_data(pca1['scores'], n_clusters=4, model=pca1['model'])

    # ==================================================================
    # VERSION 2: GROUPED BY TRAIN (stripped suffixes, stacked)
    # ==================================================================
    print("\n" + "=" * 80)
    print("VERSION 2: GROUPED BY TRAIN — ACID SHOT + OUTLET TEMP + HTC")
    print("=" * 80 + "\n")

    grouped_frames = []
    for train in ('A', 'B', 'C', 'D'):
        # Train-specific heater data (HTC + OUTLET_TEMP)
        tdf = dstruct.get_train_df(train)
        tdf['Time'] = pd.to_datetime(tdf['Time'])
        keep = [c for c in tdf.columns if c.startswith('HTC_') or c.startswith('OUTLET_TEMP_')]
        heater_train = tdf[['Time'] + keep].copy()
        # Strip train suffix from column names (e.g. HTC_11A → HTC_11)
        heater_train.columns = ['Time'] + [c.rstrip(train) for c in keep]
        heater_train = heater_train.sort_values('Time')

        # Acid shots for this train
        acid_train = acid_sorted[acid_sorted['Train'] == train].copy()
        if acid_train.empty:
            continue

        # Merge
        m = pd.merge_asof(
            acid_train[['shot_start_time'] + ACID_NUMERIC_COLS],
            heater_train,
            left_on='shot_start_time', right_on='Time',
            direction='nearest',
            tolerance=pd.Timedelta('2h'),
        )
        m = m.drop(columns=['shot_start_time', 'Time'], errors='ignore')
        m['Train'] = train
        grouped_frames.append(m)

    pca2_full = pd.concat(grouped_frames, ignore_index=True)
    train_labels_grouped = pca2_full.pop('Train')
    pca_data_grouped = pca2_full.dropna(axis=1, how='all').fillna(pca2_full.median()).dropna(axis=1)

    print(f"VERSION 2 feature matrix: {pca_data_grouped.shape[0]} rows x "
          f"{pca_data_grouped.shape[1]} columns\n")

    # Correlation heatmap
    print("Correlation heatmap (grouped):")
    corr2 = correlation_analysis(pca_data_grouped)

    # PCA
    print("\nPCA (sklearn, grouped):")
    pca2 = pca_sklearn(pca_data_grouped)

    # Biplot coloured by train
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    for train in ('A', 'B', 'C', 'D'):
        mask = train_labels_grouped == train
        if mask.sum() == 0:
            continue
        ax2.scatter(pca2['scores'][mask, 0], pca2['scores'][mask, 1],
                    label=f'Train {train}', alpha=0.6, s=30,
                    color=colours[train])

    # Loading arrows
    loadings2 = pca2['components'][:2].T
    score_scale2 = max(np.abs(pca2['scores'][:, :2]).max(), 1)
    load_scale2 = max(np.abs(loadings2).max(), 1e-9)
    sf2 = score_scale2 / load_scale2 * 0.6
    for i, col in enumerate(pca_data_grouped.columns):
        ax2.arrow(0, 0, loadings2[i, 0] * sf2, loadings2[i, 1] * sf2,
                  color='grey', alpha=0.5, head_width=0.05)
        ax2.text(loadings2[i, 0] * sf2 * 1.12, loadings2[i, 1] * sf2 * 1.12,
                 col, color='k', fontsize=7, ha='center', va='center')

    ev2 = pca2['explained_variance_ratio']
    ax2.set_xlabel(f'PC1 ({ev2[0]:.1%})')
    ax2.set_ylabel(f'PC2 ({ev2[1]:.1%})')
    ax2.set_title('PCA — Grouped by Train (Acid Shot + Outlet Temp + HTC)')
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig2.tight_layout()

    # Top loadings
    load_df2 = pd.DataFrame(loadings2, index=pca_data_grouped.columns,
                            columns=['PC1', 'PC2'])
    load_df2['PC1_abs'] = load_df2['PC1'].abs()
    load_df2['PC2_abs'] = load_df2['PC2'].abs()
    print("\nTop 10 variables driving PC1 (grouped):")
    print(load_df2.sort_values('PC1_abs', ascending=False)[['PC1']].head(10).to_string())
    print("\nTop 10 variables driving PC2 (grouped):")
    print(load_df2.sort_values('PC2_abs', ascending=False)[['PC2']].head(10).to_string())

    # Elbow + K-Means
    print("\nElbow method (grouped):")
    optimal_clusters_elbow(pca2['scores'], max_clusters=10)
    print("\nK-Means (k=4, grouped):")
    cluster_pca_data(pca2['scores'], n_clusters=4, model=pca2['model'])

    # Restore plt.show and discard all V1/V2 figures
    plt.show = _orig_show
    plt.close('all')

    # ==================================================================
    # VERSION 3: AVERAGED — HTC_avg + OUTLET_TEMP_avg per train
    # ==================================================================
    print("\n" + "=" * 80)
    print("VERSION 3: AVERAGED — HTC_avg + OUTLET_TEMP_avg PER TRAIN")
    print("=" * 80 + "\n")

    avg_frames = []
    for train in ('A', 'B', 'C', 'D'):
        tdf = dstruct.get_train_df(train)
        tdf['Time'] = pd.to_datetime(tdf['Time'])
        htc_t = [c for c in tdf.columns if c.startswith('HTC_')]
        temp_t = [c for c in tdf.columns if c.startswith('OUTLET_TEMP_')]

        # Compute row-wise averages across all heaters in this train
        heater_avg = pd.DataFrame({
            'Time': tdf['Time'],
            'HTC_avg': tdf[htc_t].mean(axis=1),
            'OUTLET_TEMP_avg': tdf[temp_t].mean(axis=1),
        }).sort_values('Time')

        # Acid shots for this train
        acid_train = acid_sorted[acid_sorted['Train'] == train].copy()
        if acid_train.empty:
            continue

        m = pd.merge_asof(
            acid_train[['shot_start_time'] + ACID_NUMERIC_COLS],
            heater_avg,
            left_on='shot_start_time', right_on='Time',
            direction='nearest',
            tolerance=pd.Timedelta('2h'),
        )
        m = m.drop(columns=['shot_start_time', 'Time'], errors='ignore')
        m['Train'] = train
        avg_frames.append(m)

    pca3_full = pd.concat(avg_frames, ignore_index=True)
    train_labels_avg = pca3_full.pop('Train')
    pca_data_avg = pca3_full.dropna(axis=1, how='all').fillna(pca3_full.median()).dropna(axis=1)

    # Remove outliers: drop rows where any standardised value > 5 SD
    _z = (pca_data_avg - pca_data_avg.mean()) / pca_data_avg.std()
    _outlier_mask = (_z.abs() > 5).any(axis=1)
    n_outliers = _outlier_mask.sum()
    pca_data_avg = pca_data_avg[~_outlier_mask].reset_index(drop=True)
    train_labels_avg = train_labels_avg[~_outlier_mask].reset_index(drop=True)

    print(f"VERSION 3 feature matrix: {pca_data_avg.shape[0]} rows x "
          f"{pca_data_avg.shape[1]} columns  ({n_outliers} outliers removed)")
    print(f"Columns: {list(pca_data_avg.columns)}\n")

    # Correlation heatmap
    print("Correlation heatmap (averaged):")
    corr3 = correlation_analysis(pca_data_avg)

    # PCA
    print("\nPCA (sklearn, averaged):")
    pca3 = pca_sklearn(pca_data_avg)
    plt.close()  # close generic biplot from pca_sklearn; keep scree

    # Biplot coloured by train
    fig3, ax3 = plt.subplots(figsize=(10, 7))
    for train in ('A', 'B', 'C', 'D'):
        mask = train_labels_avg == train
        if mask.sum() == 0:
            continue
        ax3.scatter(pca3['scores'][mask, 0], pca3['scores'][mask, 1],
                    label=f'Train {train}', alpha=0.2, s=40,
                    color=colours[train])

    # Loading arrows
    loadings3 = pca3['components'][:2].T
    score_scale3 = max(np.abs(pca3['scores'][:, :2]).max(), 1)
    load_scale3 = max(np.abs(loadings3).max(), 1e-9)
    sf3 = score_scale3 / load_scale3 * 0.6
    for i, col in enumerate(pca_data_avg.columns):
        ax3.arrow(0, 0, loadings3[i, 0] * sf3, loadings3[i, 1] * sf3,
                  color='grey', alpha=0.7, head_width=0.07)
        ax3.text(loadings3[i, 0] * sf3 * 1.15, loadings3[i, 1] * sf3 * 1.15,
                 col, color='k', fontsize=9, fontweight='bold',
                 ha='center', va='center')

    ev3 = pca3['explained_variance_ratio']
    ax3.set_xlabel(f'PC1 ({ev3[0]:.1%})', fontweight='bold')
    ax3.set_ylabel(f'PC2 ({ev3[1]:.1%})', fontweight='bold')
    ax3.set_title('PCA — Averaged (HTC_avg + OUTLET_TEMP_avg + Acid Shot)',
                  fontweight='bold')
    ax3.legend(title='Train', title_fontproperties={'weight': 'bold'},
               fontsize=10, framealpha=0.9)
    ax3.grid(alpha=0.3)
    fig3.tight_layout()

    # Top loadings
    load_df3 = pd.DataFrame(loadings3, index=pca_data_avg.columns,
                            columns=['PC1', 'PC2'])
    load_df3['PC1_abs'] = load_df3['PC1'].abs()
    load_df3['PC2_abs'] = load_df3['PC2'].abs()
    print("\nVariable loadings (averaged):")
    print(load_df3.sort_values('PC1_abs', ascending=False)[['PC1', 'PC2']].to_string())

    # Elbow + K-Means
    print("\nElbow method (averaged):")
    optimal_clusters_elbow(pca3['scores'], max_clusters=10)
    plt.close()  # suppress elbow plot
    print("\nK-Means (k=4, averaged):")
    cluster_pca_data(pca3['scores'], n_clusters=4, model=pca3['model'])
    plt.close()  # suppress K-means plot

    plt.show()
