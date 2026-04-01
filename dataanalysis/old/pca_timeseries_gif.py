# Time-Evolving PCA — Multiple visualisation approaches
# Produces five outputs showing how the averaged PCA biplot
# (HTC_avg + OUTLET_TEMP_avg + acid shot features) evolves over time:
#
#   1. Small multiples (facet grid) — static PNG
#   2. Loading trajectory plot — static PNG
#   3. Heatmap of loadings over time — static PNG
#   4. Interactive HTML slider (plotly)
#   GIF. Animated biplot (kept from original)

import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go

# ── Project setup ────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / 'src'))

import alumina_optimisation.data_structs as dstruct

# ── Constants ────────────────────────────────────────────────────────────
ACID_NUMERIC_COLS = [
    'dol', 'shot_volume_kl', 'acid_mixing_time_h', 'shot_duration_h',
    'start_strength_t_per_kl', 'finish_strength_t_per_kl',
    'mean_acid_shot_temp_c', 'max_acid_temp_c',
    'scale_removed_t', 'scaling_rate_t_per_d',
]

FEATURE_COLS = ACID_NUMERIC_COLS + ['HTC_avg', 'OUTLET_TEMP_avg']

COLOURS = {'A': 'red', 'B': 'blue', 'C': 'green', 'D': 'magenta'}

OUT_DIR = _PROJECT_ROOT / 'data' / 'processed'

MIN_ROWS = 10


# ═════════════════════════════════════════════════════════════════════════
# DATA PREPARATION
# ═════════════════════════════════════════════════════════════════════════

def build_averaged_dataset():
    """Build the V3 averaged dataset, keeping shot_start_time for windowing."""
    acid_df = dstruct.ACID_SHOT_DF.copy()
    acid_df['shot_start_time'] = pd.to_datetime(acid_df['shot_start_time'])
    acid_df['Train'] = acid_df['shot'].str[0].str.upper()
    acid_df.loc[~acid_df['Train'].isin(['A', 'B', 'C', 'D']), 'Train'] = 'Other'
    acid_sorted = acid_df.sort_values('shot_start_time')

    frames = []
    for train in ('A', 'B', 'C', 'D'):
        tdf = dstruct.get_train_df(train)
        tdf['Time'] = pd.to_datetime(tdf['Time'])
        htc_cols = [c for c in tdf.columns if c.startswith('HTC_')]
        temp_cols = [c for c in tdf.columns if c.startswith('OUTLET_TEMP_')]

        heater_avg = pd.DataFrame({
            'Time': tdf['Time'],
            'HTC_avg': tdf[htc_cols].mean(axis=1),
            'OUTLET_TEMP_avg': tdf[temp_cols].mean(axis=1),
        }).sort_values('Time')

        acid_train = acid_sorted[acid_sorted['Train'] == train].copy()
        if acid_train.empty:
            continue

        m = pd.merge_asof(
            acid_train[['shot_start_time', 'Train'] + ACID_NUMERIC_COLS],
            heater_avg,
            left_on='shot_start_time', right_on='Time',
            direction='nearest',
        )
        m = m.drop(columns=['Time'], errors='ignore')
        frames.append(m)

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.dropna(subset=['HTC_avg'])
    return merged


def sign_correct(components, reference_components):
    """Flip PC signs if they point opposite to the reference."""
    corrected = components.copy()
    for i in range(min(2, len(components))):
        if np.dot(components[i], reference_components[i]) < 0:
            corrected[i] *= -1
    return corrected


def compute_monthly_pca(merged):
    """Run PCA per qualifying month. Returns list of result dicts."""
    feature_data = merged[FEATURE_COLS].fillna(merged[FEATURE_COLS].median())
    train_labels = merged['Train'].values

    # Reference PCA (full dataset)
    ref_scaler = StandardScaler()
    X_full = ref_scaler.fit_transform(feature_data)
    ref_model = PCA()
    ref_scores = ref_model.fit_transform(X_full)
    ref_components = ref_model.components_

    # Global axis limits (15% padding)
    pad = 0.15
    r1 = ref_scores[:, 0].max() - ref_scores[:, 0].min()
    r2 = ref_scores[:, 1].max() - ref_scores[:, 1].min()
    xlim = (ref_scores[:, 0].min() - pad * r1, ref_scores[:, 0].max() + pad * r1)
    ylim = (ref_scores[:, 1].min() - pad * r2, ref_scores[:, 1].max() + pad * r2)

    merged['_month'] = merged['shot_start_time'].dt.to_period('M')
    months = sorted(merged['_month'].unique())

    results = []
    for month in months:
        mask = merged['_month'] == month
        n = mask.sum()
        if n < MIN_ROWS:
            continue

        X_m = feature_data.loc[mask].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_m)
        model = PCA()
        model.fit_transform(X_scaled)

        corrected = sign_correct(model.components_, ref_components)
        # Always project onto first 2 PCs for consistent shape
        scores = X_scaled @ corrected[:2].T

        results.append({
            'month': month,
            'label': month.strftime('%b %Y'),
            'n_rows': n,
            'scores': scores,
            'components': corrected,
            'loadings_2d': corrected[:2].T,  # (n_features, 2)
            'explained_var': model.explained_variance_ratio_,
            'train_labels': train_labels[mask],
        })

    return results, xlim, ylim, ref_model


# ═════════════════════════════════════════════════════════════════════════
# 1. SMALL MULTIPLES (FACET GRID)
# ═════════════════════════════════════════════════════════════════════════

def plot_small_multiples(results, xlim, ylim):
    """One mini-biplot per quarter."""
    from collections import OrderedDict
    quarters = OrderedDict()
    for r in results:
        q = r['month'].to_timestamp().to_period('Q')
        quarters.setdefault(str(q), []).append(r)

    n_panels = len(quarters)
    ncols = 4
    nrows = max(1, (n_panels + ncols - 1) // ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows),
                             squeeze=False)

    for idx, (q_label, q_results) in enumerate(quarters.items()):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        all_scores = np.vstack([r['scores'] for r in q_results])
        all_labels = np.concatenate([r['train_labels'] for r in q_results])
        avg_loadings = np.mean([r['loadings_2d'] for r in q_results], axis=0)
        avg_ev = np.mean([r['explained_var'][:2] for r in q_results], axis=0)
        total_n = sum(r['n_rows'] for r in q_results)

        for train in ('A', 'B', 'C', 'D'):
            m = all_labels == train
            if m.sum() == 0:
                continue
            ax.scatter(all_scores[m, 0], all_scores[m, 1],
                       alpha=0.2, s=15, color=COLOURS[train], label=f'{train}')

        # Loading arrows
        axis_range = max(xlim[1] - xlim[0], ylim[1] - ylim[0])
        load_max = max(np.abs(avg_loadings).max(), 1e-9)
        sf = axis_range * 0.30 / load_max
        for i, col_name in enumerate(FEATURE_COLS):
            ax.arrow(0, 0, avg_loadings[i, 0] * sf, avg_loadings[i, 1] * sf,
                     color='grey', alpha=0.6, head_width=0.04, linewidth=0.8)
            ax.text(avg_loadings[i, 0] * sf * 1.15, avg_loadings[i, 1] * sf * 1.15,
                    col_name, color='k', fontsize=5, fontweight='bold',
                    ha='center', va='center')

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(f'{q_label}  (n={total_n})', fontsize=9, fontweight='bold')
        ax.set_xlabel(f'PC1 ({avg_ev[0]:.0%})', fontsize=7, fontweight='bold')
        ax.set_ylabel(f'PC2 ({avg_ev[1]:.0%})', fontsize=7, fontweight='bold')
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.2)

    for idx in range(len(quarters), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, [f'Train {l}' for l in labels],
               loc='lower center', ncol=4, fontsize=9, framealpha=0.9,
               title='Train', title_fontproperties={'weight': 'bold'})
    fig.suptitle('PCA Small Multiples \u2014 Quarterly Evolution',
                 fontsize=14, fontweight='bold', y=1.01)
    fig.tight_layout(rect=[0, 0.04, 1, 1])

    path = OUT_DIR / 'pca_small_multiples.png'
    fig.savefig(str(path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [1] Small multiples saved: {path}")


# ═════════════════════════════════════════════════════════════════════════
# 2. LOADING TRAJECTORY PLOT
# ═════════════════════════════════════════════════════════════════════════

def plot_loading_trajectories(results):
    """Show how each variable's loading moves through PC1-PC2 space over time."""
    n_features = len(FEATURE_COLS)
    months_labels = [r['label'] for r in results]
    n_months = len(results)
    loadings_over_time = np.array([r['loadings_2d'] for r in results])

    cmap = plt.cm.viridis
    time_colors = [cmap(i / max(1, n_months - 1)) for i in range(n_months)]

    fig, ax = plt.subplots(figsize=(12, 9))

    for feat_idx in range(n_features):
        xs = loadings_over_time[:, feat_idx, 0]
        ys = loadings_over_time[:, feat_idx, 1]

        for t in range(n_months - 1):
            ax.plot(xs[t:t+2], ys[t:t+2], color=time_colors[t],
                    alpha=0.6, linewidth=1.5)

        ax.scatter(xs[0], ys[0], color=time_colors[0], s=30,
                   marker='o', zorder=5, edgecolors='k', linewidth=0.3)
        ax.scatter(xs[-1], ys[-1], color=time_colors[-1], s=50,
                   marker='^', zorder=5, edgecolors='k', linewidth=0.3)

        ax.text(xs[-1] * 1.05, ys[-1] * 1.05, FEATURE_COLS[feat_idx],
                fontsize=7, fontweight='bold', ha='left', va='center')

    ax.axhline(0, color='grey', linewidth=0.5, alpha=0.5)
    ax.axvline(0, color='grey', linewidth=0.5, alpha=0.5)
    ax.set_xlabel('PC1 Loading', fontweight='bold', fontsize=11)
    ax.set_ylabel('PC2 Loading', fontweight='bold', fontsize=11)
    ax.set_title('Loading Trajectories Over Time\n'
                 f'({months_labels[0]} \u2192 {months_labels[-1]})',
                 fontweight='bold', fontsize=13)
    ax.grid(alpha=0.2)

    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(0, n_months - 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.03)
    cbar.set_ticks([0, n_months - 1])
    cbar.set_ticklabels([months_labels[0], months_labels[-1]])
    cbar.set_label('Time', fontweight='bold')

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='grey', markerfacecolor='grey',
               markersize=6, linestyle='None', label='Start'),
        Line2D([0], [0], marker='^', color='grey', markerfacecolor='grey',
               markersize=8, linestyle='None', label='End'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9,
              framealpha=0.9)

    fig.tight_layout()
    path = OUT_DIR / 'pca_loading_trajectories.png'
    fig.savefig(str(path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [2] Loading trajectories saved: {path}")


# ═════════════════════════════════════════════════════════════════════════
# 3. HEATMAP OF LOADINGS OVER TIME
# ═════════════════════════════════════════════════════════════════════════

def plot_loadings_heatmap(results):
    """Months on y-axis, variables on x-axis, color = loading magnitude."""
    import seaborn as sns

    months_labels = [r['label'] for r in results]
    n_months = len(results)

    pc1_data = np.array([r['loadings_2d'][:, 0] for r in results])
    pc2_data = np.array([r['loadings_2d'][:, 1] for r in results])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, max(6, n_months * 0.22)),
                                    sharey=True)

    short_names = [c.replace('_t_per_kl', '/kl')
                    .replace('_t_per_d', '/d')
                    .replace('mean_acid_shot_', 'mean_')
                    .replace('max_acid_', 'max_')
                    for c in FEATURE_COLS]

    sns.heatmap(pc1_data, ax=ax1, cmap='RdBu_r', center=0,
                xticklabels=short_names, yticklabels=months_labels,
                linewidths=0.3, cbar_kws={'label': 'Loading', 'shrink': 0.8})
    ax1.set_title('PC1 Loadings Over Time', fontweight='bold', fontsize=12)
    ax1.tick_params(axis='x', rotation=45, labelsize=7)
    ax1.tick_params(axis='y', labelsize=6)

    sns.heatmap(pc2_data, ax=ax2, cmap='RdBu_r', center=0,
                xticklabels=short_names, yticklabels=months_labels,
                linewidths=0.3, cbar_kws={'label': 'Loading', 'shrink': 0.8})
    ax2.set_title('PC2 Loadings Over Time', fontweight='bold', fontsize=12)
    ax2.tick_params(axis='x', rotation=45, labelsize=7)
    ax2.tick_params(axis='y', labelsize=6)

    fig.suptitle('Loading Stability Heatmap', fontweight='bold', fontsize=14, y=1.01)
    fig.tight_layout()

    path = OUT_DIR / 'pca_loadings_heatmap.png'
    fig.savefig(str(path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [3] Loadings heatmap saved: {path}")


# ═════════════════════════════════════════════════════════════════════════
# 4. INTERACTIVE HTML SLIDER (PLOTLY)
# ═════════════════════════════════════════════════════════════════════════

def plot_interactive_slider(results, xlim, ylim):
    """Interactive HTML with a time slider to scrub through months."""
    fig = go.Figure()

    frames_list = []
    slider_steps = []

    for idx, r in enumerate(results):
        scatter_traces = []
        arrow_traces = []

        for train in ('A', 'B', 'C', 'D'):
            mask = r['train_labels'] == train
            if mask.sum() == 0:
                continue
            scatter_traces.append(go.Scatter(
                x=r['scores'][mask, 0], y=r['scores'][mask, 1],
                mode='markers',
                marker=dict(color=COLOURS[train], size=7, opacity=0.3),
                name=f'Train {train}',
                legendgroup=train,
                showlegend=(idx == 0),
            ))

        loadings = r['loadings_2d']
        axis_range = max(xlim[1] - xlim[0], ylim[1] - ylim[0])
        load_max = max(np.abs(loadings).max(), 1e-9)
        sf = axis_range * 0.35 / load_max

        for i, col in enumerate(FEATURE_COLS):
            lx, ly = loadings[i, 0] * sf, loadings[i, 1] * sf
            arrow_traces.append(go.Scatter(
                x=[0, lx], y=[0, ly],
                mode='lines+text',
                line=dict(color='grey', width=2),
                text=['', col],
                textposition='top center',
                textfont=dict(size=9, color='black'),
                showlegend=False,
                hoverinfo='text',
                hovertext=f'{col}<br>PC1: {loadings[i,0]:.3f}<br>PC2: {loadings[i,1]:.3f}',
            ))

        all_traces = scatter_traces + arrow_traces
        frames_list.append(go.Frame(
            data=all_traces,
            name=r['label'],
            layout=go.Layout(
                title=dict(text=f"PCA \u2014 {r['label']}  (n={r['n_rows']}, "
                           f"PC1={r['explained_var'][0]:.1%}, "
                           f"PC2={r['explained_var'][1]:.1%})")
            ),
        ))

        slider_steps.append(dict(
            args=[[r['label']], dict(frame=dict(duration=0, redraw=True),
                                     mode='immediate')],
            label=r['label'],
            method='animate',
        ))

    # Initial state = first frame
    for trace in frames_list[0].data:
        fig.add_trace(trace)

    fig.frames = frames_list

    ev0 = results[0]['explained_var']
    fig.update_layout(
        title=dict(text=f"PCA \u2014 {results[0]['label']}  (n={results[0]['n_rows']}, "
                        f"PC1={ev0[0]:.1%}, PC2={ev0[1]:.1%})",
                   font=dict(size=16)),
        xaxis=dict(title='PC1', range=list(xlim)),
        yaxis=dict(title='PC2', range=list(ylim)),
        width=900, height=700,
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix='Month: ', font=dict(size=14)),
            pad=dict(t=50),
            steps=slider_steps,
        )],
        updatemenus=[dict(
            type='buttons', showactive=False,
            x=0.05, y=-0.05, xanchor='left', yanchor='top',
            buttons=[
                dict(label='\u25b6 Play',
                     method='animate',
                     args=[None, dict(frame=dict(duration=800, redraw=True),
                                      fromcurrent=True)]),
                dict(label='\u23f8 Pause',
                     method='animate',
                     args=[[None], dict(frame=dict(duration=0, redraw=True),
                                        mode='immediate')]),
            ],
        )],
    )

    path = OUT_DIR / 'pca_interactive.html'
    fig.write_html(str(path), include_plotlyjs='cdn')
    print(f"  [4] Interactive HTML saved: {path}")


# ═════════════════════════════════════════════════════════════════════════
# GIF (kept from original)
# ═════════════════════════════════════════════════════════════════════════

def render_gif_frame(scores, components, explained_var, train_labels,
                     month_label, n_rows, xlim, ylim):
    """Render a single biplot frame matching V3 style, return as PIL Image."""
    fig, ax = plt.subplots(figsize=(10, 7))

    for train in ('A', 'B', 'C', 'D'):
        mask = train_labels == train
        if mask.sum() == 0:
            continue
        ax.scatter(scores[mask, 0], scores[mask, 1],
                   label=f'Train {train}', alpha=0.2, s=40,
                   color=COLOURS[train])

    loadings = components[:2].T
    axis_range = max(xlim[1] - xlim[0], ylim[1] - ylim[0])
    load_max = max(np.abs(loadings).max(), 1e-9)
    sf = axis_range * 0.35 / load_max

    for i, col in enumerate(FEATURE_COLS):
        ax.arrow(0, 0, loadings[i, 0] * sf, loadings[i, 1] * sf,
                 color='grey', alpha=0.7, head_width=0.07)
        ax.text(loadings[i, 0] * sf * 1.15, loadings[i, 1] * sf * 1.15,
                col, color='k', fontsize=9, fontweight='bold',
                ha='center', va='center')

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(f'PC1 ({explained_var[0]:.1%})', fontweight='bold')
    ax.set_ylabel(f'PC2 ({explained_var[1]:.1%})', fontweight='bold')
    ax.set_title(f'PCA \u2014 {month_label}  (n={n_rows})', fontweight='bold')
    ax.legend(title='Train', title_fontproperties={'weight': 'bold'},
              fontsize=10, framealpha=0.9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def generate_gif(results, xlim, ylim):
    """Generate animated GIF from monthly PCA results."""
    images = []
    for r in results:
        img = render_gif_frame(
            r['scores'], r['components'], r['explained_var'],
            r['train_labels'], r['label'], r['n_rows'], xlim, ylim,
        )
        images.append(img)

    if not images:
        return

    path = OUT_DIR / 'pca_timeseries.gif'
    images[0].save(str(path), save_all=True, append_images=images[1:],
                   duration=800, loop=0)
    print(f"  [GIF] Animated biplot saved: {path}  ({len(images)} frames)")


# ═════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════

def main():
    print("Loading data ...")
    merged = build_averaged_dataset()
    print(f"Total rows: {len(merged)}, features: {len(FEATURE_COLS)}")

    print("Computing monthly PCA ...")
    results, xlim, ylim, ref_model = compute_monthly_pca(merged)
    print(f"Qualifying months: {len(results)}\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating visualisations ...")
    plot_small_multiples(results, xlim, ylim)
    plot_loading_trajectories(results)
    plot_loadings_heatmap(results)
    plot_interactive_slider(results, xlim, ylim)
    generate_gif(results, xlim, ylim)

    print("\nDone!")


if __name__ == '__main__':
    main()
