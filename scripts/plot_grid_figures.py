#!/usr/bin/env python3
"""
Regenerate the three grid-facing audit figures from the released derived table.

Produces three figures:
1. Same-horizon CP95 reduction relative to fixed setpoint with city dispersion
2. Temporal trajectories split by controller (4 subplots)
3. Stress-amplification scatter (log-log)

All figures use colorblind-safe palettes and explicit metric definitions.
"""

import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Colorblind-safe palette (Okabe-Ito inspired)
MODE_COLORS = {
    'reference': '#CC3311',  # Red
    'pmv': '#0173B2',        # Blue
    'pv': '#DE8F05',         # Orange
    'lightgbm': '#029E73'    # Green
}

MODE_LABELS = {
    'reference': 'Reference',
    'pmv': 'PMV',
    'pv': 'PINN-VAE',
    'lightgbm': 'LightGBM'
}

MODE_MARKERS = {
    'reference': 'o',
    'pmv': 's',
    'pv': '^',
    'lightgbm': 'D'
}

CITY_COLORS = {
    'Miami': '#D55E00',
    'BuenosAires': '#F0E442',
    'LosAngeles': '#CC79A7',
    'Brussels': '#56B4E9',
    'Stockholm': '#009E73'
}

CITY_ABBREV = {
    'Miami': 'MIA',
    'BuenosAires': 'BA',
    'LosAngeles': 'LA',
    'Brussels': 'BRU',
    'Stockholm': 'STO'
}


def ensure_phi_column(df: pd.DataFrame) -> pd.DataFrame:
    """Provide the legacy Phi_corrected column expected by older figure code."""
    if 'Phi_corrected' in df.columns:
        return df
    if 'Phi_stress' in df.columns:
        df = df.copy()
        df['Phi_corrected'] = df['Phi_stress']
        return df
    return df


def plot_figure1_demand_savings(df: pd.DataFrame, output_path: Path):
    """
    Figure 1: Same-horizon CP95 reduction relative to fixed setpoint.

    Shows average ΔCP95_same across TSV strategies with gray tick marks for
    individual cities. The secondary y-axis is a demand-charge-equivalent
    scale for interpretation, not a city-specific tariff bill estimate.
    """
    fig, ax1 = plt.subplots(figsize=(14, 7))
    rng = np.random.default_rng(42)

    # Compute delta for each city/period/mode
    delta_data = []
    for (city, period), group in df.groupby(['city', 'scenario_period']):
        ref_cp95 = group[group['mode'] == 'reference']['CP95_per_10k_m2'].values
        if len(ref_cp95) == 0:
            continue
        ref_cp95 = ref_cp95[0]

        for mode in ['pmv', 'pv', 'lightgbm']:
            mode_cp95 = group[group['mode'] == mode]['CP95_per_10k_m2'].values
            if len(mode_cp95) > 0:
                delta = ref_cp95 - mode_cp95[0]
                delta_data.append({
                    'city': city,
                    'scenario_period': period,
                    'mode': mode,
                    'delta_CP95_per_10k_m2': delta,
                })

    delta_df = pd.DataFrame(delta_data)

    periods = ['Historical', 'Midterm', 'Longterm']
    modes = ['pmv', 'pv', 'lightgbm']

    x = np.arange(len(periods))
    width = 0.25

    # Plot bars (mean across cities)
    for i, mode in enumerate(modes):
        mode_data = delta_df[delta_df['mode'] == mode].groupby('scenario_period')['delta_CP95_per_10k_m2'].mean()
        values = [mode_data.get(p, 0) for p in periods]
        ax1.bar(x + i * width, values, width, label=MODE_LABELS[mode],
               color=MODE_COLORS[mode], alpha=0.8, edgecolor='black', linewidth=0.5)

        # Rain cloud: individual city points
        for j, period in enumerate(periods):
            city_values = delta_df[(delta_df['mode'] == mode) & (delta_df['scenario_period'] == period)]['delta_CP95_per_10k_m2'].values
            jitter = rng.normal(0, width*0.08, len(city_values))
            x_pos = x[j] + i * width + jitter
            ax1.scatter(x_pos, city_values, color='gray', alpha=0.5, s=30, marker='|', linewidths=2, zorder=10)

    # Primary axis labels
    ax1.set_xlabel('Time Horizon', fontsize=13, fontweight='bold')
    ax1.set_ylabel(r'$\Delta\mathrm{CP95}_{\mathrm{same}}$ (kW per 10,000 m²)',
                   fontsize=12, fontweight='bold')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(['Historical\n(2001-2020)', 'Mid-century\n(2041-2060)', 'Late-century\n(2081-2100)'], fontsize=11)

    # Secondary axis: demand-charge-equivalent scale ($/10k m²/month)
    ax2 = ax1.twinx()
    demand_charge_rate = 30.0  # $/kW/month
    y1_min, y1_max = ax1.get_ylim()
    ax2.set_ylim(y1_min * demand_charge_rate, y1_max * demand_charge_rate)
    ax2.set_ylabel('Demand-charge-equivalent scale ($/10,000 m²·month; illustrative)\n[Assumes $30/kW/month]',
                  fontsize=12, fontweight='bold', color='darkred')
    ax2.tick_params(axis='y', labelcolor='darkred')

    ax1.set_title('Same-Horizon CP95 Reduction Relative to Fixed Setpoint\n' +
                'CP95 = 95th percentile of 15-min HVAC-electric demand during 14:00–21:00, Jun–Sep\n' +
                r'$\Delta\mathrm{CP95}_{\mathrm{same}}=\mathrm{CP95}_{\mathrm{Fixed},h}'
                r'-\mathrm{CP95}_{\mathrm{strategy},h}$. Positive bars = lower CP95',
                fontsize=12, fontweight='bold', pad=15)

    ax1.legend(loc='upper left', fontsize=11, framealpha=0.95)
    ax1.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
    ax1.grid(axis='y', alpha=0.25, linestyle=':')

    ax1.text(0.98, 0.97, 'Gray ticks = individual cities',
           transform=ax1.transAxes, fontsize=9, va='top', ha='right',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'✓ Saved: {output_path}')


def plot_figure2_trajectories(df: pd.DataFrame, output_path: Path):
    """
    Figure 2: Temporal trajectories split by TSV strategy.

    Shows how peak amplification evolves for each thermal-sensation predictor.
    Four subplots (one per strategy) with cities as colored lines.
    """
    fig, axes_grid = plt.subplots(2, 2, figsize=(7.35, 7.25), sharex=True, sharey=True)
    axes = axes_grid.ravel()

    modes = ['reference', 'pmv', 'pv', 'lightgbm']
    period_order = ['Historical', 'Midterm', 'Longterm']
    period_x = {'Historical': 0, 'Midterm': 1, 'Longterm': 2}

    for idx, mode in enumerate(modes):
        ax = axes[idx]

        for city in df['city'].unique():
            subset = df[(df['city'] == city) & (df['mode'] == mode)].copy()
            if len(subset) == 0:
                continue

            subset['period_rank'] = subset['scenario_period'].map({p: i for i, p in enumerate(period_order)})
            subset = subset.sort_values('period_rank')

            x_vals = [period_x[p] for p in subset['scenario_period']]
            y_vals = subset['Peak_amplification_pct'].values

            # Every strategy is normalized to its own Historical CP95.
            alphas = [0.25 if p == 'Historical' else 0.72 for p in subset['scenario_period']]
            marker_sizes = [4 if p == 'Historical' else 7 for p in subset['scenario_period']]

            # Plot line
            for i in range(len(x_vals)-1):
                ax.plot([x_vals[i], x_vals[i+1]], [y_vals[i], y_vals[i+1]],
                       color=CITY_COLORS[city],
                       alpha=alphas[i+1],
                       linewidth=2.5,
                       solid_capstyle='round')

            # Plot markers
            for i, (x, y, alpha, size) in enumerate(zip(x_vals, y_vals, alphas, marker_sizes)):
                ax.scatter([x], [y], color=CITY_COLORS[city], alpha=alpha,
                          s=size**2, edgecolors='black', linewidths=0.3)

        # Styling
        ax.set_title(MODE_LABELS[mode], fontsize=10.5, fontweight='bold',
                    color=MODE_COLORS[mode], pad=10)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['Historical\n2001--20', 'Mid-century\n2041--60',
                            'Late-century\n2081--2100'], fontsize=8.2)
        ax.tick_params(axis='y', labelsize=8.2)
        ax.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.4)
        ax.grid(alpha=0.2, linestyle=':')
        # The shared range must include the Buenos Aires Mid/Late values
        # (up to approximately +100%); the previous -25..40 range clipped them.
        ax.set_ylim(-25, 110)

    # Shared labels and one uncluttered legend for the full 2x2 layout.
    axes[0].set_ylabel("Change from strategy's\nHistorical CP95 (%)",
                       fontsize=9.2, fontweight='bold')
    axes[2].set_ylabel("Change from strategy's\nHistorical CP95 (%)",
                       fontsize=9.2, fontweight='bold')
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=CITY_COLORS[city], lw=2.5, alpha=0.85,
               label=city.replace('BuenosAires', 'Buenos Aires')
                         .replace('LosAngeles', 'Los Angeles'))
        for city in df['city'].unique()
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=3, fontsize=8.0,
               framealpha=0.95, bbox_to_anchor=(0.5, 0.915))

    # Title
    fig.suptitle('Temporal trajectories of coincident-peak change by TSV strategy\n'
                 "Baseline: each strategy's own Historical CP95; "
                 'Historical points equal 0% by construction',
                 fontsize=9.5, fontweight='bold', y=0.985)

    plt.tight_layout(rect=[0, 0.015, 1, 0.84])
    plt.savefig(output_path, dpi=450, bbox_inches='tight', pad_inches=0.04)
    print(f'✓ Saved: {output_path}')


def plot_figure3_scatter(df: pd.DataFrame, output_path: Path):
    """
    Figure 3: Stress-amplification scatter (log-log).

    Shows relationship between Φ stress index and peak amplification ratio.
    Includes Mid-century (hollow) and Late-century (filled) markers with city labels.
    """
    df = ensure_phi_column(df)
    # Use Mid-century + Late-century data
    non_hist = df[df['scenario_period'].isin(['Midterm', 'Longterm'])].copy()

    # Compute A_peak
    non_hist['A_peak'] = 1 + (non_hist['Peak_amplification_pct'] / 100)

    # Remove invalid
    plot_data = non_hist[(non_hist['A_peak'] > 0) & (non_hist['Phi_corrected'] > 0)].copy()

    fig, ax = plt.subplots(figsize=(11, 7.5))

    # Plot points by controller and period
    for mode in ['reference', 'pmv', 'pv', 'lightgbm']:
        for period in ['Midterm', 'Longterm']:
            mode_data = plot_data[(plot_data['mode'] == mode) & (plot_data['scenario_period'] == period)]
            if len(mode_data) == 0:
                continue

            # Hollow markers for Mid-century, filled for Late-century
            if period == 'Midterm':
                facecolors = 'none'
                edgecolors = MODE_COLORS[mode]
                label = None
            else:
                facecolors = MODE_COLORS[mode]
                edgecolors = 'black'
                label = MODE_LABELS[mode]

            ax.scatter(
                mode_data['Phi_corrected'],
                mode_data['A_peak'],
                s=120,
                color=facecolors,
                marker=MODE_MARKERS[mode],
                alpha=0.75,
                edgecolors=edgecolors,
                linewidths=1.5,
                label=label,
                zorder=3
            )

            # Add city labels with jitter to avoid overlap
            for _, row in mode_data.iterrows():
                city_label = CITY_ABBREV[row['city']]

                # Jitter based on city and period to reduce overlap
                x_jitter = 2 if period == 'Midterm' else 4
                y_jitter = 2 if row['city'] in ['Miami', 'Brussels'] else -2

                ax.annotate(city_label,
                           xy=(row['Phi_corrected'], row['A_peak']),
                           xytext=(x_jitter, y_jitter),
                           textcoords='offset points',
                           fontsize=6.5,
                           alpha=0.65,
                           weight='bold')

    # Fit log-log regression
    x_all = plot_data['Phi_corrected'].values
    y_all = plot_data['A_peak'].values

    valid_mask = (x_all > 0) & (y_all > 0)
    x_valid = x_all[valid_mask]
    y_valid = y_all[valid_mask]

    if len(x_valid) > 5:
        log_x = np.log10(x_valid)
        log_y = np.log10(y_valid)

        coeffs = np.polyfit(log_x, log_y, 1)
        slope, intercept = coeffs

        # R²
        y_pred_log = slope * log_x + intercept
        ss_res = np.sum((log_y - y_pred_log)**2)
        ss_tot = np.sum((log_y - np.mean(log_y))**2)
        r_squared = 1 - (ss_res / ss_tot)

        # Plot fitted line
        x_fit = np.logspace(np.log10(x_valid.min()), np.log10(x_valid.max()), 100)
        y_fit = 10**(slope * np.log10(x_fit) + intercept)
        ax.plot(x_fit, y_fit, 'k--', linewidth=2, alpha=0.5, zorder=2,
               label=f'Power fit: A ∝ Φ^{slope:.3f}\nR² = {r_squared:.3f}')

        print(f'  Slope: {slope:.3f}, R²: {r_squared:.3f}')
        if abs(slope) < 0.1 and r_squared < 0.3:
            print('  → Weak dependence; city fixed-effects dominate')

    # Reference line at A=1
    ax.axhline(1.0, color='gray', linestyle=':', linewidth=1.5, alpha=0.6, zorder=1)

    # Log-log scale
    ax.set_xscale('log')
    ax.set_yscale('log')

    # Labels
    ax.set_xlabel('Φ Stress Index (dimensionless)\n' +
                 'Φ = (H × T) / (F × S); H = p99(T_peak-block) − p99(T_hist-peak-block)',
                 fontsize=11, fontweight='bold')
    ax.text(0.02, 0.23, 'A = 1 (no amplification)',
           transform=ax.transAxes, ha='left', va='bottom', fontsize=9,
           color='gray', style='italic',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.82, edgecolor='none'))

    ax.set_ylabel(r'Peak Amplification Ratio $A = \mathrm{CP95}_{horizon} / \mathrm{CP95}_{Historical}$',
                 fontsize=11, fontweight='bold')
    ax.set_title('Grid Stress vs Peak Amplification (Mid-century + Late-century)\n' +
                'CP95 = 95th percentile of 15-min HVAC-electric demand during 14:00–21:00, Jun–Sep\n' +
                'Hollow markers = Mid-century (2041-2060); Filled markers = Late-century (2081-2100)',
                fontsize=11.5, fontweight='bold', pad=15)

    ax.legend(loc='upper left', fontsize=9.5, framealpha=0.95, ncol=2)
    ax.grid(alpha=0.3, which='both', linestyle=':')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'✓ Saved: {output_path}')


def main():
    """Generate all three grid figures."""
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Regenerate the three grid audit figures.")
    parser.add_argument(
        "--input",
        type=Path,
        default=repository / "data" / "five_city" / "grid_aggregation_metrics_corrected.csv",
        help="60-row grid table",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository / "build" / "grid_figures",
        help="output directory",
    )
    args = parser.parse_args()

    print("="*80)
    print("GENERATING FINAL GRID FIGURES")
    print("="*80)

    # Load corrected data
    data_path = args.input.resolve()
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}")
        raise FileNotFoundError(
            "The released 60-row input table is missing. Restore the repository "
            "contents or pass its location with --input."
        )

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} scenarios from {data_path}")

    # Create output directory
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate figures
    print("\nGenerating Figure 1 (Same-horizon CP95 reduction)...")
    plot_figure1_demand_savings(df, output_dir / "figure1_demand_savings.png")

    print("\nGenerating Figure 2 (Temporal Trajectories)...")
    plot_figure2_trajectories(df, output_dir / "figure2_trajectories.png")

    print("\nGenerating Figure 3 (Stress-Amplification Scatter)...")
    plot_figure3_scatter(df, output_dir / "figure3_scatter.png")

    print("\n" + "="*80)
    print("COMPLETE: All figures generated")
    print("="*80)
    print(f"Output directory: {output_dir.absolute()}")


if __name__ == "__main__":
    main()
