"""Generate the report figures from results/*.csv."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)

OUR_PUBLIC = 0.95158
OUR_PRIVATE = 0.94860
PUBLIC_TOP50 = 0.95821
HONEST_CEILING = 0.9523

plt.rcParams.update({'figure.dpi': 140, 'savefig.dpi': 140, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '--'})
C = {'our': '#c0392b', 'ref': '#2c3e50', 'pub': '#2874a6', 'priv': '#d35400', 'grey': '#95a5a6'}


def load_results():
    pub = pd.read_csv(os.path.join(RES, 'public_leaderboard.csv'))
    priv = pd.read_csv(os.path.join(RES, 'private_leaderboard.csv'))
    buckets = pd.read_csv(os.path.join(RES, 'leaderboard_buckets.csv'))
    summary = json.load(open(os.path.join(RES, 'summary.json'), encoding='utf-8'))
    return pub, priv, buckets, summary


def fig_public_distribution(pub, summary):
    """Rank vs score: the public top is a plateau, not a smooth tail."""
    s = pub.public.dropna().sort_values(ascending=False).values
    rank = np.arange(1, len(s) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(rank, s, color=C['pub'], lw=1.4, label='public score by rank')
    ax.scatter([summary['public_rank']], [summary['public_score']], color=C['our'], s=70, zorder=5,
               label=f"ours rank {summary['public_rank']} ({summary['public_score']:.5f})")
    ax.axhline(PUBLIC_TOP50, color=C['ref'], ls='--', lw=1.2, label=f'top-50 {PUBLIC_TOP50:.5f}')
    ax.axhline(HONEST_CEILING, color=C['grey'], ls=':', lw=1.5, label=f'honest ceiling ~{HONEST_CEILING:.4f}')
    ax.axvspan(100, 200, color=C['ref'], alpha=0.08)
    ax.text(140, 0.9735, 'plateau\n0.95799', ha='center', fontsize=8, color=C['ref'])
    ax.set_xscale('log')
    ax.set_xlim(1, len(s))
    ax.set_ylim(0.94, 0.975)
    ax.set_xlabel('public rank (log)')
    ax.set_ylabel('public ROC-AUC')
    ax.set_title(f"Public leaderboard: {summary['teams_public']:,} teams, a plateau above the honest ceiling")
    ax.legend(loc='lower left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig1_public_distribution.png'))
    plt.close(fig)


def fig_public_vs_private(pub, priv):
    m = pub.merge(priv, on='teamId', how='inner')
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    m = m[(m.public > 0.93) & (m.private > 0.92)]
    ax.scatter(m.public, m.private, s=8, alpha=0.30, color=C['pub'], edgecolor='none', label='teams')
    lim = [0.93, 0.975]
    ax.plot(lim, lim, color=C['grey'], lw=1, ls='--', label='y = x')
    ax.scatter([OUR_PUBLIC], [OUR_PRIVATE], s=90, color=C['our'], zorder=5,
               label=f'ours ({OUR_PUBLIC:.5f} / {OUR_PRIVATE:.5f})')
    top = m.nsmallest(50, 'public_rank')
    ax.scatter(top.public, top.private, s=14, color=C['ref'], zorder=4, label='public top-50')
    ax.set_xlim(0.93, 0.975)
    ax.set_ylim(0.92, 0.955)
    ax.set_xlabel('public ROC-AUC')
    ax.set_ylabel('private ROC-AUC')
    ax.set_title('Public vs private: the public top collapses')
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig2_public_vs_private.png'))
    plt.close(fig)


def fig_drop_by_bucket(buckets):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(buckets))
    bars = ax.bar(x, buckets.drop_mean, color=C['priv'], alpha=0.85, width=0.65)
    for b, n, d in zip(bars, buckets.teams, buckets.drop_mean):
        ax.text(b.get_x() + b.get_width() / 2, d + 0.0002, f'{d:+.4f}\n(n={n})',
                ha='center', va='bottom', fontsize=8)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(buckets.public_rank_bucket, rotation=0, fontsize=9)
    ax.set_xlabel('public rank bucket')
    ax.set_ylabel('mean public - private')
    ax.set_title('Public-to-private drop by public rank (bigger at the top)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig3_drop_by_public_rank.png'))
    plt.close(fig)


def fig_model_auc():
    df = pd.read_csv(os.path.join(RES, 'models.csv'))
    df = df[df.oof_auc > 0.93].sort_values('oof_auc')
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [C['our'] if n in ('vw1_boost', 'vw1_glm', 'vw1_mlp', 'base1', 'mlp1') else C['grey'] for n in df.model]
    ax.barh(df.model, df.oof_auc - 0.94, left=0.94, color=colors, alpha=0.9)
    for i, (n, a) in enumerate(zip(df.model, df.oof_auc)):
        ax.text(a + 0.0002, i, f'{a:.5f}', va='center', fontsize=8)
    ax.axvline(0.9515, color=C['ref'], ls='--', lw=1.2)
    ax.set_xlim(0.94, 0.9535)
    ax.set_xlabel('5-fold OOF ROC-AUC')
    ax.set_title('Model comparison (red = our models, grey = public OOF members)')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig4_model_comparison.png'))
    plt.close(fig)


def fig_private_zoom(priv, summary):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(priv.private.values, color=C['priv'], lw=1.6, label='private score by rank')
    ax.axhline(summary['private_top50_score'], color=C['ref'], ls='--', lw=1.2,
               label=f'top-50 {summary["private_top50_score"]:.5f}')
    ax.scatter([summary['private_rank']], [summary['private_score']], color=C['our'], s=70, zorder=5,
               label=f'ours rank {summary["private_rank"]} ({summary["private_score"]:.5f})')
    ax.set_xlim(0, 800)
    ax.set_ylim(0.944, 0.9505)
    ax.set_xlabel('private rank')
    ax.set_ylabel('private ROC-AUC')
    ax.set_title('Private leaderboard is ultra-compressed: 0.0016 spans 700+ ranks')
    ax.legend(loc='lower left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig5_private_zoom.png'))
    plt.close(fig)


def main():
    pub, priv, buckets, summary = load_results()
    fig_public_distribution(pub, summary)
    fig_public_vs_private(pub, priv)
    fig_drop_by_bucket(buckets)
    fig_model_auc()
    fig_private_zoom(priv, summary)
    print('figures written to', FIG)
    for f in sorted(os.listdir(FIG)):
        print(' ', f)


if __name__ == '__main__':
    main()
