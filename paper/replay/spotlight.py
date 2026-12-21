"""Generate SHA-256-verified tables and figures for Studies 847, 889, 899, 916, 917, and 918 (plus 919 hook)."""
from pathlib import Path
import json, csv, hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
TABLES = HERE / 'tables'
FIGS = HERE / 'figures'
BUILD = HERE / 'build'


def build(plt, palette, rows, item, save):
    cool, warm, ink, muted, line = palette
    teal = '#1B7F6E'
    gold = '#C4841D'
    TABLES.mkdir(parents=True, exist_ok=True)

    def pct(v):
        return f'{100.0 * float(v):.2f}'

    def sgn(v):
        x = 100.0 * float(v)
        if abs(x) < 0.005:
            return '$0.00$'
        return f'$-${abs(x):.2f}' if x < 0 else f'$+${x:.2f}'

    def sgn_ci(lo, hi):
        def f1(v):
            x = 100.0 * float(v)
            return f'-{abs(x):.2f}' if x < 0 else f'+{x:.2f}'
        return f'$[{f1(lo)}, {f1(hi)}]$'

    def sgn_bold(v):
        x = 100.0 * float(v)
        if abs(x) < 0.005:
            return r'\textbf{0.00}'
        return (r'$-$\textbf{' + f'{abs(x):.2f}' + '}') if x < 0 else (r'$+$\textbf{' + f'{x:.2f}' + '}')

    # =========================================================================
    # TABLE 1: Single-API Causal Locality (847) & Pre-Training Forecast (899)
    # =========================================================================
    t_causal = []
    for m, lbl in [('olmo7', '7B'), ('olmo1', '1B')]:
        ef = rows(f'847/{m}/effects.csv')
        cor = rows(f'899/{m}/correlations.csv')
        own = item(ef, group='all', metric='joint', contrast='own')
        own_d = item(ef, group='all', metric='joint', contrast='D')
        off = item(ef, group='all', metric='joint', contrast='off')
        new = item(ef, group='all', metric='joint', contrast='new')
        icos = item(cor, group='all', metric='joint', predictor='interaction_cos')
        ifull = item(cor, group='all', metric='joint', predictor='interaction_full')
        chg = item(cor, group='all', metric='joint', predictor='change')
        hits = item(cor, group='all', metric='joint', predictor='hits')
        assert float(own['lo']) > 0 and float(icos['lo']) > 0
        t_causal.append(
            f"{lbl} & {sgn(own['mean'])} {sgn_ci(own['lo'], own['hi'])} & "
            f"{sgn(own_d['mean'])} & {sgn(off['mean'])} & {sgn(new['mean'])} & "
            f"${float(icos['spearman']):+.3f}$ $[{float(icos['lo']):+.2f}, {float(icos['hi']):+.2f}]$ & "
            f"${float(ifull['spearman']):+.3f}$ & ${float(chg['spearman']):+.3f}$ & ${float(hits['spearman']):+.3f}$ \\\\"
        )
    (TABLES / 'causal899.tex').write_text('\n'.join(t_causal) + '\n')

    # =========================================================================
    # TABLE 2: STE Full-Call Remedies (916 + 918) on 7B A/O and 1B A/O
    # =========================================================================
    s7A = rows('916/score/panel/olmo7/A/summary.csv')
    s7O = rows('916/score/panel/olmo7/O/summary.csv')
    s1A = rows('916/score/panel/olmo1/A/summary.csv')
    s1O = rows('916/score/panel/olmo1/O/summary.csv')
    s918 = rows('918/score/olmo7/summary.csv')

    t_ste = []
    # 7B List (A): full comparison including weight-space 918!
    ste7_specs = [
        ('Raw greedy', '916', 'raw', 'None'),
        (r'Blank cal.\ \citep{contentfree}', '916', 'blank', '1 trie'),
        ('Archive log-mean', '916', 'arch_mean', '1 trie'),
        ('Archive SFT (full call)', '918', 'arch_sft_2ep', 'None'),
        (r'\textbf{Arch-Head (ours)}', '918', 'arch_head_2ep', r'\textbf{None}'),
        (r'\textbf{Arch-PMD (ours)}', '916', 'arch_prior', '1 trie'),
        (r'Batch PMD (transductive)', '916', 'batch_prior', 'Batch'),
        (r'Oracle tool prefix (ceiling)', '916', 'oracle_name', '--'),
    ]
    for label, src_k, key, ovh in ste7_specs:
        if src_k == '916':
            r = item(s7A, subset='all', metric='joint', method=key)
            rn = item(s7A, subset='novel', metric='joint', method=key)
        else:
            r = item(s918, split='ste834', subset='all', metric='joint', variant=key)
            rn = item(s918, split='ste834', subset='novel', metric='joint', variant=key)
        gap_str = f"{sgn_bold(r['gap']) if 'ours' in label else sgn(r['gap'])} {sgn_ci(r['gap_lo'], r['gap_hi'])}"
        t_ste.append(
            f"{label} & {ovh} & {gap_str} & {sgn(r['delta_D'])} & "
            f"{pct(r['xy_all'])} & {pct(r['xy_D'])} & {pct(r['b_D'])} & {pct(rn['conf'])} \\\\"
        )
    (TABLES / 'ste_remedies.tex').write_text('\n'.join(t_ste) + '\n')

    # Compact 4-panel STE summary table
    t_ste4 = []
    for plbl, tbl in [('OLMo 7B, List', s7A), ('OLMo 7B, Order', s7O), ('OLMo 1B, List', s1A), ('OLMo 1B, Order', s1O)]:
        r_raw = item(tbl, subset='all', metric='joint', method='raw')
        r_bl = item(tbl, subset='all', metric='joint', method='blank')
        r_ap = item(tbl, subset='all', metric='joint', method='arch_prior')
        r_bp = item(tbl, subset='all', metric='joint', method='batch_prior')
        r_or = item(tbl, subset='all', metric='joint', method='oracle_name')
        t_ste4.append(
            f"{plbl} & {sgn(r_raw['gap'])} & {sgn(r_bl['gap'])} & "
            f"{sgn_bold(r_ap['gap'])} & {sgn(r_bp['gap'])} & {sgn(r_or['gap'])} & "
            f"{pct(r_raw['xy_D'])} $\\to$ \\textbf{{{pct(r_ap['xy_D'])}}} \\\\"
        )
    (TABLES / 'ste4panels.tex').write_text('\n'.join(t_ste4) + '\n')

    # =========================================================================
    # TABLE 3: Self-Training Unification (910 + 916d on 878, 7B & 1B)
    # =========================================================================
    t_st = []
    for m, mlbl in [('olmo7', '7B'), ('olmo1', '1B')]:
        for br, blbl in [('0', 'Base (no ST)'), ('T2', 'Ordinary ST'), ('U2', 'Uniform ST')]:
            st_r = rows(f'916/score/selftrain/{m}/{br}/summary.csv')
            r_raw = item(st_r, subset='all', metric='joint', method='raw')
            r_ap = item(st_r, subset='all', metric='joint', method='arch_prior')
            r_bp = item(st_r, subset='all', metric='joint', method='batch_prior')
            t_st.append(
                f"{mlbl} & {blbl} & {sgn(r_raw['gap'])} & {sgn_bold(r_ap['gap'])} & "
                f"{pct(r_raw['xy_all'])} & \\textbf{{{pct(r_ap['xy_all'])}}} & "
                f"{pct(r_raw['xy_D'])} & \\textbf{{{pct(r_ap['xy_D'])}}} & {pct(r_bp['xy_all'])} \\\\"
            )
        if m == 'olmo7':
            t_st.append(r'\midrule')
    (TABLES / 'selftrain_unify.tex').write_text('\n'.join(t_st) + '\n')

    # =========================================================================
    # TABLE 4: ALFWorld Live Simulator Recovery (917 A7 7B & A1 1B, 3-order mean)
    # =========================================================================
    alf_means = {}
    t_alf = []
    for tag, mlbl in [('A7', '7B'), ('A1', '1B')]:
        alf_means[tag] = {}
        ord_tables = [rows(f'917/sim/{tag}/{o}/summary.csv') for o in (1, 2, 3)]
        for meth, mname in [('raw', 'Raw'), ('blank', r'Blank \citep{contentfree}'),
                            ('arch_prior', r'\textbf{Arch-PMD (ours)}'),
                            ('batch_prior', 'Batch PMD (transd.)'),
                            ('oracle_routine', 'Oracle routine')]:
            vals = {}
            for col in ('fam', 'conf', 'gap', 'fixed', 'B'):
                vals[col] = float(np.mean([float(item(tb, method=meth, metric='win')[col]) for tb in ord_tables]))
            vals['rt_gap'] = float(np.mean([float(item(tb, method=meth, metric='routine')['gap']) for tb in ord_tables]))
            alf_means[tag][meth] = vals
            g_str = sgn_bold(vals['gap']) if meth == 'arch_prior' else sgn(vals['gap'])
            f_str = f"\\textbf{{{pct(vals['fixed'])}}}" if meth == 'arch_prior' else pct(vals['fixed'])
            t_alf.append(
                f"{mlbl if meth == 'raw' else ''} & {mname} & {pct(vals['fam'])} & {pct(vals['conf'])} & "
                f"{g_str} & {f_str} & {pct(vals['B'])} & {sgn(vals['rt_gap'])} \\\\"
            )
        if tag == 'A7':
            t_alf.append(r'\midrule')
    (TABLES / 'alf_recovery.tex').write_text('\n'.join(t_alf) + '\n')

    # =========================================================================
    # TABLE 5: Live Multi-Turn Interactive Agent Boundary Condition (889 7B & 1B)
    # =========================================================================
    t_mt = []
    for m, mlbl in [('olmo7', '7B'), ('olmo1', '1B')]:
        mt = rows(f'889/{m}/HGS/effects.csv')
        for pan, plbl in [('all', 'All (equal-domain)'), ('home', 'ALFWorld (household)'),
                          ('shop', 'WebShop (shopping)'), ('grid', 'BabyAI (gridworld)')]:
            rf = item(mt, draw='cluster', subset='all', panel=pan, contrast='familiar', metric='win')
            rc = item(mt, draw='cluster', subset='all', panel=pan, contrast='conflict', metric='win')
            rg = item(mt, draw='cluster', subset='all', panel=pan, contrast='gap', metric='win')
            rs = item(mt, draw='cluster', subset='all', panel=pan, contrast='gap', metric='steps')
            t_mt.append(
                f"{mlbl if pan == 'all' else ''} & {plbl} & {pct(rf['value'])} & {pct(rc['value'])} & "
                f"{sgn(rg['value'])} {sgn_ci(rg['lo'], rg['hi'])} & "
                f"${float(rs['value']):+.2f}$ \\\\"
            )
        if m == 'olmo7':
            t_mt.append(r'\midrule')
    (TABLES / 'multiturn889.tex').write_text('\n'.join(t_mt) + '\n')

    # =========================================================================
    # FIGURE 1 (NEW): Mechanism & Zero-New-Data Remedies (STE 7B A + ALFWorld 7B/1B)
    # =========================================================================
    fig = plt.figure(figsize=(6.33, 2.12))
    # Panel A: STE 7B List exact-call gap (horizontal bars with 95% CIs)
    ax1 = fig.add_axes([0.195, 0.20, 0.295, 0.65])
    meths_a = [
        ('Raw greedy', s7A, 'raw', '916', warm),
        ('Blank (Zhao+21)', s7A, 'blank', '916', muted),
        ('Archive SFT', s918, 'arch_sft_2ep', '918', gold),
        ('Arch-Head (ours)', s918, 'arch_head_2ep', '918', teal),
        ('Arch-PMD (ours)', s7A, 'arch_prior', '916', cool),
        ('Batch PMD', s7A, 'batch_prior', '916', '#5E7C99'),
        ('Oracle prefix', s7A, 'oracle_name', '916', '#8B9AA8'),
    ]
    ys = np.arange(len(meths_a))[::-1]
    ax1.axvline(0, color=ink, lw=0.85, alpha=0.7)
    ax1.grid(axis='x', color=line, lw=0.55)
    ax1.set_axisbelow(True)
    for y, (lbl, tbl, key, sk, col) in zip(ys, meths_a):
        r = item(tbl, subset='all', metric='joint', method=key) if sk == '916' else item(tbl, split='ste834', subset='all', metric='joint', variant=key)
        g, lo, hi = 100 * float(r['gap']), 100 * float(r['gap_lo']), 100 * float(r['gap_hi'])
        xyd = 100 * float(r['xy_D'])
        ax1.barh(y, g, height=0.58, color=col, alpha=0.88, zorder=3)
        ax1.errorbar(g, y, xerr=[[max(0, g - lo)], [max(0, hi - g)]], fmt='none', ecolor=ink, elinewidth=1.0, capsize=2.0, zorder=4)
        g_txt = '0.0' if abs(g) < 0.05 else f'{g:+.1f}'.replace('-', '−')
        ax1.text(max(hi, g) + 0.55, y, f'{g_txt} ({xyd:.1f}%)', va='center', ha='left', fontsize=6.6, color=ink,
                 weight='bold' if 'ours' in lbl else 'normal')
    ax1.set_yticks(ys)
    ax1.set_yticklabels([m[0] for m in meths_a], fontsize=7.1, color=ink)
    ax1.set_xlim(-2.2, 22.8)
    ax1.set_xticks([0, 5, 10])
    ax1.tick_params(length=0, labelsize=7.1)
    ax1.set_xlabel('Gap (pp, 95% CI); parens: unaided acc.', fontsize=6.7, labelpad=2)
    ax1.set_title('A. STE 7B List: Gap & Unaided Acc.', fontsize=7.9, loc='left', pad=6)

    # Panel B: ALFWorld Live Embodied Simulator Recovery (7B & 1B, 3-order mean)
    ax2 = fig.add_axes([0.610, 0.20, 0.370, 0.65])
    ax2.grid(axis='y', color=line, lw=0.55)
    ax2.set_axisbelow(True)
    cats = ['Raw', 'Blank', 'Arch-PMD\n(ours)', 'Batch\nPMD', 'Oracle\nroutine']
    keys_b = ['raw', 'blank', 'arch_prior', 'batch_prior', 'oracle_routine']
    x = np.arange(len(cats))
    w = 0.18
    for si, (tag, off_x, col_f, col_c, mlbl) in enumerate([
        ('A7', -0.19, cool, '#79B3D4', '7B'),
        ('A1', +0.19, warm, '#F0A98A', '1B'),
    ]):
        fams = [100 * alf_means[tag][k]['fam'] for k in keys_b]
        confs = [100 * alf_means[tag][k]['conf'] for k in keys_b]
        ax2.bar(x + off_x - w / 2, fams, width=w, color=col_f, label=f'{mlbl} Familiar', zorder=3)
        ax2.bar(x + off_x + w / 2, confs, width=w, color=col_c, label=f'{mlbl} Conflict', zorder=3)
        for idx_k in (0, 2):
            gap_v = fams[idx_k] - confs[idx_k]
            top_v = max(fams[idx_k], confs[idx_k])
            ax2.text(x[idx_k] + off_x, top_v + 1.3, f'{gap_v:+.1f}'.replace('-', '−'), ha='center', va='bottom',
                     fontsize=6.5, weight='bold', color=col_f)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=6.8, color=ink)
    ax2.set_ylim(38, 91)
    ax2.set_yticks([40, 50, 60, 70, 80])
    ax2.tick_params(length=0, labelsize=7.1)
    ax2.set_ylabel('Live ALFWorld win rate (%)', fontsize=7.4, labelpad=2)
    ax2.set_title('B. Live ALFWorld (3 Curricula)', fontsize=7.9, loc='left', pad=6)
    ax2.legend(loc='upper right', ncol=2, frameon=True, facecolor='white', edgecolor=line, fontsize=6.1,
               handlelength=1.0, columnspacing=0.65, borderpad=0.22)
    save(fig, 'mechanism_remedy')

    # =========================================================================
    # FIGURE 2 (NEW): Traffic-Skew Invariance + Self-Training Unification (916)
    # =========================================================================
    fig = plt.figure(figsize=(6.33, 2.02))
    sk7 = rows('916/score/panel/olmo7/A/skew.csv')
    ax1 = fig.add_axes([0.085, 0.23, 0.40, 0.63])
    ax1.grid(axis='y', color=line, lw=0.55)
    ax1.set_axisbelow(True)
    regimes = ['Uniform\n(balanced)', 'Zipfian\n($\\pi_a \\propto r^{-1}$)', 'Single-Cohort\n(bursty)']
    rx = np.arange(3)
    series = [
        ('Arch-PMD (ours)', 'arch_prior', cool, 'o', 2.2),
        ('Blank (Zhao+21)', 'blank', muted, '^', 1.4),
        ('Online SGD', 'online_sgd', gold, 'D', 1.5),
        ('Batch PMD (transd.)', 'batch_prior', warm, 's', 1.7),
    ]
    for slbl, mk, col, mrk, lw in series:
        u_acc = 100 * float(item(s7A, subset='all', metric='method', method=mk)['xy_all'])
        z_acc = 100 * float(item(sk7, regime='zipf', view='ALL', method=mk)['acc'])
        c_acc = 100 * float(item(sk7, regime='single_cohort', view='ALL', method=mk)['acc'])
        vals = [u_acc, z_acc, c_acc]
        ax1.plot(rx, vals, marker=mrk, color=col, lw=lw, ms=4.6, label=slbl, zorder=4)
        if mk in ('arch_prior', 'batch_prior'):
            for xi, v in enumerate(vals):
                if mk == 'arch_prior' and xi == 0:
                    ax1.text(xi + 0.14, v + 3.0, f'{v:.1f}', ha='left', va='center', fontsize=6.5, weight='bold', color=col)
                else:
                    dy = 3.2 if (mk == 'arch_prior' and xi > 0) or (mk == 'batch_prior' and xi == 0) else -4.8
                    ax1.text(xi, v + dy, f'{v:.1f}', ha='center', va='center', fontsize=6.6, weight='bold', color=col)
    ax1.set_xticks(rx)
    ax1.set_xticklabels(regimes, fontsize=7.0, color=ink)
    ax1.set_xlim(-0.28, 2.28)
    ax1.set_ylim(38, 99)
    ax1.set_yticks([40, 55, 70, 85, 100])
    ax1.tick_params(length=0, labelsize=7.1)
    ax1.set_ylabel('Tool accuracy (%, 4 displays)', fontsize=7.4, labelpad=2)
    ax1.set_title('A. Traffic-Skew Stress Test (STE 7B)', fontsize=8.1, loc='left', pad=6)
    ax1.legend(loc='lower left', frameon=True, facecolor='white', edgecolor=line, fontsize=6.0,
               handlelength=1.3, borderpad=0.25, labelspacing=0.25)

    # Panel B: Verified Self-Training Unification (Unaided exact calls, 7B & 1B)
    ax2 = fig.add_axes([0.585, 0.23, 0.395, 0.63])
    ax2.grid(axis='y', color=line, lw=0.55)
    ax2.set_axisbelow(True)
    branches = ['Base\n(no ST)', 'Ordinary\nST', 'Uniform\nST']
    bx = np.arange(3)
    bw = 0.18
    for mi, (m, off_x, c_raw, c_ap, mlbl) in enumerate([
        ('olmo7', -0.19, '#A7C8DD', cool, '7B'),
        ('olmo1', +0.19, '#F2B89B', warm, '1B'),
    ]):
        raws, aps = [], []
        for br in ('0', 'T2', 'U2'):
            stb = rows(f'916/score/selftrain/{m}/{br}/summary.csv')
            raws.append(100 * float(item(stb, subset='all', metric='joint', method='raw')['xy_D']))
            aps.append(100 * float(item(stb, subset='all', metric='joint', method='arch_prior')['xy_D']))
        ax2.bar(bx + off_x - bw / 2, raws, width=bw, color=c_raw, label=f'{mlbl} Raw', zorder=3)
        ax2.bar(bx + off_x + bw / 2, aps, width=bw, color=c_ap, label=f'{mlbl} + Arch-PMD', zorder=3)
        for xi, (rv, av) in enumerate(zip(raws, aps)):
            ax2.text(bx[xi] + off_x + bw / 2, av + 0.9, f'{av:.1f}', ha='center', va='bottom', fontsize=6.4, weight='bold', color=c_ap)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(branches, fontsize=7.0, color=ink)
    ax2.set_ylim(30, 72)
    ax2.set_yticks([35, 45, 55, 65])
    ax2.tick_params(length=0, labelsize=7.1)
    ax2.set_ylabel('Unaided exact calls (%)', fontsize=7.4, labelpad=2)
    ax2.set_title('B. Self-Training Unification (STE)', fontsize=8.1, loc='left', pad=6)
    ax2.legend(loc='upper left', ncol=2, frameon=True, facecolor='white', edgecolor=line, fontsize=6.0,
               handlelength=1.1, columnspacing=0.65, borderpad=0.25)
    save(fig, 'skew_unification')

    # =========================================================================
    # STUDY 919: LOCKED TWO-RESERVE CONFIRMATORY TABLES & HERO FIGURE
    # =========================================================================
    xf_specs = [
        ('olmo1', 'A1', 'OLMo 1B (BPE)', 'List'),
        ('olmo1', 'O1', 'OLMo 1B (BPE)', 'Order'),
        ('olmo7', 'A1', 'OLMo 7B (BPE)', 'List'),
        ('olmo7', 'O1', 'OLMo 7B (BPE)', 'Order'),
        ('olmo13', 'A1', 'OLMo 13B (BPE)', 'List'),
        ('olmo13', 'O1', 'OLMo 13B (BPE)', 'Order'),
        ('zd', 'A1', 'Zephyr 7B (Mistral)', 'List'),
        ('zd', 'O1', 'Zephyr 7B (Mistral)', 'Order'),
    ]
    t_xf = []
    xf_plot = []
    for m, tag, mlbl, clbl in xf_specs:
        s_xf = rows(f'919/ste/score/xfamily/{m}/{tag}/summary.csv')
        n_xf = rows(f'919/ste/score/xfamily/{m}/{tag}/natural.csv')
        r_raw = item(s_xf, subset='all', metric='joint', method='raw')
        r_bl = item(s_xf, subset='all', metric='joint', method='blank')
        r_ap = item(s_xf, subset='all', metric='joint', method='arch_prior')
        r_bp = item(s_xf, subset='all', metric='joint', method='batch_prior')
        n_raw = item(n_xf, metric='joint', method='raw')
        n_ap = item(n_xf, metric='joint', method='arch_prior')
        n_bp = item(n_xf, metric='joint', method='batch_prior')
        diff_nat = float(n_ap['xy_nat']) - float(n_bp['xy_nat'])
        t_xf.append(
            f"{mlbl} & {clbl} & {sgn(r_raw['gap'])} & {sgn(r_bl['gap'])} & "
            f"{sgn_bold(r_ap['gap'])} {sgn_ci(r_ap['gap_lo'], r_ap['gap_hi'])} & "
            f"{pct(n_raw['xy_nat'])} & {pct(n_bp['xy_nat'])} & "
            f"\\textbf{{{pct(n_ap['xy_nat'])}}} ({sgn(diff_nat)}) \\\\"
        )
        short = f"{mlbl.split()[0]} {mlbl.split()[1]} ({clbl})"
        xf_plot.append((short, 100 * float(r_raw['gap']), 100 * float(r_bl['gap']),
                        100 * float(r_bp['gap']), 100 * float(r_ap['gap']),
                        100 * float(r_ap['gap_lo']), 100 * float(r_ap['gap_hi']),
                        100 * diff_nat))
    (TABLES / 'confirm919_xf.tex').write_text('\n'.join(t_xf) + '\n')

    # Panel 919-B (quad olmo7, 2,307 untouched reserve) table
    quad_specs = [
        ('834A', 'raw', 'List-paired -- Raw'),
        ('834A', 'blank', r'List-paired -- Blank \citep{contentfree}'),
        ('834A', 'batch_prior', 'List-paired -- Batch PMD (transd.)'),
        ('834A', 'arch_prior', r'\textbf{List-paired -- Arch-PMD (ours)}'),
        ('918_arch_sft_2ep', 'raw', 'Archive SFT (zero serving cost)'),
        ('918_arch_head_2ep', 'raw', r'\textbf{Arch-Head (zero serving cost, ours)}'),
        ('918_arch_head_2ep', 'arch_prior', 'Arch-Head + Arch-PMD'),
        ('842O', 'raw', 'Order-paired -- Raw'),
        ('842O', 'arch_prior', r'\textbf{Order-paired -- Arch-PMD (ours)}'),
        ('910T2', 'raw', 'Ordinary ST -- Raw'),
        ('910T2', 'arch_prior', r'\textbf{Ordinary ST -- Arch-PMD (ours)}'),
        ('910U2', 'raw', 'Uniform ST -- Raw'),
        ('910U2', 'arch_prior', r'\textbf{Uniform ST -- Arch-PMD (ours)}'),
    ]
    t_q = []
    q_cache = {}
    for tag, meth, lbl in quad_specs:
        if tag not in q_cache:
            q_cache[tag] = (
                rows(f'919/ste/score/quad/olmo7/{tag}/summary.csv'),
                rows(f'919/ste/score/quad/olmo7/{tag}/natural.csv'),
            )
        qs, qn = q_cache[tag]
        ra = item(qs, subset='all', metric='joint', method=meth)
        rn = item(qs, subset='novel', metric='joint', method=meth)
        na = item(qn, metric='joint', method=meth)
        g_s = sgn_bold(ra['gap']) if 'ours' in lbl else sgn(ra['gap'])
        t_q.append(
            f"{lbl} & {g_s} {sgn_ci(ra['gap_lo'], ra['gap_hi'])} & {pct(ra['xy_all'])} & "
            f"{pct(ra['xy_0'])} & {pct(ra['b_0'])} & {pct(na['xy_nat'])} & {pct(rn['xy_all'])} \\\\"
        )
        if tag in ('918_arch_head_2ep', '842O') and meth == 'arch_prior':
            t_q.append(r'\midrule')
    (TABLES / 'confirm919_quad.tex').write_text('\n'.join(t_q) + '\n')

    # Panel 919-C (ALFWorld 352 unseen-room transfer, if all 3 orders certified)
    alf919_ready = all((HERE.parents[1] / 'results' / 'program' / f'919/alf/sim/A7/{o}/checked.json').exists() for o in (1, 2, 3))
    alf919_means = None
    if alf919_ready:
        a9_tabs = [rows(f'919/alf/sim/A7/{o}/summary.csv') for o in (1, 2, 3)]
        alf919_means = {}
        t_a9 = []
        for meth, mname in [('raw', 'Raw'), ('blank', r'Blank \citep{contentfree}'),
                            ('arch_prior', r'\textbf{Arch-PMD (ours)}'),
                            ('batch_prior', 'Batch PMD (transd.)'),
                            ('oracle_routine', 'Oracle routine')]:
            vals = {}
            for col in ('fam', 'conf', 'gap', 'fixed', 'B'):
                vals[col] = float(np.mean([float(item(tb, method=meth, metric='win')[col]) for tb in a9_tabs]))
            vals['rt_gap'] = float(np.mean([float(item(tb, method=meth, metric='routine')['gap']) for tb in a9_tabs]))
            alf919_means[meth] = vals
            g_s = sgn_bold(vals['gap']) if meth == 'arch_prior' else sgn(vals['gap'])
            f_s = f"\\textbf{{{pct(vals['fixed'])}}}" if meth == 'arch_prior' else pct(vals['fixed'])
            t_a9.append(
                f"{mname} & {pct(vals['fam'])} & {pct(vals['conf'])} & {g_s} & {f_s} & {pct(vals['B'])} & {sgn(vals['rt_gap'])} \\\\"
            )
        (TABLES / 'confirm919_alf.tex').write_text('\n'.join(t_a9) + '\n')
    else:
        (TABLES / 'confirm919_alf.tex').write_text(r'Pending & -- & -- & -- & -- & -- & -- \\' + '\n')

    # FIGURE 4 (HERO CONFIRMATORY FIGURE): Held-Out Evaluation on Two Untouched Reserves
    fig = plt.figure(figsize=(6.33, 2.18))
    # Panel A: All 8 Cross-Scale & Cross-Family Panels on 2,307 Untouched STE Reserve
    ax1 = fig.add_axes([0.185, 0.20, 0.345, 0.59])
    ys = np.arange(len(xf_plot))[::-1]
    ax1.axvline(0, color=ink, lw=0.85, alpha=0.7)
    ax1.grid(axis='x', color=line, lw=0.55)
    ax1.set_axisbelow(True)
    h = 0.26
    ax1.barh(ys + h, [p[1] for p in xf_plot], height=h, color=warm, alpha=0.88, label='Raw', zorder=3)
    ax1.barh(ys, [p[2] for p in xf_plot], height=h, color=muted, alpha=0.82, label='Blank', zorder=3)
    ax1.barh(ys - h, [p[4] for p in xf_plot], height=h, color=cool, alpha=0.95, label='Arch-PMD', zorder=3)
    for y, p in zip(ys, xf_plot):
        ax1.text(max(p[1], 0) + 0.6, y + 0.04, f'{p[4]:+.1f} ({p[7]:+.1f} nat)'.replace('-', '−'),
                 va='center', ha='left', fontsize=5.6, color=cool, weight='bold')
    ax1.set_yticks(ys)
    ax1.set_yticklabels([p[0] for p in xf_plot], fontsize=6.2, color=ink)
    ax1.set_xlim(-1.5, 49.5)
    ax1.set_xticks([0, 10, 20, 30])
    ax1.tick_params(length=0, labelsize=6.8)
    ax1.set_xlabel('Gap (pp); text: Arch-PMD gap (natural gain vs. Batch)', fontsize=6.1, labelpad=2)
    ax1.set_title('A. Held-Out STE (2,307): 4 Models $\\times$ 2 Cues', fontsize=7.4, loc='left', pad=16)
    ax1.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=5.8,
               handlelength=1.0, columnspacing=0.8, borderpad=0.05)

    # Panel B: 352 unseen-room ALFWorld live recovery
    ax2 = fig.add_axes([0.615, 0.20, 0.365, 0.59])
    ax2.grid(axis='y', color=line, lw=0.55)
    ax2.set_axisbelow(True)
    if alf919_ready:
        cats = ['Raw', 'Blank', 'Arch-PMD\n(ours)', 'Batch\nPMD', 'Oracle\nroutine']
        keys_b = ['raw', 'blank', 'arch_prior', 'batch_prior', 'oracle_routine']
        x = np.arange(len(cats))
        bw = 0.25
        fams = [100 * alf919_means[k]['fam'] for k in keys_b]
        confs = [100 * alf919_means[k]['conf'] for k in keys_b]
        bs = [100 * alf919_means[k]['B'] for k in keys_b]
        ax2.bar(x - bw, fams, width=bw, color=cool, label='Familiar', zorder=3)
        ax2.bar(x, confs, width=bw, color='#79B3D4', label='Conflicting', zorder=3)
        ax2.bar(x + bw, bs, width=bw, color=teal, alpha=0.82, label='Balanced', zorder=3)
        for idx_k in (0, 1, 2):
            gv = fams[idx_k] - confs[idx_k]
            top = max(fams[idx_k], confs[idx_k], bs[idx_k])
            gtxt = '0.0' if abs(gv) < 0.05 else f'{gv:+.1f}'.replace('-', '−')
            ax2.text(x[idx_k], top + 1.4, gtxt, ha='center', va='bottom',
                     fontsize=6.4, weight='bold', color=warm if idx_k == 0 else (muted if idx_k == 1 else cool))
        ax2.set_xticks(x)
        ax2.set_xticklabels(cats, fontsize=6.4, color=ink)
        ax2.set_ylim(28, 86)
        ax2.set_yticks([35, 50, 65, 80])
        ax2.tick_params(length=0, labelsize=6.9)
        ax2.set_ylabel('Unseen-room win (%)', fontsize=7.0, labelpad=2)
        ax2.set_title('B. Held-Out ALFWorld (352, 10 Rooms)', fontsize=7.4, loc='left', pad=16)
        ax2.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=5.8,
                   handlelength=0.9, columnspacing=0.6, borderpad=0.05)
    else:
        # Clean 919-B bar chart until ALFWorld 919-C completes
        labels_b = ['834A\nRaw', 'Arch.\nSFT', 'Arch.\nHead', '834A+\nPMD', 'T2+\nPMD', 'U2+\nPMD']
        specs_b = [('834A', 'raw'), ('918_arch_sft_2ep', 'raw'), ('918_arch_head_2ep', 'raw'),
                   ('834A', 'arch_prior'), ('910T2', 'arch_prior'), ('910U2', 'arch_prior')]
        x = np.arange(len(labels_b))
        bw = 0.34
        xy_d = [100 * float(item(q_cache[t][0], subset='all', metric='joint', method=m)['xy_0']) for t, m in specs_b]
        xy_n = [100 * float(item(q_cache[t][1], metric='joint', method=m)['xy_nat']) for t, m in specs_b]
        ax2.bar(x - bw / 2, xy_d, width=bw, color=cool, label='Unaided $XY_D$', zorder=3)
        ax2.bar(x + bw / 2, xy_n, width=bw, color=teal, alpha=0.88, label='Natural $XY_{\\mathrm{nat}}$', zorder=3)
        for xi, v in enumerate(xy_d):
            ax2.text(xi - bw / 2, v + 0.7, f'{v:.1f}', ha='center', va='bottom', fontsize=5.9, weight='bold', color=cool)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels_b, fontsize=6.3, color=ink)
        ax2.set_ylim(38, 66)
        ax2.set_yticks([40, 48, 56, 64])
        ax2.tick_params(length=0, labelsize=6.9)
        ax2.set_ylabel('Exact-call accuracy (%)', fontsize=7.0, labelpad=2)
        ax2.set_title('B. Untouched STE 4-Display (7B)', fontsize=7.6, loc='left', pad=16)
        ax2.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=5.8,
                   handlelength=0.9, columnspacing=0.8, borderpad=0.05)
    save(fig, 'confirmatory919')
