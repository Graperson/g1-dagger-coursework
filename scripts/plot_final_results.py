"""Generate descriptive plots from the completed final-test report; no simulation."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

SUMMARY = Path('results/checks/final_test_summary.json')
METHODS = ('bc_initial', 'bc_control', 'dagger_full', 'dagger_selective', 'dagger_random')
MOTIONS = ('karate', 'dance')
SEEDS = (101, 102, 103)
LABELS = ('BC', 'BC-control', 'Full', 'Selective', 'Random')
NAMES = {'karate': 'Attack Karate', 'dance': 'Midnight Sun'}
COLORS = ('#a1a1aa', '#71717a', '#477bb9', '#18866b', '#9b80ce')
EXTRA = ('episodes', 'pairs', 'expert_episodes', 'strata')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def indexed(rows, key, expected):
    result = {key(row): row for row in rows}
    require(len(result) == len(rows) and set(result) == set(expected), 'Wrong or duplicate row keys')
    return result


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def checked_summary(report):
    """Cross-check counts and derived aggregate metrics against per-seed rows."""
    require(report['schema'] == 'g1.coursework.final_test_report.v1' and report['role'] == 'test', 'Not a final test report')
    require(report['all_budgets_matched'] and report['ls_iterations'] == 60, 'Unexpected protocol')
    models = indexed(report['models'], lambda r: (r['motion'], r['seed'], r['method']),
                     [(m,s,a) for m in MOTIONS for s in SEEDS for a in METHODS])
    motions = indexed(report['motion_summary'], lambda r: (r['motion'], r['method']),
                      [(m,a) for m in MOTIONS for a in METHODS])
    experts = indexed(report['expert'], lambda r: r['motion'], MOTIONS)
    screen = indexed(report['engineering_screen'], lambda r: r['motion'], MOTIONS)
    for m in MOTIONS:
        require(experts[m]['episodes'] == 16 and experts[m]['successes'] == 16, 'Expert evaluation incomplete')
        for a in METHODS:
            rows = [models[m,s,a] for s in SEEDS]
            r = motions[m,a]
            require(all(x['episodes'] == 16 for x in rows) and r['episodes'] == 48, 'Unexpected episode count')
            require(r['successes'] == sum(x['successes'] for x in rows), 'Success count mismatch')
            require(close(r['success_rate_pct'], 100*r['successes']/48), 'Success fraction mismatch')
            require(all(0 < x['min_duration_s'] <= x['mean_duration_s'] <= x['max_duration_s'] <= experts[m]['mean_duration_s']+1e-9 for x in rows), 'Invalid duration')
            require(close(r['mean_duration_s'], mean(x['mean_duration_s'] for x in rows)), 'Duration mismatch')
            require(close(r['seed_mean_std_s'], stdev(x['mean_duration_s'] for x in rows)), 'Seed SD mismatch')
            require(close(r['mean_matched_rmse_rad'], mean(x['mean_matched_rmse_rad'] for x in rows)), 'RMSE mismatch')
            require(r['expert_calls'] == sum(x['expert_calls'] for x in rows), 'Label count mismatch')
        for s in SEEDS:
            require(models[m,s,'dagger_selective']['expert_calls'] == models[m,s,'dagger_random']['expert_calls'], 'Unmatched label count')
        f, q = motions[m,'dagger_full'], motions[m,'dagger_selective']
        r = screen[m]
        reduction = 1-q['expert_calls']/f['expert_calls']
        ratio = q['mean_duration_s']/f['mean_duration_s']
        delta = q['success_rate_pct']-f['success_rate_pct']
        require(close(r['label_reduction_fraction'], reduction) and close(r['duration_ratio_vs_full'], ratio) and close(r['success_rate_delta_pp_vs_full'], delta), 'Engineering metrics mismatch')
        require(r['label_target_met'] == (reduction >= .5) and r['duration_target_met'] == (ratio >= .9) and r['success_target_met'] == (delta >= -10), 'Engineering screen mismatch')
    totals = {a: sum(motions[m,a]['expert_calls'] for m in MOTIONS) for a in METHODS}
    require(totals == report['expert_calls'] and close(report['selective_reduction_vs_full'], 1-totals['dagger_selective']/totals['dagger_full']), 'Total label count mismatch')
    for r in report['paired_comparisons']:
        left,right = r['comparison'].split('_minus_')
        a,b = (motions[r['motion'],k] for k in (left,right))
        require(r['pairs']==48 and r['longer']+r['equal']+r['shorter']==48, 'Pair count mismatch')
        require(close(r['mean_delta_s'],a['mean_duration_s']-b['mean_duration_s']), 'Pair mean mismatch')
    return models,motions,experts


def load_report(summary_path, full_path=None):
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    checked_summary(summary)
    if full_path is None:
        return summary
    full = json.loads(full_path.read_text(encoding='utf-8'))
    require({k:v for k,v in full.items() if k not in EXTRA} == summary, 'Full report does not match frozen terminal summary')
    require(len(full['episodes']) == 480 and len(full['expert_episodes']) == 32 and len(full['strata']) == 40, 'Incomplete detailed report')
    return full


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def plot(report, output):
    # Matplotlib is used for reporting only; it is not a dependency of training.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models, motions, experts = checked_summary(report)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})

    def save(fig,name):
        fig.savefig(output/(name+'.png'), dpi=220, bbox_inches='tight', facecolor='white')
        fig.savefig(output/(name+'.svg'), bbox_inches='tight', facecolor='white')
        plt.close(fig)

    for m in MOTIONS:
        fig,ax=plt.subplots(figsize=(8.6,4.9),layout='constrained')
        vals=[motions[m,a]['mean_duration_s'] for a in METHODS]
        ax.bar(range(5),vals,color=COLORS,width=.67,zorder=2)
        for i,a in enumerate(METHODS):
            for j,s in enumerate(SEEDS):
                ax.scatter(i+(.13*(j-1)),models[m,s,a]['mean_duration_s'],s=31,c='#222222',edgecolors='white',linewidths=.5,zorder=4)
            ax.text(i,max(models[m,s,a]['mean_duration_s'] for s in SEEDS)+1.1,f'{vals[i]:.2f}',ha='center',va='bottom',fontsize=11)
        h=experts[m]['mean_duration_s']
        ax.axhline(h,color='#626262',ls='--',lw=1.3,label=f'Эксперт: {h:.2f} с')
        ax.scatter([],[],s=31,c='#222222',label='Среднее отдельного seed (16 стартов)')
        ax.set_xticks(range(5),LABELS); ax.set_ylim(0,h*1.15); ax.set_ylabel('Среднее время управления, с')
        ax.set_title(NAMES[m]+' — итоговая тестовая выборка',loc='left',fontweight='bold')
        ax.grid(axis='y',alpha=.17,zorder=0); ax.legend(frameon=False,loc='upper left',fontsize=9)
        save(fig,'duration_'+m)

    fig,ax=plt.subplots(figsize=(8.6,4.8),layout='constrained')
    for i,m in enumerate(MOTIONS):
        for j,a in enumerate(('dagger_full','dagger_selective','dagger_random')):
            r=motions[m,a]; x=i*4+j
            ax.bar(x,r['expert_calls'],color=COLORS[j+2],width=.73)
            ax.text(x,r['expert_calls']+1550,f"{r['expert_calls']:,}".replace(',',' '),ha='center',fontsize=10)
    ax.set_xticks([0,1,2,4,5,6],['Full','Selective','Random']*2)
    ax.text(1,-.14,NAMES['karate'],transform=ax.get_xaxis_transform(),ha='center',fontweight='bold')
    ax.text(5,-.14,NAMES['dance'],transform=ax.get_xaxis_transform(),ha='center',fontweight='bold')
    ax.set_ylabel('Дополнительные экспертные метки'); ax.set_ylim(0,94000)
    ax.set_title('Стоимость разметки за два раунда',loc='left',fontweight='bold'); ax.grid(axis='y',alpha=.17)
    save(fig,'label_cost')

    fig,ax=plt.subplots(figsize=(8.6,4.4),layout='constrained')
    xs=[]; vals=[]
    for i,m in enumerate(MOTIONS):
        for j,s in enumerate(SEEDS):
            xs.append(i*4+j); vals.append(models[m,s,'dagger_selective']['mean_duration_s']-models[m,s,'dagger_random']['mean_duration_s'])
    ax.bar(xs,vals,color=['#18866b' if v>0 else '#b45f4d' for v in vals],width=.7)
    for x,v in zip(xs,vals):
        ax.text(x,v+(.23 if v>0 else -.23),f'{v:+.2f}',ha='center',va='bottom' if v>0 else 'top')
    ax.axhline(0,color='#333333',lw=1); ax.set_ylim(min(vals)-1.4,max(vals)+1.7)
    ax.set_xticks(xs,['101','102','103']*2)
    ax.text(1,-.14,NAMES['karate'],transform=ax.get_xaxis_transform(),ha='center',fontweight='bold')
    ax.text(5,-.14,NAMES['dance'],transform=ax.get_xaxis_transform(),ha='center',fontweight='bold')
    ax.set_ylabel('Selective − Random, с'); ax.set_title('Абляция при равном бюджете меток: средние по seed',loc='left',fontweight='bold'); ax.grid(axis='y',alpha=.17)
    save(fig,'ablation_by_seed')
    write_csv(output/'motion_summary.csv',report['motion_summary'])
    write_csv(output/'seed_summary.csv',report['models'])
    if 'strata' in report:
        write_csv(output/'strata_summary.csv',report['strata'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',type=Path,default=SUMMARY)
    p.add_argument('--report',type=Path,help='Optional detailed report from the same completed test')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args(); r=load_report(a.summary,a.report); plot(r,a.output_dir)
    print('FINAL_PLOTS_OK '+str(a.output_dir))


if __name__=='__main__':
    main()
