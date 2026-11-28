"""Generate a complete, auditable result table from finalized run records."""
from pathlib import Path
import json, argparse, math
import numpy as np
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[1]


def records(folder,task):
    return [json.loads(line) for line in (ROOT/'artifacts'/folder/task/'episodes.jsonl').read_text().splitlines() if line]


def summarize(folder,task,n):
    rows=records(folder,task)
    assert len(rows)==n and len({r['seed'] for r in rows})==n,(folder,task,len(rows))
    cfg=json.loads((ROOT/'artifacts'/folder/task/'run_config.json').read_text())
    assert [r['seed'] for r in rows]==cfg['seeds']
    k=sum(r['success'] for r in rows);z=1.959963984540054;d=1+z*z/n
    mid=(k/n+z*z/(2*n))/d;half=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/d
    paths=[]
    for row in rows:
        npz=ROOT/'artifacts'/folder/task/f"seed_{row['seed']}.npz"
        a=np.load(npz)['actions'];paths.append(float(np.abs(np.diff(a,axis=0)).sum()))
    return {'successes':k,'episodes':n,'success_rate':k/n,'wilson_95':[mid-half,mid+half],
            'mean_steps':float(np.mean([r['steps'] for r in rows])),
            'mean_seconds_simulated':float(np.mean([r['steps']/20 for r in rows])),
            'mean_target_joint_path_l1_rad':float(np.mean(paths)),
            'success_seeds':[r['seed'] for r in rows if r['success']],
            'failure_seeds':[r['seed'] for r in rows if not r['success']]}


def analyze():
    result={'collection':{},'rgb':{},'custom':{}}
    for task in ['lift','stack','sort']:
        result['collection'][task]=summarize('collection',task,20)
        result['rgb'][task]=summarize('eval_rgb',task,30)
    for name in ['custom_baseline','custom_safe_baseline','custom_method']:
        result['custom'][name]=summarize(name,'ordered_sort',20)
    method=records('custom_method','ordered_sort')
    for name in ['custom_baseline','custom_safe_baseline']:
        base=records(name,'ordered_sort')
        wins=sum(m['success'] and not b['success'] for m,b in zip(method,base))
        losses=sum(b['success'] and not m['success'] for m,b in zip(method,base))
        p=1. if wins+losses==0 else binomtest(wins,wins+losses,.5).pvalue
        result['custom'][name]['paired_vs_method']={'method_only_successes':wins,'baseline_only_successes':losses,'exact_mcnemar_two_sided_p':p}
    errors=[];heights=[];groups={'red_first':{'episodes':0,'successes':0},'green_first':{'episodes':0,'successes':0}}
    for row in method:
        # Replay reset RNG only for offline labels. This is never policy input.
        rng=np.random.default_rng(row['seed']);rng.random(6)
        true=float(rng.uniform(.07,.13));estimated=row['diagnostics']['estimated_barrier_height_m']
        order='red_first' if rng.integers(2) else 'green_first'
        groups[order]['episodes']+=1;groups[order]['successes']+=int(row['success'])
        errors.append(abs(true-estimated));heights.append({'seed':row['seed'],'true_height_m':true,'estimated_height_m':estimated,'selected_clearance_m':row['diagnostics']['selected_clearance_m']})
    result['custom']['height_estimation']={'mae_m':float(np.mean(errors)),'max_error_m':float(np.max(errors)),'episodes':heights}
    result['custom']['prompt_groups']=groups
    result['real_bc']=json.loads((ROOT/'artifacts/real_bc_ablation.json').read_text())
    result['real_robot']={'trials':0,'success_rate':None,'status':'No hardware evaluation performed'}
    (ROOT/'artifacts/final_metrics.json').write_text(json.dumps(result,indent=2))
    lines=['# Measured results','', 'All rates below are actual physical simulation rollouts. No robot success is claimed.','',
           '| Task | Expert collection (20) | RGB held-out (30) | RGB Wilson 95% |','|---|---:|---:|---|']
    for task in ['lift','stack','sort']:
        a=result['collection'][task];b=result['rgb'][task]
        lines.append(f"| {task.title()} | {a['successes']}/20 ({a['success_rate']:.0%}) | {b['successes']}/30 ({b['success_rate']:.0%}) | {b['wilson_95'][0]:.1%}-{b['wilson_95'][1]:.1%} |")
    lines+=['','Development seeds 0-9. Collection seeds 100-119. Held-out RGB seeds 1000-1029. All attempts retained.','',
            '| Ordered obstacle sort | Successes / 20 | Mean episode seconds | Target joint path L1 (rad) |','|---|---:|---:|---:|']
    labels={'custom_baseline':'Fixed 10.5 cm','custom_safe_baseline':'Fixed safe 19 cm','custom_method':'RGB estimated clearance'}
    for name,label in labels.items():
        s=result['custom'][name]
        lines.append(f"| {label} | {s['successes']}/20 | {s['mean_seconds_simulated']:.2f} | {s['mean_target_joint_path_l1_rad']:.2f} |")
    h=result['custom']['height_estimation']
    lines+=['',f"Barrier-height MAE {1000*h['mae_m']:.1f} mm; maximum {1000*h['max_error_m']:.1f} mm. Paired seeds 2000-2019. Geometric size prior and known camera calibration are required.",'',
            '| Real-data BC validation only | Chunk MAE | Shuffled RGB MAE | Hold-current MAE |','|---|---:|---:|---:|']
    for task in ['lift','stack','sort']:
        v=result['real_bc'][task]
        lines.append(f"| {task.title()} | {v['correct_rgb']['chunk_mae_native']:.3f} | {v['shuffled_rgb']['chunk_mae_native']:.3f} | {v['hold_current_chunk_mae_native']:.3f} |")
    lines+=['','MAE uses native dataset coordinates, not physical degrees/radians or rollout success. Validation was used for checkpoint selection. These checkpoints have not been executed on a robot or mapped into the simulation coordinate convention.','',
            'The first three rubric rows have local evidence if their measured rates satisfy the thresholds. The real-robot row remains entirely pending. Literature/custom task grades are instructor judgements.','',
            'Failure videos and detailed metrics are indexed by `artifacts/video_index.json` and `artifacts/final_metrics.json`. See `reports/scene_spec.md` for assumptions and limits.']
    (ROOT/'artifacts/RESULTS.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__=='__main__':analyze()
