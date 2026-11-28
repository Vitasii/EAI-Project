"""Build editable, single-main-file TeX reports from completed measurements."""
from pathlib import Path
import json,re,subprocess
import pymupdf

root=Path(__file__).resolve().parents[1];reports=root/'reports'
m=json.loads((root/'artifacts/final_metrics.json').read_text())

def pct(x):return f'{x*100:.0f}\\%'

bench=[r'\begin{table}[H]\centering\small',r'\caption{Actual physical rollouts; all attempted episodes counted.}',
       r'\begin{tabular}{lrrl}\toprule Task & Expert collection & RGB held-out & RGB Wilson 95\%\\\midrule']
for task in ['lift','stack','sort']:
    a=m['collection'][task];b=m['rgb'][task]
    bench.append(f"{task.title()} & {a['successes']}/20 & {b['successes']}/30 & {pct(b['wilson_95'][0])}--{pct(b['wilson_95'][1])}\\\\")
bench += [r'\bottomrule\end{tabular}\end{table}']
bench='\n'.join(bench)

bc=[r'\begin{table}[H]\centering\small',r'\caption{Held-out validation only: chunk MAE in native dataset coordinates.}',r'\begin{tabular}{lrrr}\toprule Task & Correct RGB & Shuffled RGB & Hold current\\\midrule']
for task in ['lift','stack','sort']:
    s=m['real_bc'][task]
    bc.append(f"{task.title()} & {s['correct_rgb']['chunk_mae_native']:.3f} & {s['shuffled_rgb']['chunk_mae_native']:.3f} & {s['hold_current_chunk_mae_native']:.3f}\\\\")
bc += [r'\bottomrule\end{tabular}\end{table}',r'Shuffling RGB increases error, supporting image dependence in this validation setting. These are not physical rollout results.']
bc='\n'.join(bc)

custom=[r'\begin{table}[H]\centering\small',r'\caption{Ordered obstacle sorting, 20 matched seeds.}',r'\begin{tabular}{lrrr}\toprule Method & Successes & Mean seconds & Joint path (rad)\\\midrule']
for key,label in [('custom_baseline','Fixed 10.5 cm'),('custom_safe_baseline','Fixed safe 19 cm'),('custom_method','RGB size clearance')]:
    s=m['custom'][key]
    custom.append(f"{label} & {s['successes']}/20 & {s['mean_seconds_simulated']:.2f} & {s['mean_target_joint_path_l1_rad']:.2f}\\\\")
custom += [r'\bottomrule\end{tabular}\end{table}']
h=m['custom']['height_estimation']
custom.append(f"Barrier-height MAE is {h['mae_m']*1000:.1f}\\,mm, with maximum {h['max_error_m']*1000:.1f}\\,mm. The true heights are replayed only as offline audit labels, never policy input.")
groups=m['custom']['prompt_groups']
custom.append('Requested-order groups: '+', '.join(f"{name.replace('_',' ')} {g['successes']}/{g['episodes']}" for name,g in groups.items())+'.')
for key,label in [('custom_baseline','low baseline'),('custom_safe_baseline','conservative baseline')]:
    p=m['custom'][key]['paired_vs_method']
    custom.append(f"Against the {label}, method-only successes/baseline-only successes are {p['method_only_successes']}/{p['baseline_only_successes']} (two-sided exact paired $p={p['exact_mcnemar_two_sided_p']:.4f}$).")
safe=m['custom']['custom_safe_baseline'];method=m['custom']['custom_method']
time_gain=100*(1-method['mean_seconds_simulated']/safe['mean_seconds_simulated'])
path_gain=100*(1-method['mean_target_joint_path_l1_rad']/safe['mean_target_joint_path_l1_rad'])
custom.append(f"Relative to fixed 19 cm, the observed mean simulated episode is {time_gain:.1f}\\% shorter and target-joint path is {path_gain:.1f}\\% smaller. The one-trial success difference is not statistically significant; these are descriptive efficiency differences, not energy measurements.")
custom='\n'.join(custom)

fail=[]
for task in ['lift','stack','sort']:
    seeds=m['rgb'][task]['failure_seeds']
    if seeds:fail.append(f"{task.title()} held-out failures occur at seeds {', '.join(map(str,seeds))}; all corresponding videos and trajectory logs are retained.")
    else:fail.append(f"No {task.title()} failures occurred in its 30 nominal held-out trials. This does not imply a zero failure probability outside the tested distribution.")
fail.append(r'Development videos retain the initial Stack release/centering failure. Separately labeled calibration-offset stress rollouts provide failure evidence under a changed grasp-frame calibration; they are excluded from nominal success denominators.')
fail.append(r'Custom baseline videos show obstacle/approach failures; full saved state/action/position traces permit checking the phase in which an object is lost. Failure categories inferred from trajectories are distinguished from direct contact measurements.')
fail='\n\n'.join(fail)

body=(reports/'technical_body.tex').read_text()
for key,value in [('benchmark_results',bench),('bc_results',bc),('custom_results',custom),('failure_analysis',fail)]:
    body=body.replace('\\input{generated_'+key+'.tex}',value)
base=(reports/'template/vitasy_report.tex').read_text()
base=base.replace('Report Title','SO-101 Physical Benchmarks: Technical Snapshot')
base=base.replace('\\begin{document}','\\clubpenalty=10000\n\\widowpenalty=10000\n\\begin{document}')
start=base.index('% Use the headings')
technical=base[:start]+body+'\n\\end{document}\n'
(reports/'technical_report.tex').write_text(technical)

rows=[]
for task in ['lift','stack','sort']:
    a=m['collection'][task];b=m['rgb'][task]
    rows.append(f"{task.title()} & {a['successes']}/20 & {b['successes']}/30 ({pct(b['wilson_95'][0])}--{pct(b['wilson_95'][1])})\\\\")
c=m['custom']['custom_method'];lo=m['custom']['custom_baseline'];hi=m['custom']['custom_safe_baseline']
mid=r'''\begin{center}\small
\begin{tabular}{lrr}\toprule Task & Expert collection & Held-out RGB\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{center}
'''+f"All attempts counted; RGB parentheses give Wilson 95\\% intervals. Ordered barrier sorting: RGB size {c['successes']}/20, fixed low {lo['successes']}/20, fixed high {hi['successes']}/20 on paired seeds. Failure videos accompany the technical record."
midtemplate=(reports/'template/midterm_source.tex').read_text()
(reports/'midterm.tex').write_text(midtemplate.replace(r'\input{generated_midterm_results.tex}',mid))

for name in ['midterm','technical_report']:
    for _ in range(2):
        result=subprocess.run(['xelatex','-disable-installer','-disable-write18','-interaction=nonstopmode','-halt-on-error',name+'.tex'],cwd=reports,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (reports/(name+'_compile.log')).write_text(result.stdout)
        if result.returncode:raise RuntimeError(result.stdout[-5000:])
    doc=pymupdf.open(reports/(name+'.pdf'))
    if name=='midterm' and len(doc)>2:raise AssertionError('Midterm exceeds two pages')
    dest=reports/'rendered'/name;dest.mkdir(parents=True,exist_ok=True)
    for i,page in enumerate(doc):page.get_pixmap(matrix=pymupdf.Matrix(1.4,1.4)).save(dest/f'page_{i+1}.png')
    print(name,len(doc),'pages',flush=True)
