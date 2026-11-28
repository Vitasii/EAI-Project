"""Complete a preassigned Sort evaluation in independent seed batches.

The original sequential evaluator is stopped only after its 30 Stack episodes
are finalized and before it can begin the unneeded Sort task. No outcome-based
selection is performed. All three fixed Sort seed batches are included.
"""
from pathlib import Path
import sys,time,json,shutil,os,signal
import psutil

root=Path(__file__).resolve().parents[1]
pid=int(sys.argv[1]);proc=psutil.Process(pid)
command=' '.join(proc.cmdline())
assert '-m eai.evaluate' in command and 'artifacts/eval_rgb' in command and '--seed 1000' in command,command
summary_path=root/'artifacts/eval_rgb/summary.json'
while True:
    try:
        summary=json.loads(summary_path.read_text())
        if summary.get('stack',{}).get('episodes')==30:break
    except (FileNotFoundError,json.JSONDecodeError):pass
    time.sleep(.01)
proc.suspend()
pending=root/'artifacts/eval_rgb/sort'
if (pending/'episodes.jsonl').exists():
    proc.resume();raise RuntimeError('Sequential Sort already completed an episode; refusing to discard it')
proc.terminate()
print('Lift/Stack finalized. Sequential worker stopped before any completed Sort episode.',flush=True)
paths=[root/f'artifacts/eval_rgb_sort_batches/batch_{i}/sort' for i in range(3)]
while True:
    try:
        configs=[json.loads((p/'run_config.json').read_text()) for p in paths]
        rows=[[json.loads(l) for l in (p/'episodes.jsonl').read_text().splitlines()] for p in paths]
        done=all(len(r)==10 and (p/f"seed_{r[-1]['seed']}.npz").exists() and
                 json.loads((p.parent/'summary.json').read_text()).get('sort',{}).get('episodes')==10 for p,r in zip(paths,rows))
        if done:break
    except (FileNotFoundError,json.JSONDecodeError):pass
    time.sleep(2)
pending.mkdir(exist_ok=True)
allrows=sorted(sum(rows,[]),key=lambda r:r['seed'])
assert [r['seed'] for r in allrows]==list(range(1000,1030))
for i,(path,cfg,batch) in enumerate(zip(paths,configs,rows)):
    assert cfg['policy']==configs[0]['policy'] and cfg['env']==configs[0]['env']
    for r in batch:
        for ext in ['npz','mp4']:
            shutil.copy2(path/f"seed_{r['seed']}.{ext}",pending/f"seed_{r['seed']}.{ext}")
    shutil.copy2(path/'run_config.json',pending/f'run_config_batch_{i}.json')
(pending/'episodes.jsonl').write_text('\n'.join(json.dumps(r) for r in allrows)+'\n')
merged=dict(configs[0]);merged['seeds']=list(range(1000,1030));merged['seed_batches']=[c['seeds'] for c in configs]
merged['execution']='Three preassigned independent batches; every attempted seed included'
(pending/'run_config.json').write_text(json.dumps(merged,indent=2))
z=1.959963984540054;n=len(allrows);k=sum(r['success'] for r in allrows);d=1+z*z/n
import math
mid=(k/n+z*z/(2*n))/d;half=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/d
summary['sort']={'successes':k,'episodes':n,'success_rate':k/n,'wilson_95':[mid-half,mid+half],
                 'mean_steps':sum(r['steps'] for r in allrows)/n,'seeds':merged['seeds']}
summary_path.write_text(json.dumps(summary,indent=2))
print('Merged all 30 fixed Sort seeds.',flush=True)
