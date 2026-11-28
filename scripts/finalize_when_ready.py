"""Watch only this task's runs, then analyze and compile (no uploads)."""
from pathlib import Path
import json,time,subprocess,sys
root=Path(__file__).resolve().parents[1]
expected={'collection':{'lift':20,'stack':20,'sort':20},'eval_rgb':{'lift':30,'stack':30,'sort':30},
          'custom_baseline':{'ordered_sort':20},'custom_safe_baseline':{'ordered_sort':20},'custom_method':{'ordered_sort':20},
          'stress_calibration':{'lift':1,'stack':1,'sort':1}}
while True:
    ready=True
    for folder,tasks in expected.items():
        path=root/'artifacts'/folder/'summary.json'
        try:summary=json.loads(path.read_text())
        except (FileNotFoundError,json.JSONDecodeError):ready=False;break
        if any(summary.get(task,{}).get('episodes')!=n for task,n in tasks.items()):ready=False;break
    if ready:break
    time.sleep(5)
print('All planned physical rollouts complete. Building evidence and reports.',flush=True)
sim=root/'.simvenv/Scripts/python.exe'
jobs=[(sim,'scripts/analyze_results.py'),(sim,'scripts/make_figures.py'),(sim,'scripts/audit_artifacts.py'),
      (Path(sys.executable),'scripts/build_reports.py'),(Path(sys.executable),'scripts/update_progress.py')]
for interpreter,script in jobs:
    result=subprocess.run([str(interpreter),script],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (root/'work'/(Path(script).stem+'.log')).write_text(result.stdout)
    print(script,'exit',result.returncode,flush=True)
    if result.returncode:print(result.stdout[-6000:],flush=True);sys.exit(result.returncode)
print('Ready for visual report review. ZIP is built after that review.',flush=True)
