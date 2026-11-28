from pathlib import Path
import subprocess,sys,json
ROOT=Path(__file__).resolve().parents[1]
interpreter=ROOT/'.simvenv/Scripts/python.exe';v1=ROOT/'work/package_audit/v1';foreign=ROOT/'work/package_audit/foreign_cwd'
results={}
for name,cwd in [('outside_package',foreign),('inside_package',v1)]:
    r=subprocess.run([str(interpreter),'-I',str(v1/'scripts/check_offline_deployment.py')],cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    assert r.returncode!=0
    results[name]={'exit_code':r.returncode,'last_error':r.stdout.strip().splitlines()[-1]}
(ROOT/'artifacts/audit/v1_negative_controls.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
