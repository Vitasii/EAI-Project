"""Create/begin/finish/summarize explicit offline or on-robot trial sessions."""
from pathlib import Path
import sys,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from eai.trials import TrialSession,summarize
from eai.host_adapter import DeploymentConfig,project_path

p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
c=sub.add_parser('create');c.add_argument('--directory',required=True);c.add_argument('--mode',choices=['offline','real'],required=True);c.add_argument('--config',default='configs/onsite_deployment.json');c.add_argument('--hardware-context')
b=sub.add_parser('begin');b.add_argument('--directory',required=True);b.add_argument('--task',choices=['lift','stack','sort'],required=True);b.add_argument('--reset-description',required=True)
f=sub.add_parser('finish');f.add_argument('--directory',required=True);f.add_argument('--trial-id',required=True);f.add_argument('--result',choices=['success','failure','timeout','aborted'],required=True);f.add_argument('--evidence',nargs='+',required=True);f.add_argument('--notes',required=True);f.add_argument('--confirm-on-robot',action='store_true')
s=sub.add_parser('summary');s.add_argument('--directories',nargs='+',required=True);s.add_argument('--output')
a=p.parse_args()
if a.command=='create':
    config=DeploymentConfig(**json.loads(project_path(a.config).read_text()));context=json.loads(Path(a.hardware_context).read_text()) if a.hardware_context else None
    session=TrialSession.create(a.directory,config,a.mode,context);print(session.directory)
elif a.command=='begin':print(TrialSession(a.directory).begin(a.task,a.reset_description))
elif a.command=='finish':
    TrialSession(a.directory).finish(a.trial_id,a.result,a.evidence,a.notes,a.confirm_on_robot);print('Recorded; original event history retained')
else:
    result=summarize(a.directories);text=json.dumps(result,indent=2)
    if a.output:Path(a.output).write_text(text)
    print(text)
