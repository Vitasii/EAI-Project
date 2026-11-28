"""Append-only trial evidence for an external course host; never drives hardware."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, math, shutil, uuid
from dataclasses import asdict
import numpy as np
from .host_adapter import DeploymentPolicy, DeploymentConfig, project_path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()


class TrialSession:
    def __init__(self,directory):
        self.directory=Path(directory).resolve()
        self.metadata=json.loads((self.directory/'session.json').read_text())

    @classmethod
    def create(cls,directory,config,mode,hardware_context=None):
        if mode not in ('offline','real'):raise ValueError('Mode must be explicitly offline or real')
        if mode=='real':
            context=hardware_context or {}
            fields=['physical_robot_id','calibration_id','camera_mapping_id','operator']
            if context.get('verified_on_robot') is not True or any(not context.get(k) for k in fields):
                raise ValueError('Real mode requires actual on-site robot/calibration/camera/operator context')
        directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=False)
        cfg=asdict(config)
        checkpoints={}
        for task in ['lift','stack','sort']:
            p=project_path(config.checkpoint_root)/task/'best.pt'
            checkpoints[task]={'path':str(p),'sha256':sha(p)}
        convention=None
        if config.joint_convention_file:
            p=project_path(config.joint_convention_file)
            convention={'data':json.loads(p.read_text()),'sha256':sha(p)}
        effective={'adapter':cfg,'joint_convention_sha256':convention['sha256'] if convention else None,
                   'hardware_context':hardware_context if mode=='real' else None}
        data={'schema_version':1,'session_id':uuid.uuid4().hex,'created_utc':now(),'mode':mode,
              'config':cfg,'adapter_config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
              'config_sha256':hashlib.sha256(json.dumps(effective,sort_keys=True).encode()).hexdigest(),
              'checkpoints':checkpoints,'joint_convention':convention,'hardware_context':hardware_context,
              'meaning':'real outcomes are operator/host-attested, not independently hardware-verified by this software'}
        (directory/'session.json').write_text(json.dumps(data,indent=2))
        (directory/'events.jsonl').touch()
        return cls(directory)

    def events(self):return [json.loads(s) for s in (self.directory/'events.jsonl').read_text().splitlines() if s]

    def _append(self,event):
        event={**event,'timestamp_utc':now(),'mode':self.metadata['mode'],'session_id':self.metadata['session_id']}
        with (self.directory/'events.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(event)+'\n');f.flush()

    def trial(self,trial_id):
        events=[e for e in self.events() if e.get('trial_id')==trial_id]
        starts=[e for e in events if e['event']=='begin']
        if len(starts)!=1:raise ValueError('Unknown or duplicate trial ID')
        return starts[0],any(e['event']=='finish' for e in events)

    def begin(self,task,reset_description):
        if task not in ('lift','stack','sort') or not reset_description.strip():raise ValueError('Task and reset description required')
        events=self.events();started={e['trial_id'] for e in events if e['event']=='begin'};ended={e['trial_id'] for e in events if e['event']=='finish'}
        if started-ended:raise ValueError('Finish or abort the existing pending trial first')
        number=1+sum(e['event']=='begin' and e['task']==task for e in events)
        trial_id=f'{task}-{number:03d}-{uuid.uuid4().hex[:8]}'
        (self.directory/trial_id).mkdir()
        self._append({'event':'begin','trial_id':trial_id,'trial_number':number,'task':task,
                      'reset_description':reset_description,'checkpoint_sha256':self.metadata['checkpoints'][task]['sha256'],
                      'config_sha256':self.metadata['config_sha256']})
        return trial_id

    def record_step(self,trial_id,observation,actions,latency_ms):
        begin,finished=self.trial(trial_id)
        if finished:raise ValueError('Trial already finished')
        folder=self.directory/trial_id
        path=folder/'steps.jsonl'
        step=sum(1 for _ in path.open()) if path.exists() else 0
        images=observation['images'];image_records={}
        # Sparse full RGB snapshots plus every action/state call. This is chunk
        # invocation logging, not a claim that every target was executed.
        if step%5==0:
            safe={k:v for k,v in images.items() if k in ('front','wrist','left_wrist','right_wrist')}
            np.savez_compressed(folder/f'rgb_{step:04d}.npz',**safe)
            image_records={'file':f'{trial_id}/rgb_{step:04d}.npz','sha256':sha(folder/f'rgb_{step:04d}.npz')}
        record={'call_index':step,'timestamp_utc':now(),'mode':self.metadata['mode'],'task':begin['task'],
                'prompt':observation['prompt'],'state':np.asarray(observation['state']['arm']).tolist(),
                'target_joint_chunk':np.asarray(actions).tolist(),'inference_ms':latency_ms,
                'rgb':image_records,'execution_acknowledged':False}
        with path.open('a') as f:f.write(json.dumps(record)+'\n')

    def finish(self,trial_id,result,evidence,notes,confirmed_on_robot=False):
        begin,finished=self.trial(trial_id)
        if finished:raise ValueError('A completed trial cannot be overwritten')
        if result not in ('success','failure','timeout','aborted'):raise ValueError('Invalid outcome')
        if self.metadata['mode']=='real' and not confirmed_on_robot:
            raise ValueError('Real outcome requires explicit on-robot attestation')
        if not notes.strip() or not evidence:raise ValueError('Outcome notes and actual evidence files are required')
        stored=[]
        for i,value in enumerate(evidence):
            source=Path(value).resolve()
            if not source.is_file() or source.stat().st_size==0:raise ValueError('Evidence must be a nonempty existing file')
            target=self.directory/trial_id/f'evidence_{i+1}{source.suffix}'
            shutil.copy2(source,target)
            stored.append({'path':str(target.relative_to(self.directory)).replace('\\','/'),'sha256':sha(target),'bytes':target.stat().st_size})
        self._append({'event':'finish','trial_id':trial_id,'task':begin['task'],'result':result,
                      'notes':notes,'evidence':stored,'confirmed_on_robot':confirmed_on_robot if self.metadata['mode']=='real' else False,
                      'assessment':'operator_attested_real' if self.metadata['mode']=='real' else 'offline_test_outcome'})


def summarize(directories):
    groups={};totals={m:{'started':0,'completed':0,'pending':0} for m in ('real','offline')}
    for directory in directories:
        s=TrialSession(directory);events=s.events();starts={e['trial_id']:e for e in events if e['event']=='begin'}
        ends={e['trial_id']:e for e in events if e['event']=='finish'}
        if len(ends)!=sum(e['event']=='finish' for e in events):raise ValueError('Duplicate finish events')
        for trial_id,start in starts.items():
            mode=s.metadata['mode'];totals[mode]['started']+=1
            key='|'.join([mode,start['task'],start['checkpoint_sha256'],start['config_sha256']])
            group=groups.setdefault(key,{'mode':mode,'task':start['task'],'checkpoint_sha256':start['checkpoint_sha256'],
                    'config_sha256':start['config_sha256'],'started':0,'pending':0,'outcomes':{r:0 for r in ('success','failure','timeout','aborted')}})
            group['started']+=1
            if trial_id not in ends:group['pending']+=1;totals[mode]['pending']+=1;continue
            end=ends[trial_id]
            if mode=='real' and not end['confirmed_on_robot']:raise ValueError('Unattested real result')
            for e in end['evidence']:
                if sha(s.directory/e['path'])!=e['sha256']:raise ValueError('Evidence hash mismatch')
            group['outcomes'][end['result']]+=1;totals[mode]['completed']+=1
    for group in groups.values():
        n=sum(group['outcomes'].values());k=group['outcomes']['success'];group['completed_attempts']=n
        group['success_rate']=k/n if n else None
        if n:
            z=1.95996398454;d=1+z*z/n;mid=(k/n+z*z/(2*n))/d;half=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/d
            group['wilson_95']=[max(0,mid-half),min(1,mid+half)]
        else:group['wilson_95']=None
    return {'totals_by_mode':totals,'groups':list(groups.values()),
            'denominator':'all finished started trials including timeout and aborted; pending reported separately; no cross-mode or cross-model/config rate pooling',
            'real_evidence_status':'operator/host-attested only; software does not independently prove physical execution'}


class RecordedCoursePolicy:
    """Drop-in two-alias policy wrapper for the real course host's own driver."""
    def __init__(self,config,session,trial_id):
        self.policy=DeploymentPolicy(config);self.session=session;self.trial_id=trial_id
        self.begin,_=session.trial(trial_id)
        if asdict(config)!=session.metadata['config']:raise ValueError('Session and policy config differ')
        expected=session.metadata['joint_convention']
        if self.policy.convention!=(expected['data'] if expected else None):raise ValueError('Session and loaded joint convention differ')
        if session.metadata['mode']=='real':self.policy.assert_hardware_ready(self.begin['task'])

    def reset(self,**kwargs):self.policy.reset(**kwargs)

    def get_action(self,observation):
        import time
        if asdict(self.policy.config)!=self.session.metadata['config']:raise ValueError('Policy config changed during trial')
        expected=self.session.metadata['joint_convention']
        if self.policy.convention!=(expected['data'] if expected else None):raise ValueError('Joint convention changed during trial')
        task,public=self.policy._public(observation)
        if task!=self.begin['task']:raise ValueError('Prompt/task does not match active trial')
        start=time.perf_counter();actions=self.policy.get_action(observation);ms=(time.perf_counter()-start)*1000
        actual=project_path(self.policy.config.checkpoint_root)/task/'best.pt'
        if sha(actual)!=self.session.metadata['checkpoints'][task]['sha256']:raise ValueError('Checkpoint changed during session')
        public={**public,'prompt':observation['prompt']}
        self.session.record_step(self.trial_id,public,actions,ms)
        return actions

    get_actions=get_action
