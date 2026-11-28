"""Portable, native-RGB, offline-only integration of models, adapter and logger."""
from pathlib import Path
import sys,json,time,tempfile
from dataclasses import replace,asdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from eai.host_adapter import DeploymentConfig,DeploymentPolicy
from eai.deploy import CoursePolicy,AdapterConfig
from eai.trials import TrialSession,RecordedCoursePolicy,summarize


def fails(callback):
    try:callback()
    except (ValueError,RuntimeError,KeyError):return
    raise AssertionError('Expected explicit rejection')


def main():
    torch.set_num_threads(4)
    out=ROOT/'artifacts/audit';out.mkdir(parents=True,exist_ok=True)
    cfg=DeploymentConfig(**json.loads((ROOT/'configs/onsite_deployment.json').read_text()))
    fixtures=ROOT/'artifacts/offline_fixtures';provenance=json.loads((fixtures/'provenance.json').read_text())
    observations={}
    for task in ('lift','stack','sort'):
        f=np.load(fixtures/f'{task}.npz')
        observations[task]={'images':{k:f[k] for k in f.files if k!='state'},'state':{'arm':f['state']},'prompt':task}
        assert all(im.shape==(480,640,3) for im in observations[task]['images'].values())
    report={'mode':'offline_only','actual_robot_trials':0,'fixture_provenance':'artifacts/offline_fixtures/provenance.json'}
    policy=DeploymentPolicy(cfg)
    legacy=CoursePolicy(AdapterConfig(checkpoint_root=str(ROOT/'artifacts/real_bc')))
    for task,obs in observations.items():
        actions=policy.get_action(obs);reference=legacy.get_action(obs)
        assert actions.shape==(16,12 if task=='sort' else 6)
        assert np.allclose(actions,reference,atol=2e-5)
        assert np.array_equal(actions,policy.get_actions(obs))
        timings=[]
        for _ in range(5):
            start=time.perf_counter();policy.get_action(obs);timings.append((time.perf_counter()-start)*1000)
        names=list(obs['images']);aliases={n:'sensor_'+n for n in names}
        state=obs['state']['arm'];split={'right_arm':state[-6:]}
        if task=='sort':split['left_arm']=state[:6]
        mapped={'images':{aliases[k]:v for k,v in obs['images'].items()},'state':split,'prompt':task}
        explicit=DeploymentPolicy(replace(cfg,state_layout='split',camera_map=aliases))
        assert np.allclose(actions,explicit.get_action(mapped),atol=2e-5)
        fails(lambda:DeploymentPolicy(replace(cfg,state_layout='arm')).get_action({'images':obs['images'],'state':split,'prompt':task}))
        report[task]={'fixture_episode':provenance[task]['episode_id'],'shape':list(actions.shape),'median_inference_ms_native_480x640':float(np.median(timings)),
                      'camera_alias_and_split_state':'passed','original_adapter_output_equivalence_atol':2e-5,'readiness':policy.hardware_readiness(task)}
    for change in [dict(host_hz=0),dict(host_hz=float('nan')),dict(max_delta_per_tick=-1),dict(action_horizon=0),dict(state_layout='ignored')]:
        fails(lambda change=change:DeploymentPolicy(replace(cfg,**change)))
    fails(lambda:policy.get_action({**observations['sort'],'state':{'arm':np.zeros(6,np.float32)}}))
    fails(lambda:policy.assert_hardware_ready('lift'))

    # Arithmetic conversion test only. This is explicitly not actual calibration.
    conventions={'verified':True,'purpose':'offline_test_only','calibration_id':'SYNTHETIC_ARITHMETIC_TEST','host_units':'offline_test_coordinates','tasks':{}}
    for task,obs in observations.items():
        dim=len(obs['state']['arm']);index=np.arange(dim)[::-1];scale=np.linspace(.5,1.5,dim);offset=np.linspace(-2,2,dim)
        conventions['tasks'][task]={'host_joint_names':[f'test_host_{i}' for i in range(dim)],'dataset_joint_names':provenance[task]['joint_names'],
                                  'dataset_from_host_indices':index.tolist(),'host_to_dataset_scale':scale.tolist(),'host_to_dataset_offset':offset.tolist(),
                                  'host_lower':[-1000.]*dim,'host_upper':[1000.]*dim}
    mapping=out/'synthetic_joint_convention.json';mapping.write_text(json.dumps(conventions,indent=2))
    mapped_config=replace(cfg,joint_convention_file=str(mapping),units='offline_test_coordinates',calibration_verified=True,camera_mapping_verified=True,max_delta_per_tick=.1)
    converted=DeploymentPolicy(mapped_config)
    raw=CoursePolicy(AdapterConfig(checkpoint_root=str(ROOT/'artifacts/real_bc'),max_delta_per_tick=float('inf')))
    for task,obs in observations.items():
        m=conventions['tasks'][task];index=np.array(m['dataset_from_host_indices']);scale=np.array(m['host_to_dataset_scale']);offset=np.array(m['host_to_dataset_offset'])
        host=np.empty_like(scale);host[index]=(obs['state']['arm']-offset)/scale
        target_native=raw.get_action(obs);target_host=np.empty_like(target_native,dtype=float);target_host[:,index]=(target_native-offset)/scale
        expected=[];previous=host.copy()
        for target in target_host:
            previous=previous+np.clip(target-previous,-.1,.1);expected.append(previous.copy())
        actual=converted.get_action({**obs,'state':{'arm':host}})
        assert np.allclose(actual,expected,atol=3e-5)
        fails(lambda task=task:converted.assert_hardware_ready(task))
    invalid=json.loads(json.dumps(conventions));invalid['verified']=False
    bad=out/'unverified_joint_convention.json';bad.write_text(json.dumps(invalid))
    fails(lambda:DeploymentPolicy(replace(mapped_config,joint_convention_file=str(bad))))
    report['joint_conversion']='permutation, per-joint scale/offset and host-unit step guard match independent arithmetic; synthetic convention rejected for real mode'
    tight=json.loads(json.dumps(conventions))
    for task,obs in observations.items():
        m=tight['tasks'][task];index=np.array(m['dataset_from_host_indices']);scale=np.array(m['host_to_dataset_scale']);offset=np.array(m['host_to_dataset_offset'])
        host=np.empty_like(scale);host[index]=(obs['state']['arm']-offset)/scale
        m['host_lower']=(host-.02).tolist();m['host_upper']=(host+.02).tolist()
    tight_path=out/'tight_limits_test_convention.json';tight_path.write_text(json.dumps(tight,indent=2))
    bounded=DeploymentPolicy(replace(mapped_config,joint_convention_file=str(tight_path)))
    for task,obs in observations.items():
        m=tight['tasks'][task];host=(np.array(m['host_lower'])+np.array(m['host_upper']))/2
        actions=bounded.get_action({**obs,'state':{'arm':host}})
        assert np.all(actions>=np.array(m['host_lower'])-1e-5) and np.all(actions<=np.array(m['host_upper'])+1e-5)
        fails(lambda task=task,obs=obs,host=host:bounded.get_action({**obs,'state':{'arm':host+.1}}))
    overridden=DeploymentPolicy(replace(cfg,task_override='lift'))
    assert np.allclose(overridden.get_action({**observations['lift'],'prompt':'把红方块抬起来'}),policy.get_action(observations['lift']),atol=2e-5)
    report['absolute_limits_and_task_override']='tight host limits, out-of-range state rejection, explicit task override passed'

    session_dir=Path(tempfile.mkdtemp(prefix='session_parent_',dir=out))/'offline_session'
    session=TrialSession.create(session_dir,cfg,'offline')
    evidence=session_dir/'offline_test_evidence.json'
    evidence.write_text(json.dumps({'mode':'offline','meaning':'Synthetic outcome labels test the recorder only; no physical execution'}))
    for task,result in [('lift','success'),('stack','failure'),('sort','timeout'),('lift','aborted')]:
        tid=session.begin(task,'Saved official held-out frame; no robot and no environment step')
        wrapper=RecordedCoursePolicy(cfg,session,tid)
        original_hz=wrapper.policy.config.host_hz;wrapper.policy.config.host_hz=29.
        fails(lambda:wrapper.get_action(observations[task]))
        wrapper.policy.config.host_hz=original_hz
        a=wrapper.get_action(observations[task]);b=wrapper.get_actions(observations[task]);assert np.array_equal(a,b)
        session.finish(tid,result,[evidence],'Offline recorder test outcome; not a task evaluation')
        fails(lambda tid=tid:session.finish(tid,'success',[evidence],'Must not overwrite an existing result'))
    pending=session.begin('sort','Pending-trial denominator test, offline only')
    status=summarize([session_dir]);assert status['totals_by_mode']['offline']['pending']==1
    fails(lambda:session.begin('lift','No second active trial'))
    session.finish(pending,'aborted',[evidence],'Close the offline pending-trial test')
    status=summarize([session_dir]);assert status['totals_by_mode']['real']=={'started':0,'completed':0,'pending':0}
    assert status['totals_by_mode']['offline']['completed']==5
    fails(lambda:TrialSession.create(session_dir.parent/'rejected_real',cfg,'real'))
    first_finish=next(e for e in session.events() if e['event']=='finish')
    stored_evidence=session_dir/first_finish['evidence'][0]['path'];original_bytes=stored_evidence.read_bytes()
    stored_evidence.write_bytes(b'OFFLINE_TAMPER_TEST')
    fails(lambda:summarize([session_dir]))
    stored_evidence.write_bytes(original_bytes)
    (out/'trial_summary_offline.json').write_text(json.dumps(status,indent=2))
    report['trial_recording']={'offline_session':str(session_dir.relative_to(ROOT)).replace('\\','/'),'offline_completed':5,'real_started':0,
                               'checks':['mode separation','model/config hashes','RGB/state/action traces','evidence copies/hashes and tamper rejection','config mutation rejection','immutable results','pending trials','aborted attempts in denominator','real context rejection']}
    (out/'deployment_integration.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
