"""Physics replay of affected saved actions; no policy retraining or new score run."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from eai.env import SO101Env,EnvConfig

records=[];negative_checked=False
for folder,task in [('collection','sort'),('eval_rgb','sort'),('custom_baseline','ordered_sort'),('custom_safe_baseline','ordered_sort'),('custom_method','ordered_sort'),('stress_calibration','sort')]:
    src=ROOT/'artifacts'/folder/task
    config=json.loads((src/'run_config.json').read_text())
    env=SO101Env(EnvConfig(**config['env']))
    # A replay has no policy image input: execute the exact saved target stream.
    # Skipping image generation changes no contacts or integration steps.
    env._obs=lambda:{'state':{'arm':env.joint_positions()},'prompt':env.prompt}
    for row in [json.loads(l) for l in (src/'episodes.jsonl').read_text().splitlines()]:
        data=np.load(src/f"seed_{row['seed']}.npz");env.reset(seed=row['seed']);delta=0.
        for i,action in enumerate(data['actions']):
            _,_,terminated,truncated,info=env.step(action)
            positions=np.stack([s['position'] for _,s in sorted(env.privileged_state().items())])
            delta=max(delta,float(np.abs(positions-data['object_positions'][i]).max()))
            if terminated or truncated:
                assert i+1==len(data['actions']),('Termination time changed',folder,row['seed'],i)
                break
        assert delta<1e-7,('Physical trace changed',folder,row['seed'],delta)
        assert info['success']==row['success'],('Success changed',folder,row['seed'])
        if info['success']:assert env.grasped_by_arms=={'left','right'}
        if info['success'] and not negative_checked:
            original=set(env.grasped_by_arms);env.grasped_by_arms={'right'}
            assert not env._predicate(),'One-arm-only history must fail the success predicate'
            env.grasped_by_arms=original;negative_checked=True
        records.append({'folder':folder,'task':task,'seed':row['seed'],'success':info['success'],
                        'both_arms_grasped':sorted(env.grasped_by_arms),'max_object_coordinate_delta_m':delta,
                        'steps':len(data['actions'])})
    env.close();print(folder,task,'revalidated',flush=True)
result={'method':'deterministic physics replay of saved joint targets; no new policy success-rate experiment',
        'current_env_sha256':hashlib.sha256((ROOT/'eai/env.py').read_bytes()).hexdigest(),
        'original_env_sha256':hashlib.sha256((ROOT/'artifacts/evaluated_source/eai/env.py').read_bytes()).hexdigest(),
        'episodes':len(records),'all_outcomes_unchanged':True,'single_arm_history_negative_test':negative_checked,'records':records}
(ROOT/'artifacts/audit/dual_grasp_revalidation.json').write_text(json.dumps(result,indent=2))
print('All affected dual-arm outcomes unchanged:',len(records),flush=True)
