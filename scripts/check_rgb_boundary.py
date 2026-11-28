"""Counterfactual image tests against the exact stored initial observations."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from eai.policy import RGBPolicy,PolicyConfig,DetectionError

cfg=PolicyConfig(**json.loads((ROOT/'configs/policy_frozen.json').read_text()));report={}
class ReadAudit(dict):
    def __init__(self,*args):super().__init__(*args);self.reads=[]
    def __getitem__(self,key):
        self.reads.append(key)
        if key not in ('images','state','prompt'):raise AssertionError('Privileged input access: '+key)
        return super().__getitem__(key)
for task in ['lift','stack','sort']:
    root=ROOT/'artifacts/eval_rgb'/task
    r=json.loads((root/'episodes.jsonl').read_text().splitlines()[0]);seed=r['seed'];data=np.load(root/f'seed_{seed}.npz')
    image=data['front_rgb_10hz'][0];state=data['states'][0]
    obs=ReadAudit({'images':{'front':image},'state':{'arm':state},'prompt':task,'object_positions':'FORBIDDEN','seed':'FORBIDDEN','info':'FORBIDDEN'})
    policy=RGBPolicy(cfg);original_action=policy.get_action(obs)
    for color,xy in policy.diagnostics['initial_xy'].items():assert np.allclose(xy,r['diagnostics']['initial_xy'][color],atol=1e-12)
    shifted=RGBPolicy(cfg);changed_action=shifted.get_action({'images':{'front':np.roll(image,8,axis=1)},'state':{'arm':state},'prompt':task})
    assert not np.allclose(original_action,changed_action,atol=1e-7),'RGB must influence the motor plan, not just diagnostics'
    expected=-8*(cfg.camera_height-cfg.top_height)/(image.shape[0]/(2*np.tan(np.deg2rad(cfg.camera_fovy/2))))
    deltas={}
    for color,xy in policy.diagnostics['initial_xy'].items():
        delta=np.array(shifted.diagnostics['initial_xy'][color])-xy
        assert np.allclose(delta,[0,expected],atol=1e-10);deltas[color]=delta.tolist()
    try:RGBPolicy(cfg).get_action({'images':{'front':np.zeros_like(image)},'state':{'arm':state},'prompt':task})
    except DetectionError:pass
    else:raise AssertionError('Blank RGB must not return a memorized reset answer')
    configs=[json.loads((ROOT/'artifacts'/folder/task/'run_config.json').read_text()) for folder in ['collection','eval_rgb']]
    assert configs[0]['policy_type']=='expert' and configs[1]['policy_type']=='rgb'
    assert set(configs[0]['seeds']).isdisjoint(configs[1]['seeds'])
    report[task]={'initial_estimate_matches_stored_run':True,'accessed_top_level_keys':sorted(set(obs.reads)),
                  '8_pixel_translation_world_deltas_m':deltas,'translated_rgb_changes_motor_plan':True,'blank_rgb_rejected':True,'expert_and_rgb_runs_separate':True}
(ROOT/'artifacts/audit/rgb_boundary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
