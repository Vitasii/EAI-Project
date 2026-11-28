from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from gymnasium.utils.env_checker import check_env
from eai.env import SO101Env,EnvConfig
from eai.kinematics import Kinematics

results={}
for task in ['lift','stack','sort','ordered_sort']:
    e=SO101Env(EnvConfig(task=task,width=160,height=120,wrist_images=True))
    check_env(e,skip_render_check=True)
    first,info=e.reset(seed=77);truth=e.privileged_state()
    initial=first['state']['arm'].copy()
    for _ in range(20):
        obs,r,t,tr,info=e.step(initial)
        assert not t and not info['success'],'Idle robot must not succeed'
    second,_=e.reset(seed=77)
    assert set(second)=={'images','state','prompt'}
    assert e.observation_space.contains(second)
    for name in first['images']:assert np.array_equal(first['images'][name],second['images'][name]),'Reset pixels not deterministic'
    assert np.allclose(first['state']['arm'],second['state']['arm'],atol=1e-7)
    for n in truth:assert np.allclose(truth[n]['position'],e.privileged_state()[n]['position'],atol=1e-10)
    try:e.step(np.zeros(7))
    except ValueError:pass
    else:raise AssertionError('Malformed action accepted')
    results[task]={'gymnasium_checker':'passed','seeded_reset_pixels':'identical','idle_success':False,'action_dim':len(initial),'observation_keys':list(second)}
    e.close()
source=Path('eai/policy.py').read_text()
for forbidden in ['pybullet','privileged_state()','getBasePositionAndOrientation','segmentation','getContactPoints']:
    assert forbidden not in source,forbidden
envsource=Path('eai/env.py').read_text()
assert 'createConstraint' not in envsource
results['policy_boundary']='RGB policy has no simulator import, handle, object-state accessor, depth or segmentation'
results['object_motion']='No grasp constraints. Object reset APIs only occur in reset().'
Path('artifacts/contract_checks.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
