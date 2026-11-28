"""Small package probe, run with -I and an explicitly supplied extracted root."""
from pathlib import Path
import sys,json
root=Path(sys.argv[1]).resolve();sys.path.insert(0,str(root))
import numpy as np
import eai.env as module
from eai.kinematics import URDF
from eai.env import SO101Env,EnvConfig
from eai.policy import RGBPolicy,PolicyConfig
assert Path(module.__file__).resolve().is_relative_to(root)
assert URDF.resolve().is_relative_to(root)
import xml.etree.ElementTree as ET
meshes=[(URDF.parent/m.get('filename')).resolve() for m in ET.parse(URDF).findall('.//mesh')]
assert all(p.is_file() and p.is_relative_to(root) for p in meshes)
report={'project_root':str(root),'interpreter':sys.executable,'cwd':str(Path.cwd()),'imported_env':module.__file__,'checks':{}}
report['all_urdf_meshes_inside_package']=len(meshes)
report['dependency_paths']={name:__import__(name).__file__ for name in ('numpy','scipy','cv2','pybullet')}
report['system_site_packages_enabled']='include-system-site-packages = true' in (Path(sys.prefix)/'pyvenv.cfg').read_text().lower() if (Path(sys.prefix)/'pyvenv.cfg').exists() else None
for task in ['lift','stack','sort']:
    env=SO101Env(EnvConfig(task=task,wrist_images=False));obs,_=env.reset(seed=77)
    policy=RGBPolicy(PolicyConfig());actions=policy.get_action(obs)
    assert actions.shape==(1,12 if task=='sort' else 6)
    for _ in range(3):obs,_,_,_,_=env.step(actions[0])
    report['checks'][task]={'reset_and_three_physics_steps':True,'shape':list(actions.shape)}
    env.close()
try:
    from eai.host_adapter import DeploymentPolicy
    config=DeploymentPolicy().config
    for task in ['lift','stack','sort']:
        values=np.load(root/f'artifacts/offline_fixtures/{task}.npz')
        obs={'images':{k:values[k] for k in values.files if k!='state'},'state':{'arm':values['state']},'prompt':task}
        actions=DeploymentPolicy().get_action(obs)
        assert actions.shape==(16,12 if task=='sort' else 6)
    report['native_rgb_checkpoints']='all three inferred outside package cwd'
except ModuleNotFoundError as error:
    report['native_rgb_checkpoints']='not tested by this minimal interpreter: '+str(error)
    if error.name not in ('torch','eai.host_adapter'):raise
Path(sys.argv[2]).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
