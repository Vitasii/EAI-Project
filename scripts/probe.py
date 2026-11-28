import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from eai.env import SO101Env,EnvConfig
from eai.policy import StateExpert
import pybullet as p

task=sys.argv[1] if len(sys.argv)>1 else 'lift'
e=SO101Env(EnvConfig(task=task,wrist_images=False,max_steps=500))
obs,info=e.reset(seed=0)
Image.fromarray(e.render()).save('work/probe_front.png')
Image.fromarray(e.overview()).save('work/probe_overview.png')
expert=StateExpert()
expert.initialize(task,e.privileged_state(),obs['state']['arm'])
phase=''
for i in range(200):
    action=expert.get_action(obs)[0]
    obs,r,t,tr,info=e.step(action)
    if phase!=expert.phase:
        print(i,expert.phase,{n:np.round(v['position'],4).tolist() for n,v in e.privileged_state().items()},info,
              'q',np.round(e.joint_positions(),3).tolist(),
              'contacts',[(a,[(ct[3],round(ct[9],3)) for ct in cs]) for a,cs in e._contacts('red')],flush=True)
        phase=expert.phase
    if i%10==0:
        Image.fromarray(e.overview()).save(f'work/probe_{task}_{i:03}.png')
    if i in [45,85,105]:
        Image.fromarray(e._camera([.4,-.4,.16],[.23,-.216,.025],[0,0,1],35)).save(f'work/close_{i}.png')
    if t or tr:
        print('DONE',info,flush=True)
        break
print('IK',expert.diagnostics)
e.close()
