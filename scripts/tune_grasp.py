"""Development-only contact diagnostics on training seed 0."""
from pathlib import Path
import sys, json, itertools
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from eai.env import SO101Env,EnvConfig,PROMPTS
from eai.policy import StateExpert,PolicyConfig
from PIL import Image

e=SO101Env(EnvConfig(wrist_images=False,width=160,height=120,max_steps=180))
for offset,z in itertools.product([.015,.019,.023,.027],[.014,.020,.026]):
    # Skip image generation during expert tuning, not during RGB evaluation.
    e._obs=lambda:{'state':{'arm':e.joint_positions()},'prompt':PROMPTS['lift']}
    o,_=e.reset(seed=0)
    policy=StateExpert(PolicyConfig(grasp_offset=offset,pick_z=z))
    policy.initialize('lift',e.privileged_state(),o['state']['arm'])
    maxz=0.; contacts=[]
    for i in range(180):
        o,r,t,tr,info=e.step(policy.get_action(o)[0])
        maxz=max(maxz,e.privileged_state()['red']['position'][2])
        if i==82:
            contacts=[(ct[3],np.round(ct[5],4).tolist(),np.round(ct[7],3).tolist(),round(ct[9],3)) for a,cs in e._contacts('red') for ct in cs]
        if t or tr:break
    print(json.dumps({'offset':offset,'z':z,'success':info['success'],'max_z':maxz,'grasped':info['grasped'],'contacts':contacts}),flush=True)
e.close()
