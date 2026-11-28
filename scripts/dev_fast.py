"""Fast physics-only expert diagnostics (not the reported RGB evaluation)."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from eai.env import SO101Env,EnvConfig,PROMPTS
from eai.policy import StateExpert
import numpy as np

task=sys.argv[1] if len(sys.argv)>1 else 'stack'
e=SO101Env(EnvConfig(task=task,wrist_images=False,max_steps=500))
e._obs=lambda:{'state':{'arm':e.joint_positions()},'prompt':PROMPTS[task]}
for seed in range(10):
    obs,info=e.reset(seed=seed);pol=StateExpert();pol.initialize(task,e.privileged_state(),obs['state']['arm'])
    phase='';trace=[]
    for step in range(500):
        obs,r,t,tr,info=e.step(pol.get_action(obs)[0])
        if phase!=pol.phase:
            trace.append([step,pol.phase,{n:np.round(v['position'],4).tolist() for n,v in e.privileged_state().items()}])
            phase=pol.phase
        if t or tr:break
    print(json.dumps({'task':task,'seed':seed,'info':info,'trace':trace,'final':{n:v['position'].tolist() for n,v in e.privileged_state().items()}}),flush=True)
e.close()
