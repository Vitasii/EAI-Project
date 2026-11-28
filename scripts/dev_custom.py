from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from eai.env import SO101Env,EnvConfig
from eai.policy import RGBPolicy,PolicyConfig

e=SO101Env(EnvConfig(task='ordered_sort',wrist_images=False,max_steps=700))
original=e._obs
for clearance in [.105,.16,.19]:
    for seed in range(5):
        e._obs=original
        obs,info=e.reset(seed=seed)
        policy=RGBPolicy(PolicyConfig(custom_clearance_z=clearance,custom_clearance_mode='fixed' if clearance==.105 else 'rgb_size'))
        action=policy.get_action(obs)[0]
        e._obs=lambda:{'state':{'arm':e.joint_positions()},'prompt':e.prompt}
        maxz={n:0. for n in e.cubes}
        for i in range(700):
            obs,r,t,tr,info=e.step(action)
            for n,v in e.privileged_state().items():maxz[n]=max(maxz[n],v['position'][2])
            if t or tr:break
            action=policy.get_action(obs)[0]
        print(json.dumps({'clearance':clearance,'seed':seed,'info':info,'barrier_height':e.barrier_height,'estimated':policy.diagnostics,'required_order':e.required_order,'order_valid':e.order_valid,'maxz':maxz,'final':{n:v['position'].tolist() for n,v in e.privileged_state().items()}}),flush=True)
e.close()
