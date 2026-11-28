"""Course-interface adapter. It does not connect to or move hardware.

Both get_action/get_actions names are supported. Ambiguous dual 6-D state is
rejected. A deployment manifest must explicitly select units/calibration.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from .policy import RGBPolicy,PolicyConfig,JointPlanner


@dataclass
class AdapterConfig:
    backend: str = 'real_bc'
    checkpoint_root: str = 'artifacts/real_bc'
    action_horizon: int = 16
    host_hz: float = 30.
    state_layout: str = 'auto'
    units: str = 'dataset_native'
    # Native coordinate step limit; onsite calibration must confirm its meaning.
    max_delta_per_tick: float = 2.
    calibration_verified: bool = False
    device: str = 'cpu'


class CoursePolicy:
    def __init__(self,config=None):
        self.config=config or AdapterConfig()
        self.models={};self.reset()

    def reset(self,**kwargs):
        for model in getattr(self,'models',{}).values():model.reset()

    def _canonical(self,observation):
        task=JointPlanner.parse_task(observation['prompt'])
        dual=task in ('sort','ordered_sort')
        states=observation['state'];dim=12 if dual else 6
        if 'arm' in states:
            state=np.asarray(states['arm'],np.float32)
        elif dual and 'left_arm' in states and 'right_arm' in states:
            state=np.r_[states['left_arm'],states['right_arm']].astype(np.float32)
        elif not dual and 'right_arm' in states:
            state=np.asarray(states['right_arm'],np.float32)
        else:
            raise ValueError('Missing unambiguous joint state: expected arm or explicit left_arm/right_arm')
        if state.shape!=(dim,):
            raise ValueError(f'{task} requires {dim} state values. The official dual example has an unresolved 6-D state; supply actual left/right state.')
        if not np.isfinite(state).all():raise ValueError('Non-finite proprioception')
        images=observation['images']
        names=['front','left_wrist','right_wrist'] if dual else ['front','wrist']
        for name in names:
            if name not in images:raise ValueError('Missing RGB camera '+name)
            im=np.asarray(images[name])
            if im.ndim!=3 or im.shape[-1]!=3 or im.dtype!=np.uint8:raise ValueError(f'{name} must be HxWx3 uint8 RGB')
        return task,{'prompt':observation['prompt'],'images':{k:images[k] for k in names},'state':{'arm':state}}

    def get_action(self,observation):
        task,obs=self._canonical(observation)
        c=self.config
        if task not in self.models:
            if c.backend=='real_bc':
                if c.units!='dataset_native':raise ValueError('BC checkpoint requires dataset_native units; configure a verified external calibration map')
                if task=='ordered_sort':raise ValueError('No real-data checkpoint for custom task')
                from .bc import RealBCPolicy
                self.models[task]=RealBCPolicy(Path(c.checkpoint_root)/task/'best.pt',c.device)
            elif c.backend=='rgb_sim':
                if c.units!='radians':raise ValueError('RGB geometric simulation policy requires radians')
                self.models[task]=RGBPolicy(PolicyConfig(action_horizon=c.action_horizon))
            else:raise ValueError(c.backend)
        model=self.models[task]
        raw=model.get_action(obs)
        if c.backend=='real_bc':
            # Cached real demonstrations were sampled at 10 Hz. Resample their
            # target chunk to the host rate, rather than executing it too fast.
            src=np.arange(len(raw))/10.
            dst=np.arange(c.action_horizon)/c.host_hz
            actions=np.stack([np.interp(dst,src,raw[:,j]) for j in range(raw.shape[1])],axis=-1)
        else:
            actions=raw
        previous=obs['state']['arm'].copy()
        guarded=[]
        for target in actions:
            previous=previous+np.clip(target-previous,-c.max_delta_per_tick,c.max_delta_per_tick)
            guarded.append(previous.copy())
        result=np.asarray(guarded,dtype=np.float32)
        if not np.isfinite(result).all():raise ValueError('Policy produced invalid actions')
        return result

    get_actions=get_action

    def hardware_readiness(self):
        return {'calibration_verified':self.config.calibration_verified,
                'hardware_driver_included':False,'physical_trials_performed':0,
                'status':'candidate_only; on-site mapping and closed-loop evaluation required'}
