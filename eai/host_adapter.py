"""Audited host adapter; no robot connection or actuator driver.

The original deploy.py remains frozen with the evaluated source. This adapter
adds explicit paths, camera/state mapping and a verified affine joint convention.
"""
from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np
from .deploy import CoursePolicy, AdapterConfig
from .policy import JointPlanner

ROOT=Path(__file__).resolve().parents[1]


@dataclass
class DeploymentConfig:
    backend: str = 'real_bc'
    checkpoint_root: str = 'artifacts/real_bc'
    action_horizon: int = 16
    host_hz: float = 30.
    state_layout: str = 'auto'  # auto, arm, split
    units: str = 'dataset_native'
    max_delta_per_tick: float = 2.
    calibration_verified: bool = False
    camera_mapping_verified: bool = False
    camera_map: dict = field(default_factory=dict)  # canonical name -> supplied key
    joint_convention_file: str | None = None
    task_override: str | None = None
    device: str = 'cpu'


def project_path(value):
    p=Path(value)
    return p.resolve() if p.is_absolute() else (ROOT/p).resolve()


class DeploymentPolicy:
    def __init__(self,config=None):
        self.config=config or DeploymentConfig()
        c=self.config
        if c.backend not in ('real_bc','rgb_sim'):raise ValueError('Unsupported backend')
        if c.state_layout not in ('auto','arm','split'):raise ValueError('state_layout must be auto, arm or split')
        if not isinstance(c.action_horizon,int) or c.action_horizon<1:raise ValueError('Invalid action_horizon')
        for name in ('host_hz','max_delta_per_tick'):
            if not np.isfinite(getattr(c,name)) or getattr(c,name)<=0:raise ValueError('Invalid '+name)
        if c.task_override not in (None,'lift','stack','sort'):raise ValueError('Invalid task_override')
        self.convention=None
        if c.joint_convention_file:
            self.convention=json.loads(project_path(c.joint_convention_file).read_text())
            if not self.convention.get('verified') or not c.calibration_verified:
                raise ValueError('A supplied joint convention must be explicitly verified')
            if self.convention.get('host_units')!=c.units:raise ValueError('Host units do not match convention')
        elif c.units!=('dataset_native' if c.backend=='real_bc' else 'radians'):
            raise ValueError('Units require an explicit verified joint convention; no conversion is guessed')
        if c.backend=='rgb_sim' and self.convention:raise ValueError('Host convention is currently supported for real_bc only')
        self.inner=CoursePolicy(AdapterConfig(backend=c.backend,checkpoint_root=str(project_path(c.checkpoint_root)),
                 action_horizon=c.action_horizon,host_hz=c.host_hz,units='dataset_native' if c.backend=='real_bc' else 'radians',
                 max_delta_per_tick=float('inf'),device=c.device))

    def reset(self,**kwargs):self.inner.reset(**kwargs)

    def task(self,prompt):return self.config.task_override or JointPlanner.parse_task(prompt)

    def _public(self,obs):
        task=self.task(obs['prompt']);dual=task in ('sort','ordered_sort');dim=12 if dual else 6
        st=obs['state'];layout=self.config.state_layout
        if layout in ('auto','arm') and 'arm' in st:state=np.asarray(st['arm'],np.float32)
        elif layout in ('auto','split') and 'right_arm' in st:
            if dual:
                if 'left_arm' not in st:raise ValueError('Missing left_arm')
                state=np.r_[st['left_arm'],st['right_arm']].astype(np.float32)
            else:state=np.asarray(st['right_arm'],np.float32)
        else:raise ValueError('Observation does not match configured state_layout')
        if state.shape!=(dim,) or not np.isfinite(state).all():raise ValueError(f'{task} requires finite {dim}-D joint state')
        names=['front','left_wrist','right_wrist'] if dual else ['front','wrist']
        if len({self.config.camera_map.get(n,n) for n in names})!=len(names):
            raise ValueError('Different required cameras cannot map to the same observation key')
        images={}
        for name in names:
            key=self.config.camera_map.get(name,name)
            if key not in obs['images']:raise ValueError(f'Missing camera {name}, configured source {key}')
            image=np.asarray(obs['images'][key])
            if image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<1 or image.dtype!=np.uint8:
                raise ValueError(f'{key} must be nonempty uint8 RGB')
            images[name]=image
        prompt=task if self.config.task_override else obs['prompt']
        return task,{'images':images,'state':{'arm':state},'prompt':prompt}

    def _mapping(self,task,dim):
        if self.convention is None:return None
        m=self.convention['tasks'][task]
        raw_index=np.asarray(m['dataset_from_host_indices'])
        index=np.asarray(m['dataset_from_host_indices'],int)
        scale=np.asarray(m['host_to_dataset_scale'],float);offset=np.asarray(m['host_to_dataset_offset'],float)
        low=np.asarray(m['host_lower'],float);high=np.asarray(m['host_upper'],float)
        if index.shape!=(dim,) or not np.array_equal(raw_index,index) or sorted(index.tolist())!=list(range(dim)):raise ValueError('Joint mapping is not a permutation')
        if any(x.shape!=(dim,) or not np.isfinite(x).all() for x in (scale,offset,low,high)):
            raise ValueError('Joint convention arrays must have one finite value per joint')
        if np.any(scale==0) or np.any(low>=high):raise ValueError('Invalid scale or absolute joint limits')
        if len(m['host_joint_names'])!=dim or len(set(m['host_joint_names']))!=dim:raise ValueError('Invalid host joint names')
        return m,index,scale,offset,low,high

    def get_action(self,observation):
        task,public=self._public(observation);host=public['state']['arm'].copy();dim=len(host)
        mapping=self._mapping(task,dim)
        if mapping:
            m,index,scale,offset,low,high=mapping
            if np.any(host<low) or np.any(host>high):raise ValueError('Measured host state is outside verified limits')
            public['state']['arm']=(host[index]*scale+offset).astype(np.float32)
        raw=self.inner.get_action(public)
        if mapping:
            actual=self.inner.models[task].meta['joint_names']
            if actual!=m['dataset_joint_names']:raise ValueError('Convention dataset joint order does not match checkpoint')
            targets=np.empty_like(raw,dtype=float);targets[:,index]=(raw-offset)/scale
        else:targets=raw
        previous=host.astype(float);guarded=[]
        for target in targets:
            if mapping:target=np.clip(target,low,high)
            previous=previous+np.clip(target-previous,-self.config.max_delta_per_tick,self.config.max_delta_per_tick)
            guarded.append(previous.copy())
        result=np.asarray(guarded,np.float32)
        if not np.isfinite(result).all():raise ValueError('Invalid model output')
        return result

    get_actions=get_action

    def hardware_readiness(self,task):
        blockers=[]
        if not self.config.calibration_verified or not self.convention:blockers.append('actual verified joint convention missing')
        if not self.config.camera_mapping_verified:blockers.append('actual camera mapping unverified')
        if self.convention and self.convention.get('purpose')=='offline_test_only':blockers.append('synthetic offline convention is not hardware calibration')
        if self.convention and not self.convention.get('calibration_id'):blockers.append('calibration identifier missing')
        if self.convention:
            self._mapping(task,12 if task=='sort' else 6)
        return {'ready_for_host_integration':not blockers,'blockers':blockers,'actuator_driver_included':False,'real_trials':0}

    def assert_hardware_ready(self,task):
        report=self.hardware_readiness(task)
        if report['blockers']:raise RuntimeError('; '.join(report['blockers']))
