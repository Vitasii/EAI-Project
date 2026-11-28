"""Audit finalized data/video contracts and the read-only document boundary."""
from pathlib import Path
import sys,json,hashlib,platform
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
import torch
from eai.kinematics import Kinematics
from eai.env import SO101Env,EnvConfig

root=Path(__file__).resolve().parents[1]
before=json.loads((root/'artifacts/doc_manifest_before.json').read_text())
if (root/'doc').is_dir():
    after={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'doc').rglob('*')) if p.is_file()}
    changed=[p for p in set(before)|set(after) if before.get(p)!=after.get(p)]
    assert not changed,changed
    (root/'artifacts/doc_integrity.json').write_text(json.dumps({'identical':True,'file_count':len(after),'changed_files':changed,'sha256':after},indent=2))
    doc_status='All original files and file set match the initial manifest in this checkout'
else:
    doc_status='Original doc directory intentionally not in compact ZIP; only the carried original integrity report is available, no new live doc comparison claimed'

audit={}
k=Kinematics()
for folder in ['collection','eval_rgb','custom_baseline','custom_safe_baseline','custom_method','stress_calibration']:
    total=0;frames=0;missing=[];maxjump=0.;dual_checked=0
    for log in sorted((root/'artifacts'/folder).glob('*/episodes.jsonl')):
        task=log.parent.name
        config=json.loads((log.parent/'run_config.json').read_text())
        for name,digest in config['source_sha256'].items():
            portable_name=Path(name.replace('\\','/'))
            frozen=root/'artifacts/evaluated_source'/portable_name
            assert hashlib.sha256(frozen.read_bytes()).hexdigest()==digest,('Evaluated snapshot changed',folder,task,name)
            current=hashlib.sha256((root/portable_name).read_bytes()).hexdigest()
            if current!=digest:
                assert portable_name.as_posix()=='eai/env.py',('Unexpected evaluated dependency change',name)
                replay=json.loads((root/'artifacts/audit/dual_grasp_revalidation.json').read_text())
                assert replay['all_outcomes_unchanged'] and replay['original_env_sha256']==digest and replay['current_env_sha256']==current
        rows=[json.loads(l) for l in log.read_text().splitlines()]
        for row in rows:
            data=np.load(log.parent/f"seed_{row['seed']}.npz")
            a=data['actions'];s=data['states'];obj=data['object_positions'];im=data['front_rgb_10hz']
            assert len(a)==len(s)==len(obj)==row['steps']
            assert len(im)==(len(a)+1)//2 and im.dtype==np.uint8
            assert np.isfinite(a).all() and np.isfinite(s).all() and np.isfinite(obj).all()
            assert a.shape[1] in [6,12]
            low=np.tile(k.lower,a.shape[1]//6);high=np.tile(k.upper,a.shape[1]//6)
            assert np.all(a>=low-1e-5) and np.all(a<=high+1e-5)
            if a.shape[1]==12:
                movement=np.abs(np.diff(a,axis=0)).sum(0)
                assert movement[:6].sum()>1 and movement[6:].sum()>1,'Both arms must actually be commanded'
                dual_checked+=1
            if len(obj)>1:maxjump=max(maxjump,float(np.linalg.norm(np.diff(obj,axis=0),axis=-1).max()))
            cap=cv2.VideoCapture(str(log.parent/f"seed_{row['seed']}.mp4"))
            assert cap.isOpened()
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));ok,frame=cap.read();cap.release()
            assert ok and count==(len(a)+1)//2
            assert frame.shape==(im.shape[1],im.shape[2]*2,3)
            total+=1;frames+=len(a)
    audit[folder]={'episodes':total,'control_transitions':frames,'dual_episodes_with_both_arms_active':dual_checked,'maximum_object_displacement_per_50ms_m':maxjump,'videos':'first frame decoded for every video; metadata frame counts and shapes match','arrays':'finite; action bounds and aligned state/action lengths checked'}
audit['doc_integrity']=doc_status
audit['frozen_source']='Every recorded module matches the delivered evaluated-source snapshot; active dependencies unchanged except the stricter Sort arm-history predicate, whose affected outcomes are physics-replay revalidated'
audit['hardware_trials']=0
env=SO101Env(EnvConfig(task='ordered_sort',width=160,height=120,wrist_images=False))
for seed in [2000,2001,2019]:
    env.reset(seed=seed);rng=np.random.default_rng(seed);rng.random(6)
    expected=float(rng.uniform(.07,.13));order=['red','green'] if rng.integers(2) else ['green','red']
    assert abs(env.barrier_height-expected)<1e-12 and env.required_order==order
env.close()
audit['custom_audit_labels']='RNG-replayed obstacle heights and requested orders match actual resets at seeds 2000, 2001, 2019'
audit['runtime']={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'opencv':cv2.__version__,'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
audit['checkpoint_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'artifacts/real_bc').glob('*/best.pt')}
(root/'artifacts/artifact_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
