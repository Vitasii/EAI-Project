"""Offline diagnostic of RGB dependence, never a task success estimate."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from eai.bc import ChunkBC

torch.set_num_threads(4)
device='cuda' if torch.cuda.is_available() else 'cpu'
report={}
for task in ['lift','stack','sort']:
    root=Path('data/real_cache')/task
    ck=torch.load(Path('artifacts/real_bc')/task/'best.pt',map_location=device,weights_only=False)
    meta=ck['metadata'];norm=ck['normalization']
    model=ChunkBC(len(meta['view_keys']),meta['action_dim'],meta['horizon']).to(device)
    model.load_state_dict(ck['model']);model.eval()
    images=np.load(root/'images.npy',mmap_mode='r');arrays=np.load(root/'arrays.npz')
    ids=np.flatnonzero(~arrays['train_mask']);rng=np.random.default_rng(2026)
    shuffled=rng.permutation(ids)
    rows={}
    for mode in ['correct_rgb','shuffled_rgb','zero_rgb']:
        errors=[]
        with torch.inference_mode():
            for j in range(0,len(ids),128):
                selected=ids[j:j+128];imids=shuffled[j:j+128] if mode=='shuffled_rgb' else selected
                x=torch.from_numpy(np.array(images[imids])).to(device,dtype=torch.float32).permute(0,1,4,2,3)/127.5-1
                if mode=='zero_rgb':x.zero_()
                state=arrays['states'][selected]
                st=torch.from_numpy((state-norm['state_mean'])/norm['state_std']).to(device)
                pred=model(x,st).cpu().numpy()*norm['delta_std']+state[:,None,:]
                errors.append(np.abs(pred-arrays['actions'][selected]))
        error=np.concatenate(errors)
        rows[mode]={'chunk_mae_native':float(error.mean()),'first_action_mae_native':float(error[:,0].mean()),'samples':len(ids)}
    rows['hold_current_chunk_mae_native']=float(np.abs(arrays['actions'][ids]-arrays['states'][ids,None,:]).mean())
    report[task]=rows
report['interpretation']='Prediction errors on held-out validation episodes only; no robot rollout or success rate. RGB ablations diagnose image reliance.'
Path('artifacts/real_bc_ablation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
