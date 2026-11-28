from pathlib import Path
import sys, argparse, json, time, random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from eai.bc import ChunkBC


def train(task,steps,batch,seed):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root=Path('data/real_cache')/task
    meta=json.loads((root/'metadata.json').read_text())
    arrays=np.load(root/'arrays.npz')
    images=np.load(root/'images.npy',mmap_mode='r')
    s=arrays['states'].astype(np.float32);a=arrays['actions'].astype(np.float32)
    train_ids=np.flatnonzero(arrays['train_mask']);val_ids=np.flatnonzero(~arrays['train_mask'])
    state_mean=s[train_ids].mean(0);state_std=np.maximum(s[train_ids].std(0),1.)
    delta=a-s[:,None,:];delta_std=np.maximum(delta[train_ids].std((0,1)),1.)
    norm={'state_mean':state_mean,'state_std':state_std,'delta_std':delta_std}
    ns=(s-state_mean)/state_std;targets=delta/delta_std
    model=ChunkBC(images.shape[1],meta['action_dim'],meta['horizon']).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    rng=np.random.default_rng(seed)
    out=Path('artifacts/real_bc')/task;out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pt').exists():raise FileExistsError(out/'best.pt')
    best=float('inf');history=[];start=time.monotonic()
    def getbatch(ids,augment=False):
        x=torch.from_numpy(np.array(images[ids])).to(device,dtype=torch.float32).permute(0,1,4,2,3)/127.5-1
        if augment:
            factor=torch.empty((len(ids),1,1,1,1),device=device).uniform_(.85,1.15)
            x=(x*factor+torch.empty_like(factor).uniform_(-.08,.08)).clamp(-1,1)
        return x,torch.from_numpy(ns[ids]).to(device),torch.from_numpy(targets[ids]).to(device)
    for step in range(steps+1):
        if step%100==0 or step==steps:
            model.eval();errors=[];zero=[]
            with torch.inference_mode():
                for j in range(0,len(val_ids),128):
                    ids=val_ids[j:j+128];x,st,y=getbatch(ids)
                    pred=model(x,st)
                    errors.append(((pred-y).abs()*torch.from_numpy(delta_std).to(device)).cpu().numpy())
                    zero.append(np.abs(delta[ids]))
            err=np.concatenate(errors);baseline=np.concatenate(zero)
            val=float(err.mean());row={'step':step,'val_mae_native_units':val,'first_action_mae':float(err[:,0].mean()),
                                     'hold_current_mae':float(baseline.mean()),'elapsed_seconds':round(time.monotonic()-start,2)}
            history.append(row);print(task,json.dumps(row),flush=True)
            (out/'history.json').write_text(json.dumps(history,indent=2))
            if val<best:
                best=val
                torch.save({'model':model.state_dict(),'metadata':meta,'normalization':norm,'training':{'seed':seed,'step':step,'batch':batch,'optimizer':'AdamW','lr':3e-4},
                            'validation':row,'warning':'Offline errors only. No physical robot rollout has been performed.'},out/'best.pt')
            model.train()
        if step==steps:break
        ids=rng.choice(train_ids,batch,replace=True);x,st,y=getbatch(ids,True)
        pred=model(x,st);loss=torch.nn.functional.smooth_l1_loss(pred,y)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    (out/'summary.json').write_text(json.dumps({'best_val_mae_native_units':best,'steps':steps,'train_episodes':meta['train_episode_ids'],'val_episodes':meta['val_episode_ids'],
                                              'device':str(device),'physical_success_rate':None,'seed':seed},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tasks',nargs='+',default=['lift','stack','sort']);p.add_argument('--steps',type=int,default=1500);p.add_argument('--batch',type=int,default=64);p.add_argument('--seed',type=int,default=2026);args=p.parse_args()
    for task in args.tasks:train(task,args.steps,args.batch,args.seed)
