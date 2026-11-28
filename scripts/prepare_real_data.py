"""Audit official LeRobot v3 data and cache 10 Hz multiview RGB samples.

The 80/20 split is by episode; future action chunks are clamped to the same
episode. Video timestamps are read from the episode metadata, not guessed.
"""
from pathlib import Path
import json, argparse
import numpy as np
import pandas as pd
import cv2


def prepare(task,root,cache,stride=3,horizon=8):
    src=root/task
    out=cache/task
    out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((src/'meta/info.json').read_text())
    episodes=pd.concat([pd.read_parquet(p) for p in sorted((src/'meta/episodes').rglob('*.parquet'))],ignore_index=True)
    rows=pd.concat([pd.read_parquet(p) for p in sorted((src/'data').rglob('*.parquet'))],ignore_index=True).sort_values('index').reset_index(drop=True)
    assert len(rows)==meta['total_frames']
    assert rows.episode_index.nunique()==meta['total_episodes']
    states=np.stack(rows['observation.state']);actions=np.stack(rows['action'])
    assert np.isfinite(states).all() and np.isfinite(actions).all()
    keys=[k for k in meta['features'] if k.startswith('observation.images.')]
    indices=[];eids=[];chunks=[];video_map={}
    for _,ep in episodes.sort_values('episode_index').iterrows():
        eid=int(ep.episode_index)
        ind=np.flatnonzero(rows.episode_index.to_numpy()==eid)
        assert len(ind)==ep.length
        chosen=ind[::stride]
        start=len(indices)
        indices.extend(chosen);eids.extend([eid]*len(chosen))
        chunks.extend([actions[np.minimum(t+np.arange(horizon)*stride,ind[-1])] for t in chosen])
        for view,key in enumerate(keys):
            chunk=int(ep[f'videos/{key}/chunk_index']);file=int(ep[f'videos/{key}/file_index'])
            timestamp=float(ep[f'videos/{key}/from_timestamp'])
            video=src/meta['video_path'].format(video_key=key,chunk_index=chunk,file_index=file)
            target_frames=np.rint((timestamp+rows.timestamp.to_numpy()[chosen])*meta['fps']).astype(int)
            video_map.setdefault((str(video),view),[]).extend(zip(target_frames,range(start,start+len(chosen))))
    indices=np.array(indices);eids=np.array(eids)
    images=np.lib.format.open_memmap(out/'images.npy',mode='w+',dtype='uint8',shape=(len(indices),len(keys),72,96,3))
    seen=np.zeros((len(indices),len(keys)),bool)
    for (video,view),pairs in video_map.items():
        targets={int(frame):int(row) for frame,row in pairs}
        cap=cv2.VideoCapture(video)
        assert cap.isOpened(),video
        last=max(targets);frame=0
        while frame<=last:
            ok,im=cap.read()
            if not ok:raise RuntimeError(f'Video ended at {frame}, need {last}: {video}')
            if frame in targets:
                row=targets[frame]
                images[row,view]=cv2.cvtColor(cv2.resize(im,(96,72),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                seen[row,view]=True
            frame+=1
        cap.release()
        print(task,Path(video).name,view,'decoded',frame,flush=True)
    assert seen.all(),np.argwhere(~seen)[:10]
    images.flush()
    rng=np.random.default_rng(2026)
    ids=np.sort(episodes.episode_index.to_numpy())
    val_ids=np.sort(rng.choice(ids,max(1,len(ids)//5),replace=False))
    train=~np.isin(eids,val_ids)
    np.savez(out/'arrays.npz',states=states[indices],actions=np.asarray(chunks),episodes=eids,
             frame_indices=indices,train_mask=train)
    summary={'task':task,'source_episodes':int(len(ids)),'source_frames':int(len(rows)),
             'cached_samples':int(len(indices)),'stride':stride,'horizon':horizon,'fps':meta['fps'],
             'view_keys':keys,'joint_names':meta['features']['action']['names'],
             'state_dim':states.shape[1],'action_dim':actions.shape[1],
             'action_min':actions.min(0).tolist(),'action_max':actions.max(0).tolist(),
             'train_episode_ids':np.setdiff1d(ids,val_ids).tolist(),'val_episode_ids':val_ids.tolist(),
             'units':'Native dataset coordinates. Do not assume radians or degrees; verify LeRobot normalization and calibration on site.',
             'checks':['all metadata episodes present','frame counts match','finite state/action','every cached video sample decoded','episode-disjoint validation','future chunks stay within episode']}
    (out/'metadata.json').write_text(json.dumps(summary,indent=2))
    print(task,'READY',summary['cached_samples'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tasks',nargs='+',default=['lift','stack','sort']);args=p.parse_args()
    for task in args.tasks:prepare(task,Path('data/official/unpacked/eai'),Path('data/real_cache'))
