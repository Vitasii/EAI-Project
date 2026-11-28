"""Save three actual held-out real RGB/state frames for portable offline checks."""
from pathlib import Path
import hashlib, json, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import cv2

out=ROOT/'artifacts/offline_fixtures';out.mkdir(exist_ok=True)
audit={}
for task in ['lift','stack','sort']:
    cache=ROOT/'data/real_cache'/task
    arrays=np.load(cache/'arrays.npz')
    meta=json.loads((cache/'metadata.json').read_text())
    i=int(np.flatnonzero(~arrays['train_mask'])[0]);eid=int(arrays['episodes'][i])
    src=ROOT/'data/official/unpacked/eai'/task
    info=json.loads((src/'meta/info.json').read_text())
    ep=pd.concat([pd.read_parquet(p) for p in sorted((src/'meta/episodes').rglob('*.parquet'))],ignore_index=True)
    row=ep.loc[ep.episode_index==eid].iloc[0]
    source_rows=pd.concat([pd.read_parquet(p) for p in sorted((src/'data').rglob('*.parquet'))],ignore_index=True).sort_values('index').reset_index(drop=True)
    original=int(arrays['frame_indices'][i]);timestamp=float(source_rows.iloc[original]['timestamp'])
    values={'state':arrays['states'][i]};sources={}
    for key in meta['view_keys']:
        video=src/info['video_path'].format(video_key=key,chunk_index=int(row[f'videos/{key}/chunk_index']),file_index=int(row[f'videos/{key}/file_index']))
        frame=int(np.rint((float(row[f'videos/{key}/from_timestamp'])+timestamp)*info['fps']))
        cap=cv2.VideoCapture(str(video));im=None
        for _ in range(frame+1):
            ok,im=cap.read()
            if not ok:raise RuntimeError(video)
        cap.release()
        values[key.removeprefix('observation.images.')]=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        assert im.shape==(480,640,3)
        sources[key]={'relative_video':str(video.relative_to(ROOT)).replace('\\','/'),'video_frame':frame}
    np.savez_compressed(out/f'{task}.npz',**values)
    import torch
    ck=torch.load(ROOT/f'artifacts/real_bc/{task}/best.pt',map_location='cpu',weights_only=False)
    assert ck['metadata']==meta
    assert eid in ck['metadata']['val_episode_ids'] and eid not in ck['metadata']['train_episode_ids']
    train=arrays['train_mask'];s=arrays['states'];delta=arrays['actions']-s[:,None,:]
    for k,expected in [('state_mean',s[train].mean(0)),('state_std',np.maximum(s[train].std(0),1.)),('delta_std',np.maximum(delta[train].std((0,1)),1.))]:
        assert np.allclose(ck['normalization'][k],expected,rtol=1e-6,atol=1e-6),k
    assert set(meta['train_episode_ids']).isdisjoint(meta['val_episode_ids'])
    assert len(meta['train_episode_ids'])+len(meta['val_episode_ids'])==info['total_episodes']
    audit[task]={'mode':'offline_fixture_only','episode_id':eid,'original_data_row':original,
                 'image_shape':[480,640,3],'views':meta['view_keys'],'joint_names':meta['joint_names'],
                 'checkpoint_sha256':hashlib.sha256((ROOT/f'artifacts/real_bc/{task}/best.pt').read_bytes()).hexdigest(),
                 'fixture_sha256':hashlib.sha256((out/f'{task}.npz').read_bytes()).hexdigest(),
                 'sources':sources,'checkpoint_metadata_matches_cache':True,'normalization_uses_train_only':True,
                 'train_episodes':meta['train_episode_ids'],'validation_episodes':meta['val_episode_ids']}
(out/'provenance.json').write_text(json.dumps(audit,indent=2))
(ROOT/'artifacts/audit/checkpoint_lineage.json').write_text(json.dumps(audit,indent=2))
print('Three native-resolution held-out fixtures and checkpoint lineage checks saved')
