"""Reproducible physical rollouts. RGB policies never receive the environment."""
import argparse, json, time, hashlib, subprocess, platform
from pathlib import Path
from dataclasses import asdict
import numpy as np
import cv2
import imageio.v2 as imageio
from .env import SO101Env,EnvConfig
from .policy import RGBPolicy,StateExpert,PolicyConfig,DetectionError


def wilson(k,n):
    z=1.959963984540054
    d=1+z*z/n
    mid=(k/n+z*z/(2*n))/d
    half=z*np.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/d
    return [float(mid-half),float(mid+half)]


def run(args):
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    cfg=PolicyConfig()
    if args.config:
        cfg=PolicyConfig(**json.loads(Path(args.config).read_text()))
    summaries={}
    for task in args.tasks:
        ec=EnvConfig(task=task,width=args.width,height=args.width*3//4,wrist_images=args.wrists,max_steps=args.max_steps,randomization=args.randomization)
        env=SO101Env(ec)
        folder=output/task
        folder.mkdir(exist_ok=True)
        records=[]
        source={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('eai').glob('*.py')}
        (folder/'run_config.json').write_text(json.dumps({'env':asdict(ec),'policy':asdict(cfg),'policy_type':args.policy,
                   'seeds':list(range(args.seed,args.seed+args.episodes)),'source_sha256':source,'platform':platform.platform()},indent=2))
        for seed in range(args.seed,args.seed+args.episodes):
            start=time.monotonic()
            obs,info=env.reset(seed=seed)
            policy=StateExpert(cfg) if args.policy=='expert' else RGBPolicy(cfg)
            if args.policy=='expert':
                policy.initialize(task,env.privileged_state(),obs['state']['arm'])
            writer=None
            if args.videos:
                writer=imageio.get_writer(folder/f'seed_{seed}.mp4',fps=10,codec='libx264',quality=7,macro_block_size=1,ffmpeg_log_level='error')
            states=[];actions=[];objects=[];images=[];phases=[]
            max_height=0.;error=None
            try:
                for step in range(ec.max_steps):
                    # Whitelist passed across the policy boundary. No info,
                    # segmentation, depth, seed, object pose or simulator handle.
                    public={'images':obs['images'],'state':obs['state'],'prompt':obs['prompt']}
                    a=policy.get_action(public)[0]
                    states.append(obs['state']['arm'].copy());actions.append(a.copy());phases.append(policy.phase)
                    if args.save_data and step%2==0:
                        images.append(obs['images']['front'].copy())
                    obs,r,terminated,truncated,info=env.step(a)
                    s=env.privileged_state()
                    objects.append(np.stack([s[n]['position'] for n in sorted(s)]))
                    max_height=max(max_height,s['red']['position'][2])
                    if writer is not None and step%2==0:
                        im=np.concatenate([obs['images']['front'],env.overview()],axis=1)
                        cv2.putText(im,f'{task} {args.policy} seed={seed} t={step/20:.1f}s', (8,18),cv2.FONT_HERSHEY_SIMPLEX,.4,(35,35,35),1,cv2.LINE_AA)
                        writer.append_data(im)
                    if terminated or truncated:
                        break
            except DetectionError as exc:
                error=str(exc)
            finally:
                if writer is not None:writer.close()
            record={'seed':seed,'success':bool(info['success']),'steps':len(actions),'wall_seconds':round(time.monotonic()-start,3),
                    'max_red_center_z':float(max_height),'final_objects':{n:{k:v.tolist() for k,v in s.items()} for n,s in env.privileged_state().items()},
                    'grasped':info['grasped'],'error':error,'diagnostics':policy.diagnostics}
            records.append(record)
            with (folder/'episodes.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            if args.save_data:
                np.savez_compressed(folder/f'seed_{seed}.npz',states=np.asarray(states),actions=np.asarray(actions),
                                    object_positions=np.asarray(objects),front_rgb_10hz=np.asarray(images),phases=np.asarray(phases))
            print(f'{task} {args.policy} seed={seed} success={record["success"]} steps={len(actions)} time={record["wall_seconds"]}s',flush=True)
            n=len(records);k=sum(r['success'] for r in records)
            summaries[task]={'successes':k,'episodes':n,'success_rate':k/n,'wilson_95':wilson(k,n),'mean_steps':float(np.mean([r['steps'] for r in records])),
                             'seeds':[r['seed'] for r in records]}
            (output/'summary.json').write_text(json.dumps(summaries,indent=2))
        env.close()
    return summaries


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',nargs='+',default=['lift','stack','sort'])
    parser.add_argument('--policy',choices=['expert','rgb'],default='rgb')
    parser.add_argument('--seed',type=int,default=1000)
    parser.add_argument('--episodes',type=int,default=30)
    parser.add_argument('--output',default='artifacts/eval_rgb')
    parser.add_argument('--width',type=int,default=320)
    parser.add_argument('--max-steps',type=int,default=500)
    parser.add_argument('--randomization',type=float,default=1.)
    parser.add_argument('--wrists',action='store_true')
    parser.add_argument('--videos',action='store_true')
    parser.add_argument('--save-data',action='store_true')
    parser.add_argument('--config')
    args=parser.parse_args()
    if (Path(args.output)/'summary.json').exists():
        parser.error('Output already contains a run. Choose a new directory to avoid mixing results.')
    run(args)


if __name__=='__main__':main()
