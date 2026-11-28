from pathlib import Path
import sys,numpy as np,cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from eai.env import SO101Env,EnvConfig
from eai.policy import RGBDetector,PolicyConfig
e=SO101Env(EnvConfig(task='stack',wrist_images=False));d=RGBDetector(PolicyConfig())
for seed in range(5):
    o,_=e.reset(seed=seed);im=o['images']['front'];s=e.privileged_state()
    for color in ['red','green']:
        old,_=d.detect(im,color)
        r,g,b=im.astype(float).transpose(2,0,1)
        mask=(r>70)&(r>g*1.7)&(r>b*1.7) if color=='red' else (g>55)&(g>r*1.5)&(g>b*1.5)
        channel=r if color=='red' else g
        top=mask&(channel>=channel[mask].max()*.92)
        v,u=np.where(top)
        scale=(.62-.03)/(240/(2*np.tan(np.deg2rad(31))))
        xy=np.array([.25+(120-v.mean())*scale,-(u.mean()-160)*scale])
        print(seed,color,'old_error',np.round((old-s[color]['position'][:2])*1000,2),'top_error',np.round((xy-s[color]['position'][:2])*1000,2),'values',np.unique(channel[mask],return_counts=True),flush=True)
e.close()
