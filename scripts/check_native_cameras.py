from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from eai.env import SO101Env,EnvConfig

out=Path('artifacts/native_camera_check');out.mkdir(exist_ok=True)
report={}
for task in ['lift','sort']:
    e=SO101Env(EnvConfig(task=task,width=640,height=480,wrist_images=True))
    obs,_=e.reset(seed=77)
    report[task]={k:list(v.shape) for k,v in obs['images'].items()}
    for key,value in obs['images'].items():
        assert value.shape==(480,640,3)
        Image.fromarray(value).save(out/f'{task}_{key}.png')
    e.close()
(out/'shapes.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
