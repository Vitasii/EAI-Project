from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from gymnasium.utils.env_checker import check_env
from eai.env import SO101Env,EnvConfig
e=SO101Env(EnvConfig(task='sort',width=160,height=120,wrist_images=False))
check_env(e,skip_render_check=True);e.close()
(ROOT/'artifacts/audit/sort_gym_contract.json').write_text(json.dumps({'task':'sort','gymnasium_checker':'passed','scope':'changed arm-history info and stricter dual-arm success predicate','real_robot_trials':0},indent=2))
print('Sort Gymnasium contract passed')
