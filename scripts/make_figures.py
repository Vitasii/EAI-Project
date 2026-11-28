"""Scientific plots and filmstrips made from actual saved videos."""
from pathlib import Path
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw

root=Path(__file__).resolve().parents[1]
out=root/'reports/figures';out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
metrics=json.loads((root/'artifacts/final_metrics.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
x=np.arange(3)
for offset,group,label,color in [(-.17,'collection','Expert collection','#2c718e'),(.17,'rgb','RGB policy','#d38729')]:
    vals=[metrics[group][t] for t in ['lift','stack','sort']]
    rates=np.array([s['success_rate'] for s in vals]);bounds=np.array([s['wilson_95'] for s in vals])
    axs[0].bar(x+offset,rates,.32,label=label,color=color)
    axs[0].errorbar(x+offset,rates,yerr=np.maximum(0,np.array([rates-bounds[:,0],bounds[:,1]-rates])),fmt='none',color='#333333',capsize=3)
axs[0].set(xticks=x,xticklabels=['Lift','Stack','Sort'],ylim=(0,1.15),ylabel='Success rate',title='Physical simulation, Wilson 95% CI')
axs[0].legend(loc='lower left',frameon=False,fontsize=8)
for i,(key,label) in enumerate([('custom_baseline','Fixed low'),('custom_safe_baseline','Fixed safe'),('custom_method','RGB size')]):
    s=metrics['custom'][key]
    axs[1].bar(i,s['success_rate'],color=['#999999','#577c91','#d38729'][i])
    axs[1].errorbar(i,s['success_rate'],yerr=[[max(0,s['success_rate']-s['wilson_95'][0])],[max(0,s['wilson_95'][1]-s['success_rate'])]],fmt='none',color='#333333',capsize=3)
    axs[1].text(i,s['wilson_95'][1]+.025,f"{s['successes']}/20",ha='center',fontsize=9)
axs[1].set(xticks=np.arange(3),xticklabels=['Fixed low','Fixed safe','RGB size'],ylim=(0,1.15),ylabel='Success rate',title='Ordered sorting with physical barriers')
fig.savefig(out/'success_rates.png',dpi=200);fig.savefig(out/'success_rates.pdf');plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(10,2.8),layout='constrained')
for ax,task in zip(axs,['lift','stack','sort']):
    hist=json.loads((root/'artifacts/real_bc'/task/'history.json').read_text())
    ax.plot([h['step'] for h in hist],[h['val_mae_native_units'] for h in hist],color='#2c718e',label='BC validation')
    ax.axhline(hist[0]['hold_current_mae'],color='#b2702d',ls='--',label='Hold current')
    ax.set(title=task.title(),xlabel='Training updates',ylabel='Native-unit chunk MAE')
axs[0].legend(frameon=False,fontsize=8)
fig.savefig(out/'real_bc_validation.png',dpi=200);plt.close(fig)

heights=metrics['custom']['height_estimation']['episodes']
fig,ax=plt.subplots(figsize=(4.4,3),layout='constrained')
true=np.array([h['true_height_m'] for h in heights])*100
estimated=np.array([h['estimated_height_m'] for h in heights])*100
ax.plot([6,14],[6,14],ls='--',color='#999999',label='Identity')
ax.scatter(true,estimated,color='#2c718e',s=26)
ax.set(xlabel='True barrier height (cm), audit only',ylabel='RGB estimated height (cm)',title='Held-out size-based height estimation',xlim=(6,14),ylim=(6,14))
ax.legend(frameon=False,fontsize=8)
fig.savefig(out/'barrier_height_estimation.png',dpi=200);plt.close(fig)

index={}
for task in ['lift','stack','sort','ordered_sort']:
    folder='eval_rgb' if task!='ordered_sort' else 'custom_method'
    rows=[json.loads(l) for l in (root/'artifacts'/folder/task/'episodes.jsonl').read_text().splitlines()]
    index[task]={}
    for outcome in [True,False]:
        chosen=next((r for r in rows if r['success']==outcome),None)
        if chosen is None:continue
        video=root/'artifacts'/folder/task/f"seed_{chosen['seed']}.mp4"
        cap=cv2.VideoCapture(str(video));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames=[]
        for frac in [.05,.23,.48,.74,.97]:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int((n-1)*frac));ok,frame=cap.read()
            if not ok:raise RuntimeError(video)
            frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        cap.release()
        strip=Image.fromarray(np.concatenate(frames,axis=0))
        suffix='success' if outcome else 'failure'
        strip.save(out/f'{task}_{suffix}_filmstrip.png')
        index[task][suffix]={'seed':chosen['seed'],'video':str(video),'filmstrip':str(out/f'{task}_{suffix}_filmstrip.png')}
    # A missing failure means none occurred in this evaluated set; do not invent one.
    if 'failure' not in index[task]:index[task]['failure_note']='No failure in this evaluation set; see labeled development/stress cases separately.'
(root/'artifacts/video_index.json').write_text(json.dumps(index,indent=2))
for task in ['lift','stack','sort']:
    folder=root/'artifacts/stress_calibration'/task
    if (folder/'episodes.jsonl').exists():
        row=json.loads((folder/'episodes.jsonl').read_text().splitlines()[0])
        index[task]['calibration_stress']={'seed':row['seed'],'success':row['success'],'video':str(folder/f"seed_{row['seed']}.mp4"),'changed_parameter':'grasp_offset 24mm -> 15mm; excluded from nominal evaluation'}
for name in ['custom_baseline','custom_safe_baseline']:
    folder=root/'artifacts'/name/'ordered_sort'
    rows=[json.loads(l) for l in (folder/'episodes.jsonl').read_text().splitlines()]
    row=next((r for r in rows if not r['success']),None)
    if row:index['ordered_sort'][name+'_failure']={'seed':row['seed'],'video':str(folder/f"seed_{row['seed']}.mp4")}
(root/'artifacts/video_index.json').write_text(json.dumps(index,indent=2))
print('Figures and video index written')
