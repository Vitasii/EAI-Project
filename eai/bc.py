"""Small multiview action-chunk behavior cloning baseline for the real data.

This is a conventional baseline, not an ACT reproduction or a novel algorithm.
Offline prediction accuracy is never interpreted as robot success.
"""
import torch
from torch import nn
import numpy as np


class SpatialSoftmax(nn.Module):
    def forward(self,x):
        n,c,h,w=x.shape
        heat=x.flatten(2).softmax(-1)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij')
        return torch.cat([(heat*xx.flatten()).sum(-1),(heat*yy.flatten()).sum(-1)],dim=-1)


class ChunkBC(nn.Module):
    def __init__(self,views,action_dim,horizon=8):
        super().__init__()
        self.views=views;self.action_dim=action_dim;self.horizon=horizon
        self.encoder=nn.Sequential(
            nn.Conv2d(3,24,5,stride=2,padding=2),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,48,3,stride=2,padding=1),nn.GroupNorm(8,48),nn.SiLU(),
            nn.Conv2d(48,64,3,stride=2,padding=1),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Conv2d(64,32,3,padding=1),SpatialSoftmax())
        self.head=nn.Sequential(nn.Linear(64*views+action_dim,256),nn.SiLU(),nn.Dropout(.1),
                                nn.Linear(256,256),nn.SiLU(),nn.Linear(256,horizon*action_dim))

    def forward(self,images,state):
        b,v,c,h,w=images.shape
        visual=self.encoder(images.reshape(b*v,c,h,w)).reshape(b,-1)
        return self.head(torch.cat([visual,state],-1)).reshape(b,self.horizon,self.action_dim)


class RealBCPolicy:
    """Offline/hardware-candidate interface in the original dataset coordinates."""
    def __init__(self,checkpoint,device='cpu'):
        self.device=torch.device(device)
        ck=torch.load(checkpoint,map_location=self.device,weights_only=False)
        self.meta=ck['metadata'];self.norm=ck['normalization']
        self.model=ChunkBC(len(self.meta['view_keys']),self.meta['action_dim'],self.meta['horizon']).to(self.device)
        self.model.load_state_dict(ck['model']);self.model.eval()

    def reset(self,**kwargs):pass

    @torch.inference_mode()
    def get_action(self,observation):
        import cv2
        images=[]
        for key in self.meta['view_keys']:
            name=key.replace('observation.images.','')
            image=np.asarray(observation['images'][name])
            images.append(cv2.resize(image,(96,72),interpolation=cv2.INTER_AREA).transpose(2,0,1))
        image=torch.from_numpy(np.stack(images)[None]).to(self.device,dtype=torch.float32)/127.5-1
        state=np.asarray(observation['state']['arm'],np.float32)
        if state.shape!=(self.meta['state_dim'],):raise ValueError('State dimension does not match checkpoint')
        sn=(state-self.norm['state_mean'])/self.norm['state_std']
        pred=self.model(image,torch.from_numpy(sn[None]).to(self.device)).cpu().numpy()[0]
        actions=pred*self.norm['delta_std']+state
        return actions.astype(np.float32)

    get_actions=get_action
