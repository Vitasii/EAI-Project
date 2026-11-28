"""Classical RGB + prompt + proprioception baseline, with known calibration.

The class does not accept an environment or any privileged state. An expert uses
the same joint planner with simulator object positions in a separate class.
"""
from dataclasses import dataclass,replace
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from .kinematics import Kinematics


@dataclass
class PolicyConfig:
    action_horizon: int = 1
    max_joint_step: float = .055
    pick_z: float = .020
    travel_z: float = .105
    close_q: float = -.10
    open_q: float = 1.1
    grasp_offset: float = .024
    stack_radial_compensation: float = .007
    grasp_orientation: str = "world"
    camera_height: float = .62
    camera_x: float = .25
    camera_y: float = 0.
    camera_fovy: float = 62.
    top_height: float = .030
    pixel_y_offset: float = -1.
    top_face_fraction: float = .92
    custom_clearance_z: float = .16
    custom_clearance_mode: str = 'rgb_size'
    barrier_width: float = .140
    clearance_margin: float = .045


class DetectionError(RuntimeError):
    pass


class RGBDetector:
    def __init__(self, config):
        self.config = config

    def detect(self, image, color):
        r,g,b = image.astype(float).transpose(2,0,1)
        mask = ((r>70)&(r>g*1.7)&(r>b*1.7)) if color=="red" else ((g>55)&(g>r*1.5)&(g>b*1.5))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        valid = [i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=5]
        if not valid:
            raise DetectionError(f"No {color} cube visible")
        idx=max(valid,key=lambda i:stats[i,cv2.CC_STAT_AREA])
        component=labels==idx
        channel=r if color=='red' else g
        top=component&(channel>=channel[component].max()*self.config.top_face_fraction)
        vv,uu=np.where(top)
        u,v=float(uu.mean()),float(vv.mean())
        h,w=image.shape[:2]
        c=self.config
        scale=(c.camera_height-c.top_height)/(h/(2*np.tan(np.deg2rad(c.camera_fovy/2))))
        xy=np.array([c.camera_x+(h/2+c.pixel_y_offset-v)*scale,c.camera_y-(u-w/2)*scale])
        return xy, {"centroid":[float(u),float(v)],"area":int(stats[idx,cv2.CC_STAT_AREA]),'top_area':int(top.sum())}

    def obstacle_clearance(self,image):
        r,g,b=image.astype(float).transpose(2,0,1)
        mask=(b>30)&(b>r*1.3)&(b>g*1.08)
        count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        components=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>60]
        if not components:raise DetectionError('No blue barrier detected')
        heights=[]
        f=image.shape[0]/(2*np.tan(np.deg2rad(self.config.camera_fovy/2)))
        for idx in components:
            pixels=max(1,stats[idx,cv2.CC_STAT_HEIGHT])
            heights.append(self.config.camera_height-self.config.barrier_width*f/pixels)
        height=float(np.clip(max(heights),0.,.15))
        return float(np.clip(height+self.config.clearance_margin,.105,.20)),height


class JointPlanner:
    def __init__(self, config=None):
        self.config=replace(config) if config else PolicyConfig()
        self.kin={"left":Kinematics([0,.20,0]),"right":Kinematics([0,-.20,0])}
        self.reset()

    def reset(self, **kwargs):
        self.queue=[]
        self.phase="uninitialized"
        self.diagnostics={}
        self.task=None
        self.planned=False

    @staticmethod
    def parse_task(prompt):
        p=prompt.lower()
        if "first" in p and "barrier" in p:
            return "ordered_sort"
        if "stack" in p:
            return "stack"
        if "both arms" in p or "sort" in p:
            return "sort"
        if "lift" in p:
            return "lift"
        raise ValueError("Unknown task prompt")

    def _append(self, target, hold, phase):
        start=self.last.copy()
        n=max(1,int(np.ceil(np.max(abs(target-start))/self.config.max_joint_step)))
        for t in np.linspace(0,1,n+1)[1:]:
            # Smooth joint trajectory; its output is still motor targets.
            self.queue.append((start+(target-start)*t,phase))
        for _ in range(hold):
            self.queue.append((target.copy(),phase))
        self.last=target.copy()

    def _pose(self, arm, xyz, grip, hold=8, phase="move"):
        index=self.arms.index(arm)*6
        xyz=np.asarray(xyz,float).copy()
        radial=xyz[:2]-self.kin[arm].base[:2,3]-[.0388,0]
        radial/=np.linalg.norm(radial)
        if self.config.grasp_orientation=="world":
            radial=np.array([1.,0.])
        # The official gripper_frame origin lies on the fixed jaw, not at
        # the center of a 3 cm block between the jaws.
        xyz[:2]-=self.config.grasp_offset*radial
        rotation=Rotation.from_euler('y',np.pi).as_matrix() if self.config.grasp_orientation=="world" else None
        q,err=self.kin[arm].ik(xyz,self.last[index:index+5],rotation=rotation)
        self.diagnostics.setdefault("ik_errors_m",[]).append(err)
        target=self.last.copy()
        target[index:index+6]=np.r_[q,grip]
        self._append(target,hold,phase)

    def _grip(self,arm,value,hold,phase):
        target=self.last.copy()
        target[self.arms.index(arm)*6+5]=value
        self._append(target,hold,phase)

    def build_plan(self,task,xy,joints,order=None):
        c=self.config
        self.task=task
        self.arms=["left","right"] if task in ("sort","ordered_sort") else ["right"]
        self.last=np.array(joints,float)
        self.diagnostics["initial_xy"]={k:np.array(v).tolist() for k,v in xy.items()}
        order=order or (["green","red"] if task=="ordered_sort" else (["red","green"] if len(self.arms)==2 else ["red"]))
        travel_z=c.custom_clearance_z if task=='ordered_sort' else c.travel_z
        for color in order:
            arm="left" if color=="green" else "right"
            source=xy[color]
            approach_z=travel_z if task=='ordered_sort' else .10
            self._pose(arm,[*source,approach_z],c.open_q,10,f"{color}:approach")
            self._pose(arm,[*source,c.pick_z],c.open_q,12,f"{color}:descend")
            self._grip(arm,c.close_q,18,f"{color}:close")
            self._pose(arm,[*source,travel_z],c.close_q,15,f"{color}:lift")
            if task=="lift":
                self._append(self.last,60,"hold_lift")
                break
            dest=xy["green"] if task=="stack" else np.array([.25,.192 if color=="green" else -.192])
            dest=np.array(dest,float).copy()
            if task=="stack":
                radial=dest-self.kin[arm].base[:2,3]-[.0388,0]
                if c.grasp_orientation=="world":radial=np.array([1.,0.])
                dest+=c.stack_radial_compensation*radial/np.linalg.norm(radial)
            self._pose(arm,[*dest,travel_z],c.close_q,10,f"{color}:transport")
            z=c.pick_z+.033 if task=="stack" else c.pick_z+.004
            self._pose(arm,[*dest,z],c.close_q,12,f"{color}:place")
            self._grip(arm,c.open_q,12,f"{color}:release")
            self._pose(arm,[*dest,.14],c.open_q,20,f"{color}:retreat")
        self._append(self.last,35,"settle")
        self.planned=True

    def next_action(self,observation):
        if self.queue:
            action,self.phase=self.queue.pop(0)
            self.last_output=action.astype(np.float32)
        return self.last_output


class RGBPolicy(JointPlanner):
    def __init__(self,config=None):
        super().__init__(config)
        self.detector=RGBDetector(self.config)

    def get_action(self,observation):
        if not self.planned:
            task=self.parse_task(observation["prompt"])
            colors=["red"] if task=="lift" else ["red","green"]
            xy={}
            for color in colors:
                xy[color],d=self.detector.detect(observation["images"]["front"],color)
                self.diagnostics[color]=d
            order=None
            if task=='ordered_sort':
                order=['red','green'] if 'first put the red' in observation['prompt'].lower() else ['green','red']
                if self.config.custom_clearance_mode=='rgb_size':
                    clearance,height=self.detector.obstacle_clearance(observation['images']['front'])
                    self.config.custom_clearance_z=clearance
                    self.diagnostics['estimated_barrier_height_m']=height
                    self.diagnostics['selected_clearance_m']=clearance
            self.build_plan(task,xy,observation["state"]["arm"],order)
        return np.stack([self.next_action(observation) for _ in range(self.config.action_horizon)])

    get_actions=get_action


class StateExpert(JointPlanner):
    """Privileged data collector. Never used for RGB policy evaluation."""
    def initialize(self,task,privileged_state,joints):
        self.build_plan(task,{n:v["position"][:2] for n,v in privileged_state.items()},joints)

    def get_action(self,observation):
        if not self.planned:
            raise RuntimeError("Initialize expert explicitly")
        return np.stack([self.next_action(observation)])
