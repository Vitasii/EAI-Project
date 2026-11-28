"""Gymnasium environments with rigid-body dynamics and friction-only grasps.

Object poses are set only by reset. No grasp constraints, welds or teleportation.
The public observation contains RGB, prompt and joint positions only. Privileged
state is deliberately separate and intended solely for experts/evaluation logs.
"""
from dataclasses import dataclass, asdict
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pybullet as p
from .kinematics import Kinematics, URDF

PROMPTS = {
    "lift": "Use the right arm to lift the red cube at least 5 cm above the table.",
    "stack": "Use the right arm to stack the red cube centrally on the green cube.",
    "sort": "Use both arms to put the red cube in the right zone and the green cube in the left zone.",
    "ordered_sort": "First put the green cube in the left zone, then put the red cube in the right zone. Avoid the central barrier.",
}


@dataclass
class EnvConfig:
    task: str = "lift"
    width: int = 320
    height: int = 240
    wrist_images: bool = True
    control_hz: int = 20
    physics_hz: int = 240
    max_steps: int = 500
    stable_steps: int = 15  # .75 seconds at 20 Hz
    cube_mass: float = .025
    friction: float = 1.2
    motor_force: float = 3.0
    randomization: float = 1.0


class SO101Env(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config=None, render_mode="rgb_array", **kwargs):
        super().__init__()
        self.config = config or EnvConfig(**kwargs)
        self.task = self.config.task
        if self.task not in PROMPTS:
            raise ValueError(self.task)
        self.dual = self.task in ("sort", "ordered_sort")
        self.render_mode = render_mode
        self.cid = p.connect(p.DIRECT)
        self.bases = {"left": np.array([0., .20, 0.]), "right": np.array([0., -.20, 0.])}
        self.kin = {k: Kinematics(v) for k, v in self.bases.items()}
        self.arms = ["left", "right"] if self.dual else ["right"]
        self.action_space = spaces.Box(np.tile(self.kin["right"].lower, len(self.arms)).astype(np.float32),
                                       np.tile(self.kin["right"].upper, len(self.arms)).astype(np.float32))
        keys = ["front"] + (["left_wrist", "right_wrist"] if self.dual else ["wrist"])
        if not self.config.wrist_images:
            keys = ["front"]
        image_space = lambda: spaces.Box(0, 255, (self.config.height, self.config.width, 3), np.uint8)
        self.observation_space = spaces.Dict({
            "images": spaces.Dict({k: image_space() for k in keys}),
            "state": spaces.Dict({"arm": spaces.Box(-np.inf, np.inf, (len(self.arms)*6,), np.float32)}),
            "prompt": spaces.Text(max_length=256, charset=__import__("string").printable),
        })
        self.front_eye = np.array([.25, 0., .62])
        self.front_target = np.array([.25, 0., 0.])
        self.front_up = np.array([1., 0., 0.])
        self.front_fov = 62.
        self.zones = {"red": np.array([.25, -.192]), "green": np.array([.25, .192])}

    def _box(self, half, xyz, rgba, mass=0):
        c = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.cid)
        v = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba, physicsClientId=self.cid)
        body = p.createMultiBody(mass, c, v, xyz, physicsClientId=self.cid)
        return body

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = self.config
        p.resetSimulation(physicsClientId=self.cid)
        p.setPhysicsEngineParameter(fixedTimeStep=1/c.physics_hz, numSolverIterations=100,
                                   deterministicOverlappingPairs=1, physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        self.table = self._box([.4, .38, .025], [.20, 0, -.025], [.73, .73, .70, 1])
        # Tape is visual-only; it is not a 2 cm tall physical obstacle.
        for y in [-.284, -.101, .101, .284]:
            self._visual_box([.083, .009, .00015], [.25, y, .0002], [.08, .08, .08, 1])
        for x in [.158, .342]:
            self._visual_box([.009, .293, .00015], [x, 0, .0002], [.08, .08, .08, 1])
        self.robots, self.joints, self.links = {}, {}, {}
        for arm in ["left", "right"]:
            r = p.loadURDF(str(URDF), self.bases[arm], useFixedBase=True,
                          flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=self.cid)
            self.robots[arm] = r
            names = {p.getJointInfo(r, j, physicsClientId=self.cid)[1].decode(): j for j in range(p.getNumJoints(r, physicsClientId=self.cid))}
            from .kinematics import JOINT_NAMES
            self.joints[arm] = [names[n] for n in JOINT_NAMES]
            self.links[arm] = {p.getJointInfo(r, j, physicsClientId=self.cid)[12].decode(): j for j in range(p.getNumJoints(r, physicsClientId=self.cid))}
            for j in range(-1, p.getNumJoints(r, physicsClientId=self.cid)):
                p.changeDynamics(r, j, lateralFriction=c.friction, spinningFriction=.003,
                                 restitution=0, linearDamping=.1, angularDamping=.1, physicsClientId=self.cid)
            home, _ = self.kin[arm].ik(self.bases[arm] + [.19, 0, .17])
            home = np.r_[home, 1.1]
            for j, v in zip(self.joints[arm], home):
                p.resetJointState(r, j, v, physicsClientId=self.cid)
            self._command(arm, home)
        self.cubes = {}
        rand = c.randomization
        if self.dual:
            xy = {"red": [.245 + self.np_random.uniform(-.025, .025)*rand, -.036 + self.np_random.uniform(-.012,.012)*rand],
                  "green": [.245 + self.np_random.uniform(-.025,.025)*rand, .036 + self.np_random.uniform(-.012,.012)*rand]}
        else:
            xy = {"red": [.226 + self.np_random.uniform(-.015,.015)*rand, -.205 + self.np_random.uniform(-.025,.025)*rand]}
            if self.task == "stack":
                # Separated subregions within the documented right starting
                # area leave room for the one-sided SO-101 jaw opening.
                xy["red"][1] = -.235 + (xy["red"][1]+.205)*.4
                xy["green"] = [.275 + self.np_random.uniform(-.010,.010)*rand, -.15 + self.np_random.uniform(-.012,.012)*rand]
        for name, pos in xy.items():
            rgba = [0.9, .025, .025, 1] if name == "red" else [.025, .7, .045, 1]
            body = self._box([.015]*3, [*pos, .0155], rgba, c.cube_mass)
            p.resetBasePositionAndOrientation(body, [*pos, .0155],
                                             p.getQuaternionFromEuler([0,0,self.np_random.uniform(-.12,.12)*rand]), physicsClientId=self.cid)
            p.changeDynamics(body, -1, lateralFriction=c.friction, spinningFriction=.002,
                             rollingFriction=.0001, restitution=0, physicsClientId=self.cid)
            self.cubes[name] = body
        if self.task == "ordered_sort":
            self.barrier_height=float(self.np_random.uniform(.07,.13))
            for y in [-.110,.110]:
                self._box([.070,.006,self.barrier_height/2],[.25,y,self.barrier_height/2],[.18,.23,.3,1])
        for _ in range(120):
            p.stepSimulation(physicsClientId=self.cid)
        self.steps = 0
        self.stable = 0
        self.ever_grasped = {k: False for k in self.cubes}
        self.grasped_by_arms = set()
        self.order_valid = True
        self.green_placed = False
        self.first_placed = False
        self.required_order = ["green","red"]
        self.prompt = PROMPTS[self.task]
        if self.task == 'ordered_sort' and self.np_random.integers(2):
            self.required_order = ["red","green"]
            self.prompt = "First put the red cube in the right zone, then put the green cube in the left zone. Avoid the central barrier."
        self.seed_value = seed
        return self._obs(), self._info()

    def _visual_box(self, half, xyz, rgba):
        v = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba, physicsClientId=self.cid)
        p.createMultiBody(0, -1, v, xyz, physicsClientId=self.cid)

    def _command(self, arm, q):
        p.setJointMotorControlArray(self.robots[arm], self.joints[arm], p.POSITION_CONTROL,
                                   targetPositions=q, forces=[self.config.motor_force]*5+[.8],
                                   positionGains=[.3]*6, velocityGains=[1.]*6, physicsClientId=self.cid)

    def joint_positions(self):
        return np.concatenate([np.array([s[0] for s in p.getJointStates(self.robots[a], self.joints[a], physicsClientId=self.cid)]) for a in self.arms]).astype(np.float32)

    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        if a.shape != self.action_space.shape or not np.isfinite(a).all():
            raise ValueError(f"Expected finite action {self.action_space.shape}; got {a.shape}")
        a = np.clip(a, self.action_space.low, self.action_space.high)
        for arm, q in zip(self.arms, a.reshape(-1,6)):
            self._command(arm, q)
        for _ in range(self.config.physics_hz//self.config.control_hz):
            p.stepSimulation(physicsClientId=self.cid)
        self.steps += 1
        ok = self._predicate()
        self.stable = self.stable + 1 if ok else 0
        success = self.stable >= self.config.stable_steps
        return self._obs(), float(success), success, self.steps >= self.config.max_steps and not success, self._info()

    def privileged_state(self):
        return {name: {"position": np.array(p.getBasePositionAndOrientation(b, physicsClientId=self.cid)[0]),
                       "quaternion": np.array(p.getBasePositionAndOrientation(b, physicsClientId=self.cid)[1]),
                       "velocity": np.array(p.getBaseVelocity(b, physicsClientId=self.cid)[0]),
                       "angular_velocity": np.array(p.getBaseVelocity(b, physicsClientId=self.cid)[1])}
                for name,b in self.cubes.items()}

    def _contacts(self, name):
        return [(arm, p.getContactPoints(self.robots[arm], self.cubes[name], physicsClientId=self.cid)) for arm in self.arms]

    def _predicate(self):
        s = self.privileged_state()
        for name in s:
            for arm, contacts in self._contacts(name):
                links = {ct[3] for ct in contacts if ct[9] > .001}
                gripper = self.links[arm]["gripper_link"]
                jaw = self.links[arm]["moving_jaw_so101_v1_link"]
                if gripper in links and jaw in links:
                    self.ever_grasped[name] = True
                    self.grasped_by_arms.add(arm)
        if self.task == "lift":
            # Bottom face, rather than center, must clear 5 cm. Require contact.
            rot=np.array(p.getMatrixFromQuaternion(s['red']['quaternion'])).reshape(3,3)
            bottom=s['red']['position'][2]-.015*np.abs(rot[2]).sum()
            return bool(bottom >= .05 and
                        self.ever_grasped["red"] and any(len(ct) for _,ct in self._contacts("red")))
        if self.task == "stack":
            r,g = s["red"],s["green"]
            contact = bool(p.getContactPoints(self.cubes["red"], self.cubes["green"], physicsClientId=self.cid))
            release = not any(ct for _,ct in self._contacts("red"))
            return bool(np.linalg.norm(r["position"][:2]-g["position"][:2]) < .006 and
                        abs(r["position"][2]-g["position"][2]-.03)<.004 and
                        np.linalg.norm(r["velocity"])<.025 and np.linalg.norm(g["velocity"])<.025 and
                        np.linalg.norm(r['angular_velocity'])<.3 and np.linalg.norm(g['angular_velocity'])<.3 and
                        contact and release and self.ever_grasped["red"])
        extents={n:.015*np.abs(np.array(p.getMatrixFromQuaternion(v['quaternion'])).reshape(3,3)[:2]).sum(axis=1) for n,v in s.items()}
        placed = {n: bool(np.all(np.abs(v["position"][:2]-self.zones[n])+extents[n] < [.083,.082]) and
                          abs(v["position"][2]-.015)<.004 and np.linalg.norm(v["velocity"])<.025 and
                          np.linalg.norm(v['angular_velocity'])<.3 and
                          not any(ct for _,ct in self._contacts(n)) and self.ever_grasped[n]) for n,v in s.items()}
        if self.task == "ordered_sort":
            first,second=self.required_order
            if placed[second] and not self.first_placed:
                self.order_valid = False
            self.first_placed |= placed[first]
        return bool(all(placed.values()) and self.order_valid and self.grasped_by_arms=={'left','right'})

    def _info(self):
        return {"success": self.stable >= self.config.stable_steps, "stable_steps": self.stable,
                "step": self.steps, "seed": self.seed_value, "grasped": dict(self.ever_grasped),
                "grasped_by_arms": sorted(self.grasped_by_arms)}

    def _camera(self, eye, target, up, fov=62):
        c=self.config
        view = p.computeViewMatrix(eye, target, up)
        proj = p.computeProjectionMatrixFOV(fov, c.width/c.height, .005, 2.)
        im = p.getCameraImage(c.width,c.height,view,proj, renderer=p.ER_TINY_RENDERER,
                              flags=p.ER_NO_SEGMENTATION_MASK, shadow=0, physicsClientId=self.cid)[2]
        return np.asarray(im,dtype=np.uint8)[...,:3].copy()

    def _obs(self):
        images = {"front": self.render()}
        if self.config.wrist_images:
            for arm in self.arms:
                pose = p.getLinkState(self.robots[arm], self.links[arm]["camera_link"], computeForwardKinematics=True, physicsClientId=self.cid)
                rot = np.array(p.getMatrixFromQuaternion(pose[5])).reshape(3,3)
                eye = np.array(pose[4])
                # Sapien mounted camera convention: +x forward, +z up.
                images[arm+"_wrist" if self.dual else "wrist"] = self._camera(eye, eye+rot[:,0],rot[:,2],50)
        return {"images":images, "state":{"arm":self.joint_positions()}, "prompt":self.prompt}

    def render(self):
        return self._camera(self.front_eye, self.front_target, self.front_up, self.front_fov)

    def overview(self):
        return self._camera([.65,-.65,.55],[.2,0,.045],[0,0,1],55)

    def close(self):
        if p.isConnected(self.cid):
            p.disconnect(self.cid)


for _task in PROMPTS:
    gym.register(id=f"SO101-{_task.title().replace('_','')}-v0", entry_point=SO101Env, kwargs={"task":_task})
