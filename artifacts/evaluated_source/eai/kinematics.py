"""URDF kinematics for a policy. No simulator or object state is accessed."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets/so101/so101.urdf"
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def transform(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    t[:3, 3] = xyz
    return t


class Kinematics:
    def __init__(self, base=(0, 0, 0), yaw=0):
        xml = ET.parse(URDF).getroot()
        self.joints = {j.get("name"): j for j in xml.findall("joint")}
        self.base = transform(base, (0, 0, yaw))
        self.origins = {}
        for name, j in self.joints.items():
            o = j.find("origin")
            self.origins[name] = transform(
                np.fromstring(o.get("xyz", "0 0 0"), sep=" "),
                np.fromstring(o.get("rpy", "0 0 0"), sep=" "))
        self.lower = np.array([float(self.joints[n].find("limit").get("lower")) for n in JOINT_NAMES])
        self.upper = np.array([float(self.joints[n].find("limit").get("upper")) for n in JOINT_NAMES])

    def frames(self, q):
        t = self.base.copy()
        frames = {"base_link": t.copy()}
        for n, v in zip(JOINT_NAMES[:5], q[:5]):
            j = self.joints[n]
            t = t @ self.origins[n] @ transform(rpy=(0, 0, float(v)))
            frames[j.find("child").get("link")] = t.copy()
        frames["gripper_frame_link"] = t @ self.origins["gripper_frame_joint"]
        frames["camera_link"] = t @ self.origins["gripper_camera_joint"]
        if len(q) > 5:
            frames["moving_jaw_so101_v1_link"] = t @ self.origins["gripper"] @ transform(rpy=(0, 0, float(q[5])))
        return frames

    def fk(self, q):
        return self.frames(q)["gripper_frame_link"]

    def ik(self, xyz, q0=None, rotation=None):
        xyz = np.array(xyz, float)
        if rotation is None:
            # Tool z down, tool x along the radial direction (5-DOF arm).
            theta = np.arctan2(xyz[1] - self.base[1, 3], xyz[0] - self.base[0, 3] - .0388)
            rotation = Rotation.from_euler("xyz", [0, np.pi, theta]).as_matrix()
        def residual(q):
            t = self.fk(q)
            dr = Rotation.from_matrix(rotation @ t[:3, :3].T).as_rotvec()
            return np.r_[(t[:3, 3] - xyz) * 10, dr * .3]
        starts = [np.zeros(5) if q0 is None else np.asarray(q0)[:5], np.array([0., -0.5, 1., .8, 0.])]
        best = None
        for start in starts:
            sol = least_squares(residual, np.clip(start, self.lower[:5]+1e-6, self.upper[:5]-1e-6),
                                bounds=(self.lower[:5], self.upper[:5]), max_nfev=70, ftol=1e-7)
            if best is None or np.linalg.norm(sol.fun) < np.linalg.norm(best.fun):
                best = sol
            if np.linalg.norm(sol.fun[:3]) < .01:
                break
        return best.x, float(np.linalg.norm(self.fk(best.x)[:3, 3] - xyz))
