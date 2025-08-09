import pybullet as pb
import numpy as np
import torch
import os

PATH = os.path.dirname(os.path.abspath(__file__))
URDF_29_DOF = f"{PATH}/../../resources/robots/g1/dof29/no_feet/g1_29dof_rev_1_0.urdf"
URDF_27_DOF = f"{PATH}/../../resources/robots/g1/dof27/no_feet/g1_27dof_rev_1_0.urdf"
PLANE_URDF = f"{PATH}/../../resources/robots/assets/plane.urdf"
FRAME_URDF = f"{PATH}/../../resources/robots/assets/frame.urdf"
class PBVisualizer:
    def __init__(self, dof29=True, vis_tracking=True, headless = True):
        pb.connect(pb.GUI if not headless else pb.DIRECT)
        self.dof29 = dof29
        self.vis_tracking = vis_tracking
        self.ground_plane = pb.loadURDF(PLANE_URDF, [0, 0, 0.0])
        if self.dof29:
            self.n_dof = 29
            self.robot = pb.loadURDF(URDF_29_DOF)
        else:
            self.n_dof = 27
            self.robot = pb.loadURDF(URDF_27_DOF)

        if self.vis_tracking:
            self.frames = [pb.loadURDF(FRAME_URDF) for i in range(3)]

    def set_robot_state(self, q, root_pose):
        """
        q: np.ndarray, shape (n_dof,)
        root_pose: np.ndarray, shape (7,), [x, y, z, qw, qx, qy, qz]
        """
        pb.resetBasePositionAndOrientation(self.robot, root_pose[:3], root_pose[3:])
        njoints = pb.getNumJoints(self.robot)
        jid = 0
        for i in range(njoints):
            if pb.getJointInfo(self.robot, i)[2] == pb.JOINT_REVOLUTE:
                pb.resetJointState(self.robot, i, q[jid])
                jid += 1
    
    def set_tracking_targets(self, targets):
        """
        targets: [3, 7]
        """
        assert len(targets) == 3, "Targets should be a list of 3 elements."
        assert self.vis_tracking, "Tracking visualization is not enabled."
        for i in range(3):
            pos, orn = targets[i][:3], targets[i][3:]
            pb.resetBasePositionAndOrientation(self.frames[i], pos, orn)

    def render(self):
        # center the camera wrt robot root
        cam_target = pb.getBasePositionAndOrientation(self.robot)[0]
        cam_pos = np.array(cam_target) + np.array([1.0, 1.0, 1.5])
        images = pb.getCameraImage(width=640, height=480, viewMatrix=pb.computeViewMatrix(cam_pos, cam_target, [0, 0, 1]),
                          projectionMatrix=pb.computeProjectionMatrixFOV(60, 640/480, 0.1, 100))
        rgb_image = np.array(images[2], dtype=np.uint8).reshape((480, 640, 4))[:, :, :3]
        return rgb_image
    

if __name__ == "__main__":
    import cv2
    vis = PBVisualizer(dof29=True, headless=True, vis_tracking=True)
    q = np.zeros(vis.n_dof)
    root_pose = np.array([0, 0, 0, 0, 0, 0, 1])  # [x, y, z, qw, qx, qy, qz]
    targets = np.array([[1.0, 0.5, 0.5, 0, 0, 0, 1],
                        [1.0, -0.5, 0.5, 0, 0, 0, 1],
                        [1.5, 0., 0.5, 0, 0, 0, 1]])

    vis.set_robot_state(q, root_pose)
    vis.set_tracking_targets(targets)
    for _ in range(100):
        rgb_image = vis.render()
        cv2.imshow("PB Visualizer", rgb_image)
        cv2.waitKey(10)
    
    pb.disconnect()
        