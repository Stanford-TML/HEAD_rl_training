#!/usr/bin/env python3
"""
The reference motion loader for humanoid tracking tasks.

Author: @Zi-ang-Cao, @Ericcsr, @xupei0610
Date: Jan 2025
"""


from typing import Optional, Sequence, Union
import os
import numpy as np
import yaml
import json
import pickle
from collections import namedtuple
import scipy.ndimage.filters as filters
import joblib
import torch

from tml_humanoid.utils.transformations.isaac_related import (
    quat2expmap,  quatconj, quatmultiply, slerp, quat2expmap, rotatepoint, get_random_orientation_error, quat2axang
)

import isaacgym
def safe_load_joblib(file_path):
    import torch  # Import PyTorch only when needed
    import joblib
    return joblib.load(file_path)

Skeleton = namedtuple("Skeleton",
    "nodes parents trans rot free_root dofs"
)
Motion = namedtuple("Motion",
    "fps pos orient ang_vel lin_vel local_q local_p local_vel"
)

import xml.etree.ElementTree as XMLParser
def load_mjcf(filename: Union[str, Sequence[str]]):
    if type(filename) == str:
        filename = [filename]
    
    nodes = []
    parents = []
    t, r = [], []
    dofs = []
    dof_offset = [0]
    def parse(node, pid):
        n = node.attrib.get("name")
        if "pos" in node.attrib:
            p = np.array(list(map(float, node.attrib.get("pos").split())))
        else:
            p = np.array([0, 0, 0])
        # NOTE for body rotation offset, only the quat attribute defined directly in the body element is supported
        q = node.attrib.get("quat")
        if q is None:
            q = [0., 0., 0., 1.]
        else:
            q = list(map(float, q.split()))
            q = np.array([q[1], q[2], q[3], q[0]])
        nodes.append(n)
        parents.append(pid)
        t.append(p)
        r.append(q)
        nid = len(nodes)-1
        has_dof = False
        for joint in node.findall("joint"):
            if joint.attrib.get("type") == "free":
                # root joint
                continue
            has_dof = True
            assert "axis" in joint.attrib, joint.attrib.get("name")
            try:
                axis = list(map(int, joint.attrib.get("axis").split()))
            except:
                print("Failed to parse joint", joint.attrib.get("name"))
            assert sum(axis)==1 and 1 in axis, joint.attrib.get("name")
            jrange = list(map(float, joint.attrib.get("range").split()))
            dofs.append((joint.attrib.get("name"), nid, dof_offset[0]*3+axis.index(1), jrange[0], jrange[1]))
        dof_offset[0] += int(has_dof)
        for child in node.findall("body"):
            parse(child, nid)

    free_root = []
    for f in filename:
        if not f.endswith(".xml"): f = ".".join(f.split(".")[:-1] + ["xml"]) 
        tree = XMLParser.parse(f)
        doc = tree.getroot()
        world = doc.find("worldbody")
        if world is None:
            raise ValueError("Failed to find worldbody definition from MJCF file", f)
        root = world.find("body")
        if root is None:
            raise ValueError("Failed to find any body definition from MJCF file", f)
        freejoint = root.find("freejoint")
        if freejoint is None:
            basejoint = root.findall("joint")
            if basejoint and basejoint[0].attrib.get("type") == "free":
                freejoint = basejoint
        free_root.append(freejoint is not None)
    
        parse(root, -1)
    return Skeleton(
        nodes = nodes,
        parents = parents,
        trans = torch.from_numpy(np.array(t, dtype=float)),
        rot = torch.from_numpy(np.array(r, dtype=float)),
        free_root = free_root,
        dofs = dofs
    )

def compute_motion(fps:int, skeleton: Skeleton, local_q, local_p):
    orient = []
    pos = []
    i = 0
    for nid in range(len(skeleton.nodes)):
        pid = skeleton.parents[nid]
        if pid == -1:
            orient.append(quatmultiply(skeleton.rot[nid], local_q[:, nid]))
            pos.append(rotatepoint(skeleton.rot[nid].unsqueeze(0), local_p[:, nid]))
            if not skeleton.free_root[i]:
                pos[-1] += skeleton.trans[nid].unsqueeze(0)
            i += 1
            root = nid
        else:
            q = quatmultiply(orient[pid], skeleton.rot[nid])
            orient.append(quatmultiply(q, local_q[:, nid]))
            pos.append(pos[pid] + rotatepoint(orient[pid], local_p[:, nid]+skeleton.trans[nid].unsqueeze(0)))

    orient = torch.stack(orient, 1) # N_frames x N_links x 4
    pos = torch.stack(pos, 1)       # N_frames x N_links x 3

    dq = quatmultiply(orient[1:], quatconj(orient[:-1]))
    ang_vel = quat2expmap(dq).mul_(fps)
    ang_vel = torch.cat((ang_vel, torch.zeros_like(ang_vel[-1:])), 0)
    ang_vel = filters.gaussian_filter1d(
        ang_vel.numpy(), 2, axis=0, mode="nearest"
    )
    ang_vel = torch.from_numpy(ang_vel) # N_frames x N_links x 3

    lin_vel = filters.gaussian_filter1d(
        np.gradient(pos.numpy(), axis=0), 2, axis=0, mode="nearest"
    )
    lin_vel = torch.from_numpy(lin_vel).mul_(fps) # N_frames x N_links x 3

    dq = quatmultiply(quatconj(local_q[:-1]), local_q[1:])
    local_ang_vel = quat2expmap(dq).mul_(fps)

    # remove root translation
    # NOTE We need the rotation joints put before translation joints 
    # if the root joint is controllable.
    local_p = local_p.clone()
    local_p[:, root] = 0

    local_lin_vel = local_p[1:] - local_p[:-1]
    local_lin_vel = local_lin_vel.mul_(fps)
    
    local_vel = local_ang_vel + local_lin_vel
    local_vel = torch.cat((local_vel, local_vel[-1:]))

    return Motion(
        fps=fps,
        pos=pos.to(torch.float),
        orient=orient.to(torch.float),
        ang_vel=ang_vel.to(torch.float),
        lin_vel=lin_vel.to(torch.float),
        local_q=local_q.to(torch.float),
        local_p=local_p.to(torch.float),
        local_vel=local_vel.to(torch.float)
    )


class ReferenceMotion():
    def __init__(self, motion_file: Union[str, Sequence[str]],
        character_model: Union[str, Sequence[str]], 
        key_links: Optional[Sequence[int]]=None, 
        device: Optional[torch.device]=None,
        load_joint_data=True, clear_motion=True
    ):
        self.device = device
        self.motion = []
        self.rand_rot = None
        self.skeleton = load_mjcf(character_model)
        self.dofs = [d[2] for d in self.skeleton.dofs]
        if key_links is None:
            key_links = list(np.arange(len(self.skeleton.nodes)))
        controllable_links = sorted(list(set([d[1] for d in self.skeleton.dofs])))
        if type(motion_file) == str:
            self.load_motions(motion_file, self.skeleton, controllable_links, key_links)
        else:
            for m in motion_file:
                self.load_motions(m, self.skeleton, controllable_links, key_links)
        self.prepare_data(load_joint_data, clear_motion)

    def prepare_data(self,load_joint_data,clear_motion):
        self.motion_link_pos_tensor = torch.cat([m[0] for m in self.motion]).to(self.device)
        self.motion_link_orient_tensor = torch.cat([m[1] for m in self.motion]).to(self.device)
        self.motion_link_vel_tensor = torch.cat((torch.cat([m[2] for m in self.motion]), torch.cat([m[3] for m in self.motion])),-1).to(self.device)
        if load_joint_data:
            self.motion_joint_q_tensor = torch.cat([m[4] for m in self.motion]).to(self.device)
            self.motion_joint_p_tensor = torch.cat([m[5] for m in self.motion]).to(self.device)
            self.motion_joint_vel_tensor = torch.cat([m[6] for m in self.motion]).to(self.device)
            self.has_translation_joint = torch.any(self.motion_joint_p_tensor[4] > 1e-6).item()
        self.motion_dt_tensor = torch.tensor([m[7] for m in self.motion], dtype=torch.float, device=self.device)
        self.motion_n_frames_tensor = torch.tensor([m[0].size(0)-1 for m in self.motion], dtype=torch.int, device=self.device)
        self.motion_length = np.array([m[7]*(m[0].size(0)-1) for m in self.motion])
        self.motion_length_tensor = torch.from_numpy(self.motion_length).to(device=self.device, dtype=torch.float)

        self.motion_tensor_offset = torch.cumsum(torch.tensor([0]+[m[0].size(0) for m in self.motion[:-1]]), 0).to(self.device)
        

        tot_weights, tot_length = 0, 0
        tot_length_with_weights = 0
        for m in self.motion:
            w, t = m[8], m[0].size(0)-1
            if w is None or w < 0:
                tot_length += t
            elif w > 0:
                tot_weights += w
                tot_length_with_weights += t
                tot_length += t
        motion_weight = [] # Adjust weight based on length of motion
        for m in self.motion:
            w, t = m[8], m[0].size(0)-1
            if tot_length != tot_length_with_weights and (w is None or w < 0):
                if tot_length_with_weights == 0:
                    w = t/tot_length
                else:
                    w = t*tot_weights/tot_length_with_weights
            motion_weight.append(w)
        self.motion_weight = np.array(motion_weight)
        self.motion_weight /= np.sum(self.motion_weight)
        
        print("Loaded {:d} motions with a total length of {:.3f}s.".format(len(self.motion), sum(self.motion_length)))
        # if clear_motion:
        #     del self.motion

    def load_motions(self, motion_file, skeleton, controllable_links, key_links):
        print("Loading motion from", motion_file)
        motions = safe_load_joblib(motion_file)
        for motion in motions:
            dt = 1.0 / motion.fps
            weight = None
            self.motion.append((
                motion.pos[:,key_links],
                motion.orient[:,key_links],
                motion.lin_vel[:,key_links],
                motion.ang_vel[:,key_links],
                motion.local_q[:,controllable_links],
                motion.local_p[:,controllable_links],
                motion.local_vel[:,controllable_links],
                dt, weight
            ))

    def sample(self, n, truncate_time=None, rand_rot_noise=0.0):
        motion_ids = np.random.choice(len(self.motion), size=n, p=self.motion_weight, replace=True)
        phase = np.random.uniform(low=0.0, high=1.0, size=motion_ids.shape)
        motion_len = self.motion_length[motion_ids]
        if truncate_time is not None:
            motion_len = np.maximum(motion_len - truncate_time, 0)
        motion_time = phase * motion_len
        if rand_rot_noise > 0:
            rand_rot = get_random_orientation_error(3*len(self.motion), rand_rot_noise)
            self.rand_rot = rand_rot.reshape(len(self.motion),-1,4).to(self.device)
            self.rand_rot[:,0,0] = 0.0
            self.rand_rot[:,0,1] = 0.0
            self.rand_rot[:,0,2] = 0.0
            self.rand_rot[:,0,3] = 1.0
            return motion_ids, motion_time, None
        else:
            self.rand_rot = None
            return motion_ids, motion_time, None

    @torch.no_grad
    def state(self, motion_ids, motion_times, start_times=None, with_joint_tensor=True, key_links=None, use_rand_rot=False):
        motion_ids = torch.from_numpy(motion_ids)
        motion_times = torch.from_numpy(motion_times).to(device=self.device, dtype=torch.float)
        if start_times is not None:
            start_times = torch.from_numpy(start_times).to(device=self.device, dtype=torch.float)
        n_frames = self.motion_n_frames_tensor[motion_ids]
        motion_len = self.motion_length_tensor[motion_ids]
        dt = self.motion_dt_tensor[motion_ids]
        motion_id_offset = self.motion_tensor_offset[motion_ids]

        fid0 = (motion_times / motion_len).clip_(min=0, max=1).mul_(n_frames).to(torch.int)
        fid1 = (fid0+1).clip_(max=n_frames)
        frac = (motion_times - fid0*dt).div_(dt).clip_(max=1).view(-1, 1, 1)
        
        fid0.add_(motion_id_offset)
        fid1.add_(motion_id_offset)

        # Get the link and joint tensors
        if key_links is not None:
            motion_link_pos_tensor = self.motion_link_pos_tensor[:, key_links]
            motion_link_orient_tensor = self.motion_link_orient_tensor[:, key_links]
            motion_link_vel_tensor = self.motion_link_vel_tensor[:, key_links]
        else:
            motion_link_pos_tensor = self.motion_link_pos_tensor
            motion_link_orient_tensor = self.motion_link_orient_tensor
            motion_link_vel_tensor = self.motion_link_vel_tensor

        link_pos0 = motion_link_pos_tensor[fid0]
        link_pos1 = motion_link_pos_tensor[fid1]
        link_orient0 = motion_link_orient_tensor[fid0]
        link_orient1 = motion_link_orient_tensor[fid1]
        link_vel = motion_link_vel_tensor[fid0]
        if with_joint_tensor: # Joints tensor are shared across different instances
            joint_q0 = self.motion_joint_q_tensor[fid0]
            joint_q1 = self.motion_joint_q_tensor[fid1]
            if self.has_translation_joint:
                joint_p0 = self.motion_joint_p_tensor[fid0]
                joint_p1 = self.motion_joint_p_tensor[fid1]
            joint_vel = self.motion_joint_vel_tensor[fid1]

        one_frac = 1.0-frac
        link_pos = link_pos0.mul_(one_frac).add_(frac*link_pos1)
        link_orient = slerp(link_orient0, link_orient1, frac)
        if self.rand_rot is not None and use_rand_rot:
            rand_rot = self.rand_rot[motion_ids]
            link_orient_ = quatmultiply(link_orient, rand_rot)
            beta = ((motion_times-start_times)/(motion_len-start_times)).clip_(min=0,max=1).view(-1,1,1)
            link_orient = slerp(link_orient, link_orient_, beta)
        link_tensor = torch.cat((link_pos, link_orient, link_vel), -1)
        if with_joint_tensor:
            joint_q = slerp(joint_q0, joint_q1, frac)
            if self.has_translation_joint:
                joint_p = joint_p0.mul_(one_frac).add_(frac*joint_p1)
                joint_pos = (quat2expmap(joint_q) + joint_p).view(joint_q.size(0), -1)[:, self.dofs]
            else:
                joint_pos = (quat2expmap(joint_q)).view(joint_q.size(0), -1)[:, self.dofs]
            joint_vel = joint_vel.view(joint_q.size(0), -1)[:, self.dofs]
            joint_tensor = torch.stack((joint_pos, joint_vel), -1)
            return link_tensor, joint_tensor
        else:
            return link_tensor