#!/usr/bin/env python3
"""
The ICCGANHumanoid in Isaac Gym

ICCGAN -> A GAN-Like Approach for Physics-Based Imitation Learning and Interactive Character Control

Author: @Zi-ang-Cao, @Ericcsr, @xupei0610
Date: Jan 2025
"""


from typing import Callable, Optional, Union, List, Dict, Any
import os
import torch

from tml_humanoid.utils.transformations.isaac_related import (
    heading_zup,
    axang2quat,
    rotatepoint,
    quatconj,
    quatmultiply,
    quatdiff_normalized,
    quat2axang,
    expmap2quat,
    orientation_error,
    add_random_orientation_error,
    mirror_quaternion
)
import numpy as np

from tml_humanoid.envs.base.isaac_gym_base_env import IsaacEnvWrapper
from tml_humanoid.utils.ref_motion.amass_ref_motion import ReferenceMotion


class DiscriminatorConfig(object):
    def __init__(
        self,
        key_links: Optional[List[str]] = None,
        ob_horizon: Optional[int] = None,
        parent_link: Optional[str] = None,
        local_pos: Optional[bool] = None,
        replay_speed: Optional[str] = None,
        motion_file: Optional[str] = None,
        weight: Optional[float] = None,
    ):
        self.motion_file = motion_file
        self.key_links = key_links
        self.local_pos = local_pos
        self.parent_link = parent_link
        self.replay_speed = replay_speed
        self.ob_horizon = ob_horizon
        self.weight = weight


class ICCGANHumanoid(IsaacEnvWrapper):

    CHARACTER_MODEL = os.path.join("assets", "humanoid.xml")
    CONTACTABLE_LINKS = ["right_foot", "left_foot"]
    UP_AXIS = 2

    GOAL_DIM = 0
    GOAL_REWARD_WEIGHT = None
    ENABLE_GOAL_TIMER = False
    GOAL_TENSOR_DIM = None

    OB_HORIZON = 4
    KEY_LINKS = None  # All links
    PARENT_LINK = None  # root link

    def __init__(
        self,
        *args,
        motion_file: str,
        discriminators: Dict[str, DiscriminatorConfig],
        **kwargs
    ):
        contactable_links = kwargs.get("contactable_links", self.CONTACTABLE_LINKS)
        goal_reward_weight = kwargs.get("goal_reward_weight", self.GOAL_REWARD_WEIGHT)
        self.enable_goal_timer = kwargs.get("enable_goal_timer", self.ENABLE_GOAL_TIMER)
        self.goal_tensor_dim = kwargs.get("goal_tensor_dim", self.GOAL_TENSOR_DIM)
        self.ob_horizon = kwargs.get("ob_horizon", self.OB_HORIZON)
        self.key_links = kwargs.get("key_links", self.KEY_LINKS)
        self.parent_link = kwargs.get("parent_link", self.PARENT_LINK)
        super().__init__(*args, **kwargs)

        n_envs = len(self.envs)
        n_links = self.char_link_tensor.size(1)
        n_dofs = self.char_joint_tensor.size(1)

        if contactable_links is None:
            self.contactable_links = None
        else:
            # contact = np.zeros((n_envs, n_links), dtype=bool)
            contact = np.full((n_envs, n_links), 0.15)
            if type(contactable_links) != dict:
                contactable_links = {link: -10000 for link in contactable_links}
            for link, h in contactable_links.items():
                lids = []
                for actor in self.actors:
                    lid = self.gym.find_actor_rigid_body_handle(
                        self.envs[0], actor, link
                    )
                    if lid >= 0:
                        contact[:, lid] = h
                        lids.append(lid)
                if not lids:
                    print("[Warning] Unrecognized contactable link {}".format(link))
            self.contactable_links = torch.tensor(contact, dtype=torch.float32).to(
                self.contact_force_tensor.device
            )

        if goal_reward_weight is not None:
            reward_weights = torch.empty(
                (len(self.envs), self.rew_dim), dtype=torch.float32, device=self.device
            )
            if not hasattr(goal_reward_weight, "__len__"):
                goal_reward_weight = [goal_reward_weight]
            assert self.rew_dim == len(goal_reward_weight), "{} vs {}".format(
                self.rew_dim, len(goal_reward_weight)
            )
            for i, w in zip(range(self.rew_dim), goal_reward_weight):
                reward_weights[:, i] = w
        elif self.rew_dim:
            goal_reward_weight = []
            assert self.rew_dim == len(goal_reward_weight), "{} vs {}".format(
                self.rew_dim, len(goal_reward_weight)
            )

        n_comp = len(discriminators) + self.rew_dim
        if n_comp > 1:
            self.reward_weights = torch.zeros(
                (n_envs, n_comp), dtype=torch.float32, device=self.device
            )
            weights = [
                disc.weight
                for _, disc in discriminators.items()
                if disc.weight is not None
            ]
            total_weights = sum(weights) if weights else 0
            assert (
                total_weights <= 1
            ), "Discriminator weights must not be greater than 1."
            n_unassigned = len(discriminators) - len(weights)
            rem = 1 - total_weights
            for disc in discriminators.values():
                if disc.weight is None:
                    disc.weight = rem / n_unassigned
                elif n_unassigned == 0:
                    disc.weight /= total_weights
        else:
            self.reward_weights = None

        self.discriminators = dict()
        max_ob_horizon = self.ob_horizon + 1
        for i, (id, config) in enumerate(discriminators.items()):
            if config.key_links is None:
                key_links = None
            else:
                key_links = []
                for link in config.key_links:
                    for actor in self.actors:
                        lid = self.gym.find_actor_rigid_body_handle(
                            self.envs[0], actor, link
                        )
                        if lid != -1:
                            key_links.append(lid)
                            break
                    assert lid != -1, "Unrecognized key link {}".format(link)
                key_links = sorted(key_links)
            if config.parent_link is None:
                parent_link = None
            else:
                for j in self.actors:
                    parent_link = self.gym.find_actor_rigid_body_handle(
                        self.envs[0], j, config.parent_link
                    )
                    if parent_link != -1:
                        break
                assert parent_link != -1, "Unrecognized parent link {}".format(
                    parent_link
                )
            assert key_links is None or all(lid >= 0 for lid in key_links)
            assert parent_link is None or parent_link >= 0
            config.parent_link = parent_link
            config.key_links = key_links

            if config.motion_file is None:
                config.motion_file = motion_file
            if config.ob_horizon is None:
                config.ob_horizon = self.ob_horizon + 1
            config.id = i
            config.name = id
            self.discriminators[id] = config
            if self.reward_weights is not None:
                self.reward_weights[:, i] = config.weight
            max_ob_horizon = max(max_ob_horizon, config.ob_horizon) # TODO: Bug?

        if max_ob_horizon != self.state_hist.size(0):
            self.state_hist = torch.zeros(
                (max_ob_horizon, *self.state_hist.shape[1:]),
                dtype=self.root_tensor.dtype,
                device=self.device,
            )
        if self.reward_weights is None:
            self.reward_weights = torch.ones(
                (n_envs, 1), dtype=torch.float32, device=self.device
            )
        elif self.rew_dim > 0:
            if self.rew_dim > 1:
                self.reward_weights *= 1 - reward_weights.sum(dim=-1, keepdim=True)
            else:
                self.reward_weights *= 1 - reward_weights
            self.reward_weights[:, -self.rew_dim :] = reward_weights

        self.info["ob_seq_lens"] = torch.zeros_like(self.lifetime)  # dummy result
        self.goal_dim = self.GOAL_DIM
        self.state_dim = (self.ob_dim - self.goal_dim) // self.ob_horizon
        if self.discriminators:
            self.info["disc_obs"] = self.observe_disc(self.state_hist)  # dummy result
            self.info["disc_obs_expert"] = self.info["disc_obs"]  # dummy result
            self.disc_dim = {
                name: ob.size(-1) for name, ob in self.info["disc_obs"].items()
            }
        else:
            self.disc_dim = {}

        self.ref_motion, self.root_links = self.build_motion_lib(motion_file)
        self.sampling_workers = []
        self.real_samples = []

    def build_motion_lib(self, motion_file):
        ref_motion = ReferenceMotion(
            motion_file=motion_file,
            character_model=self.character_model,
            load_joint_data=True,
            device=self.device,
        )
        root_links = [i for i, p in enumerate(ref_motion.skeleton.parents) if p == -1]
        return ref_motion, root_links

    def __del__(self):
        if hasattr(self, "sampling_workers"):
            for p in self.sampling_workers:
                p.terminate()
            for p in self.sampling_workers:
                p.join()
        super().__del__()

    def reset_done(self):
        obs, info = super().reset_done()
        info["ob_seq_lens"] = self.ob_seq_lens
        info["reward_weights"] = self.reward_weights
        return obs, info

    def reset(self):
        if self.goal_tensor is not None:
            self.goal_tensor.zero_()
            if self.goal_timer is not None:
                self.goal_timer.zero_()
        super().reset()

    def reset_envs(self, env_ids):
        super().reset_envs(env_ids)
        self.reset_goal(env_ids)

    def reset_goal(self, env_ids):
        pass

    def step(self, actions):
        obs, rews, dones, info = super().step(actions)
        if self.discriminators and self.training:
            info["disc_obs"] = self.observe_disc(self.state_hist)
            info["disc_obs_expert"] = self.fetch_real_samples()
        return obs, rews, dones, info

    def overtime_check(self):
        if self.goal_timer is not None:
            self.goal_timer -= 1
            env_ids = torch.nonzero(self.goal_timer <= 0).view(-1)
            if len(env_ids) > 0:
                self.reset_goal(env_ids)
        return super().overtime_check()

    def termination_check(self):
        if self.contactable_links is None:
            return torch.zeros_like(self.done)

        contacted = torch.any(
            self.char_contact_force_tensor.abs() > 1.0, dim=-1
        )  # N x n_links
        too_low = (
            self.link_pos[..., self.UP_AXIS] < self.contactable_links
        )  # N x n_links

        terminate = torch.any(torch.logical_and(contacted, too_low), -1)  # N x
        terminate *= self.lifetime > 1
        return terminate

    def init_state(self, env_ids):
        motion_ids, motion_times = self.ref_motion.sample(len(env_ids))
        ref_link_tensor, ref_joint_tensor = self.ref_motion.state(
            motion_ids, motion_times
        )
        return ref_link_tensor[:, self.root_links], ref_link_tensor, ref_joint_tensor

    def create_tensors(self):
        super().create_tensors()
        n_dofs = sum(
            [self.gym.get_actor_dof_count(self.envs[0], actor) for actor in self.actors]
        )
        n_links = sum(
            [
                self.gym.get_actor_rigid_body_count(self.envs[0], actor)
                for actor in self.actors
            ]
        )
        self.root_pos, self.root_orient = (
            self.root_tensor[:, 0, :3],
            self.root_tensor[:, 0, 3:7],
        )
        self.root_lin_vel, self.root_ang_vel = (
            self.root_tensor[:, 0, 7:10],
            self.root_tensor[:, 0, 10:13],
        )
        self.char_root_tensor = self.root_tensor[:, 0]
        if self.link_tensor.size(1) > n_links:
            self.link_pos, self.link_orient = (
                self.link_tensor[:, :n_links, :3],
                self.link_tensor[:, :n_links, 3:7],
            )
            self.link_lin_vel, self.link_ang_vel = (
                self.link_tensor[:, :n_links, 7:10],
                self.link_tensor[:, :n_links, 10:13],
            )
            self.char_link_tensor = self.link_tensor[:, :n_links]
        else:
            self.link_pos, self.link_orient = (
                self.link_tensor[..., :3],
                self.link_tensor[..., 3:7],
            )
            self.link_lin_vel, self.link_ang_vel = (
                self.link_tensor[..., 7:10],
                self.link_tensor[..., 10:13],
            )
            self.char_link_tensor = self.link_tensor
        if self.joint_tensor.size(1) > n_dofs:
            self.joint_pos, self.joint_vel = (
                self.joint_tensor[:, :n_dofs, 0],
                self.joint_tensor[:, :n_dofs, 1],
            )
            self.char_joint_tensor = self.joint_tensor[:, :n_dofs]
        else:
            self.joint_pos, self.joint_vel = (
                self.joint_tensor[..., 0],
                self.joint_tensor[..., 1],
            )
            self.char_joint_tensor = self.joint_tensor

        self.char_contact_force_tensor = self.contact_force_tensor[:, :n_links]

        self.state_hist = torch.empty(
            (self.ob_horizon + 1, len(self.envs), n_links * 13),
            dtype=self.root_tensor.dtype,
            device=self.device,
        )

        if self.key_links is None:
            self.key_links = None
        else:
            key_links = []
            for link in self.key_links:
                for actor in self.actors:
                    lid = self.gym.find_actor_rigid_body_handle(
                        self.envs[0], actor, link
                    )
                    if lid != -1:
                        key_links.append(lid)
                        break
                assert lid != -1, "Unrecognized key link {}".format(link)
            self.key_links = key_links
        if self.parent_link is None:
            self.parent_link = None
        else:
            for actor in self.actors:
                lid = self.gym.find_actor_rigid_body_handle(
                    self.envs[0], actor, self.parent_link
                )
                if lid != -1:
                    parent_link = lid
                    break
            assert lid != -1, "Unrecognized parent link {}".format(self.parent_link)
            self.parent_link = parent_link
        if self.goal_tensor_dim:
            try:
                self.goal_tensor = [
                    torch.zeros(
                        (len(self.envs), dim),
                        dtype=self.root_tensor.dtype,
                        device=self.device,
                    )
                    for dim in self.goal_tensor_dim
                ]
            except TypeError:
                self.goal_tensor = torch.zeros(
                    (len(self.envs), self.goal_tensor_dim),
                    dtype=self.root_tensor.dtype,
                    device=self.device,
                )
        else:
            self.goal_tensor = None
        self.goal_timer = (
            torch.zeros((len(self.envs),), dtype=torch.int32, device=self.device)
            if self.enable_goal_timer
            else None
        )

    def observe(self, env_ids=None):
        self.ob_seq_lens = (
            self.lifetime + 1
        )  # (self.lifetime+1).clip(max=self.state_hist.size(0)-1)
        n_envs = len(self.envs)
        if env_ids is None or len(env_ids) == n_envs:
            self.state_hist[:-1] = self.state_hist[1:].clone()
            # Should use
            self.state_hist[-1] = self.char_link_tensor.view(n_envs, -1)
            env_ids = None
        else:
            n_envs = len(env_ids)
            self.state_hist[:-1, env_ids] = self.state_hist[1:, env_ids].clone()
            self.state_hist[-1, env_ids] = self.char_link_tensor[env_ids].view(
                n_envs, -1
            )
        return self._observe(env_ids)

    def _observe(self, env_ids):
        if env_ids is None:
            return observe_iccgan(
                self.state_hist[-self.ob_horizon : len(self.state_hist)],
                self.ob_seq_lens,
                self.key_links,
                self.parent_link,
            ).flatten(start_dim=1)
        else:
            return observe_iccgan(
                self.state_hist[-self.ob_horizon :len(self.state_hist)][:, env_ids],
                self.ob_seq_lens[env_ids],
                self.key_links,
                self.parent_link,
            ).flatten(start_dim=1)

    def observe_disc(self, state):
        seq_len = self.info["ob_seq_lens"] + 1
        res = dict()
        if torch.is_tensor(state):
            # fake
            for id, disc in self.discriminators.items():
                res[id] = observe_iccgan(
                    state[-disc.ob_horizon :],
                    seq_len,
                    disc.key_links,
                    disc.parent_link,
                    include_velocity=False,
                    local_pos=disc.local_pos,
                )
            return res
        else:
            # real
            seq_len_ = dict()
            for disc_name, s in state.items():
                disc = self.discriminators[disc_name]
                res[disc_name] = observe_iccgan(
                    s[-disc.ob_horizon :],
                    seq_len,
                    disc.key_links,
                    disc.parent_link,
                    include_velocity=False,
                    local_pos=disc.local_pos,
                )
                seq_len_[disc_name] = seq_len
            return res, seq_len_

    def fetch_real_samples(self):
        if not self.real_samples:
            if not self.sampling_workers:
                self.disc_ref_motion = {}
                import torch.multiprocessing as mp

                mp.set_start_method("spawn")
                manager = mp.Manager()
                seed = np.random.get_state()[1][0]
                for n, config in self.discriminators.items():
                    q = manager.Queue(maxsize=1)
                    self.disc_ref_motion[n] = q
                    key_links = None if config.key_links is None else config.key_links
                    if key_links is None:  # all links are key links and observable
                        parent_link_index = config.parent_link
                        key_links_index = None
                    elif (
                        config.parent_link is None
                    ):  # parent link is the root, ensure it appears as the first in the key link list
                        parent_link_index = None
                        if 0 in key_links:
                            key_links = [0] + [
                                _ for _ in key_links if _ != 0
                            ]  # root link is the first key links
                            key_links_index = None  # all links in the key link list are key links for observation
                        else:
                            key_links = [
                                0
                            ] + key_links  # the root link in the key link list but not for observation
                            key_links_index = list(range(1, len(key_links) + 1))
                    else:
                        if config.parent_link in key_links:
                            key_links_index = None
                        else:
                            key_links_index = list(range(1, len(key_links) + 1))
                            key_links = [config.parent_link] + key_links
                        parent_link_index = key_links.index(config.parent_link)
                    p = mp.Process(
                        target=self.__class__.ref_motion_sample,
                        args=(
                            q,
                            seed + 1 + config.id,
                            self.step_time,
                            len(self.envs),
                            config.ob_horizon,
                            key_links_index,
                            parent_link_index,
                            config.local_pos,
                            config.replay_speed,
                            dict(
                                motion_file=config.motion_file,
                                character_model=self.character_model,
                                key_links=key_links, # Seems to be a bug...
                                device=self.device,
                            ),
                        ),
                    )
                    p.start()
                    self.sampling_workers.append(p)

            self.real_samples = [
                {n: None for n in self.disc_ref_motion.keys()} for _ in range(128)
            ]
            for n, q in self.disc_ref_motion.items():
                for i, v in enumerate(q.get()):
                    self.real_samples[i][n] = v.to(self.device)
        return self.real_samples.pop()

    @staticmethod
    def ref_motion_sample(
        queue,
        seed,
        step_time,
        n_inst,
        ob_horizon,
        key_links,
        parent_link,
        local_pos,
        replay_speed,
        kwargs,
    ):
        np.random.seed(seed)
        torch.set_num_threads(1)
        lib = ReferenceMotion(**kwargs)
        if replay_speed is not None:
            replay_speed = eval(replay_speed)
        while True:
            obs = []
            for _ in range(128):
                if replay_speed is None:
                    dt = step_time
                else:
                    dt = step_time * replay_speed(n_inst)
                motion_ids, motion_times0, _ = lib.sample(
                    n_inst, truncate_time=dt * (ob_horizon - 1)
                )
                motion_ids = np.tile(motion_ids, ob_horizon)
                motion_times = np.concatenate(
                    (
                        motion_times0,
                        *[motion_times0 + dt * i for i in range(1, ob_horizon)],
                    )
                )
                link_tensor = lib.state(
                    motion_ids, motion_times, with_joint_tensor=False
                )
                samples = link_tensor.view(ob_horizon, n_inst, -1)
                ob = observe_iccgan(
                    samples,
                    None,
                    key_links,
                    parent_link,
                    include_velocity=False,
                    local_pos=local_pos,
                )
                obs.append(ob.cpu())
            queue.put(obs)


@torch.jit.script
def observe_iccgan(
    state_hist: torch.Tensor,
    seq_len: Optional[torch.Tensor] = None,
    key_links: Optional[List[int]] = None,
    parent_link: Optional[int] = None,
    include_velocity: bool = True,
    local_pos: Optional[bool] = None,
    noise_level: float = 0.0,
    mirror: bool = False,
    force_local: Optional[bool] = False,
):
    # state_hist: L x N x (1+N_links) x 13

    UP_AXIS = 2
    n_hist = state_hist.size(0)
    n_inst = state_hist.size(1)

    link_tensor = state_hist.view(n_hist, n_inst, -1, 13)
    if key_links is None:
        link_pos, link_orient = link_tensor[..., :3], link_tensor[..., 3:7]
    else:
        link_pos, link_orient = (
            link_tensor[:, :, key_links, :3],
            link_tensor[:, :, key_links, 3:7],
        )

    if parent_link is None:
        root_tensor = state_hist[..., :13]
        if local_pos is True or force_local is True:
            origin = (
                root_tensor[:, :, :3]
                + torch.randn(root_tensor[:, :, :3].shape, device=root_tensor.device)
                * noise_level
            )  # L x N x 3
            orient = add_random_orientation_error(
                root_tensor[:, :, 3:7].view(-1, 4), noise_level
            ).view(
                root_tensor[:, :, 3:7].shape
            )  # L x N x 4
        else:  # only most recent
            origin = (
                root_tensor[-1, :, :3]
                + torch.randn(root_tensor[-1, :, :3].shape, device=root_tensor.device)
                * noise_level
            )  # N x 3
            orient = add_random_orientation_error(
                root_tensor[-1, :, 3:7], noise_level
            )  # N x 4

        heading = heading_zup(orient)  # (L x) N
        up_dir = torch.zeros_like(origin)
        up_dir[..., UP_AXIS] = 1  # (L x) N x 3
        orient_inv = axang2quat(up_dir, -heading)  # (L x) N x 4
        orient_inv = orient_inv.view(-1, n_inst, 1, 4)  # L x N x 1 x 4 or 1 x N x 1 x 4

        origin = origin.clone()
        if force_local is False:
            origin[..., UP_AXIS] = 0  # (L x) N x 3
        origin.unsqueeze_(-2)  # (L x) N x 1 x 3
    else:
        if local_pos is True or local_pos is None:
            origin = link_tensor[:, :, parent_link, :3]  # L x N x 3
            orient = link_tensor[:, :, parent_link, 3:7]  # L x N x 4
        else:
            origin = link_tensor[-1, :, parent_link, :3]  # N x 3
            orient = link_tensor[-1, :, parent_link, 3:7]  # N x 4
        orient_inv = quatconj(orient)  # L x N x 4
        orient_inv = orient_inv.view(-1, n_inst, 1, 4)  # L x N x 1 x 4 or 1 x N x 1 x 4
        origin = origin.unsqueeze(-2)  # (L x) N x 1 x 3

    ob_link_pos = link_pos - origin  # L x N x n_links x 3
    ob_link_pos = rotatepoint(orient_inv, ob_link_pos)
    ob_link_orient = quatmultiply(orient_inv, link_orient)  # L x N x n_links x 4 # DEBUG
    if mirror:
        ob_link_pos[:,:,:,1] *= -1
        ob_link_orient = mirror_quaternion(ob_link_orient)
    if include_velocity:
        if key_links is None:
            link_lin_vel, link_ang_vel = link_tensor[..., 7:10], link_tensor[..., 10:13]
        else:
            link_lin_vel, link_ang_vel = (
                link_tensor[:, :, key_links, 7:10],
                link_tensor[:, :, key_links, 10:13],
            )
        ob_link_lin_vel = rotatepoint(orient_inv, link_lin_vel)  # L x N x n_links x 3
        ob_link_ang_vel = rotatepoint(orient_inv, link_ang_vel)  # L x N x n_links x 3
        ob = torch.cat(
            (ob_link_pos, ob_link_orient, ob_link_lin_vel, ob_link_ang_vel), -1
        )  # L x N x n_links x 13
    else:
        ob = torch.cat((ob_link_pos, ob_link_orient), -1)  # L x N x n_links x 7
    ob = ob.view(n_hist, n_inst, -1)  # L x N x (n_links x 7 or 13)

    ob1 = ob.permute(1, 0, 2)  # N x L x (n_links x 7 or 13)
    if seq_len is None:
        return ob1

    ob2 = torch.zeros_like(ob1)
    arange = torch.arange(
        n_hist, dtype=seq_len.dtype, device=seq_len.device
    ).unsqueeze_(0)
    seq_len_ = seq_len.unsqueeze(1)
    mask1 = arange > (n_hist - 1) - seq_len_
    mask2 = arange < seq_len_
    ob2[mask2] = ob1[mask1]
    return ob2
