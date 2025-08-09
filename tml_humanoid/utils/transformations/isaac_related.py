#!/usr/bin/env python3
"""
Isaac Gym related transformations

Author: @Zi-ang-Cao, @Ericcsr, @xupei0610
Date: Jan 2025
"""


from typing import Tuple
import torch
from torch.nn import functional as F


@torch.jit.script
def quat_mul(a, b):
    assert a.shape == b.shape
    shape = a.shape
    a = a.reshape(-1, 4)
    b = b.reshape(-1, 4)

    x1, y1, z1, w1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    x2, y2, z2, w2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)

    quat = torch.stack([x, y, z, w], dim=-1).view(shape)

    return quat

@torch.jit.script
def quat_conjugate(a):
    shape = a.shape
    a = a.reshape(-1, 4)
    return torch.cat((-a[:, :3], a[:, -1:]), dim=-1).view(shape)

@torch.jit.script
def z_direction_loss(actual_z, expected_z=torch.tensor([0.0, 0.0, 1.0])):
    """
    Computes a loss representing the difference between the actual z-axis direction 
    of the feet link and the expected z direction [0, 0, 1].
    
    Args:
        actual_z (torch.Tensor): Tensor of shape (N, 3) representing the actual z directions.
        expected_z (torch.Tensor): Tensor of shape (3,) representing the expected z direction.
    Defaults to [0, 0, 1].
    
    Returns:
        torch.Tensor: A scalar loss value.
    """
    # Ensure expected_z is on the same device as actual_z and normalize it.
    expected_z = expected_z.to(actual_z.device)
    expected_z = F.normalize(expected_z, dim=0)
    
    # Normalize actual z directions.
    actual_z_norm = F.normalize(actual_z, dim=-1)
    
    # Compute cosine similarity between each actual z and expected z.
    cos_sim = torch.sum(actual_z_norm * expected_z, dim=-1)
    # Clamp the cosine values to avoid numerical issues with arccos.
    cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
    
    # Compute the angle (in radians) between the vectors.
    angles = torch.acos(cos_sim)
    
    # Return the mean squared angle as the loss.
    loss = angles ** 2
    return loss

@torch.jit.script
def extract_z_axis_from_quats(feet_quats: torch.Tensor):
    """
    Extracts the Z-axis direction from a batch of quaternions using PyTorch.
    
    Args:
        feet_quats (torch.Tensor): Tensor of shape (N, 4) where each row is a quaternion [x, y, z, w].
        
    Returns:
        torch.Tensor: Tensor of shape (N, 3) where each row is the Z-axis direction.
    """
    # Extract quaternion components for each of the N quaternions.
    x = feet_quats[:, 0]
    y = feet_quats[:, 1]
    z = feet_quats[:, 2]
    w = feet_quats[:, 3]
    
    # Compute the rotation matrices for each quaternion.
    # Each matrix is 3x3, and the resulting R has shape (N, 3, 3)
    R = torch.stack([
        torch.stack([1 - 2*(y**2 + z**2),   2*(x*y - w*z),       2*(x*z + w*y)], dim=1),
        torch.stack([2*(x*y + w*z),         1 - 2*(x**2 + z**2), 2*(y*z - w*x)], dim=1),
        torch.stack([2*(x*z - w*y),         2*(y*z + w*x),       1 - 2*(x**2 + y**2)], dim=1)
    ], dim=1)
    
    # Extract the third column (Z-axis) from each rotation matrix.
    feet_z_axis = R[:, :, 2]  # shape (N, 3)
    
    return feet_z_axis

@torch.jit.script
def rotatepoint(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # q_v = [v[0], v[1], v[2], 0]
    # return quatmultiply(quatmultiply(q, q_v), quatconj(q))[:-1]
    #
    # https://fgiesen.wordpress.com/2019/02/09/rotating-a-single-vector-using-a-quaternion/
    q_r = q[..., 3:4]
    q_xyz = q[..., :3]
    t = 2 * torch.linalg.cross(q_xyz, v)
    return v + q_r * t + torch.linalg.cross(q_xyz, t)


@torch.jit.script
def heading_zup(q: torch.Tensor) -> torch.Tensor:
    ref_dir = torch.zeros_like(q[..., :3])
    ref_dir[..., 0] = 1
    ref_dir = rotatepoint(q, ref_dir)
    return torch.atan2(ref_dir[..., 1], ref_dir[..., 0])


@torch.jit.script
def heading_yup(q: torch.Tensor) -> torch.Tensor:
    ref_dir = torch.zeros_like(q[..., :3])
    ref_dir[..., 0] = 1
    ref_dir = rotatepoint(q, ref_dir)
    return torch.atan2(-ref_dir[..., 2], ref_dir[..., 0])


@torch.jit.script
def quatnormalize(q: torch.Tensor) -> torch.Tensor:
    q = (1 - 2 * (q[..., 3:4] < 0).to(q.dtype)) * q
    return q / q.norm(p=2, dim=-1, keepdim=True)


@torch.jit.script
def quatmultiply(q0: torch.Tensor, q1: torch.Tensor):
    x0, y0, z0, w0 = torch.unbind(q0, -1)
    x1, y1, z1, w1 = torch.unbind(q1, -1)
    w = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1
    x = w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1
    y = w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1
    z = w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1
    return quatnormalize(torch.stack((x, y, z, w), -1))

@torch.jit.script
def mirror_quaternion(q: torch.Tensor) -> torch.Tensor:
    """
    Mirrors the input quaternion(s) with respect to the y-axis.
    
    Assumes that the last dimension of q is 4, in the order (x, y, z, w).
    The mirror transformation corresponds to:
        (x, y, z, w) -> (-x, y, -z, w)
    
    Args:
        q (torch.Tensor): A tensor of shape (..., 4) containing quaternion(s).

    Returns:
        torch.Tensor: A tensor of shape (..., 4) with the mirrored quaternion(s).
    """
    if q.size(-1) != 4:
        raise ValueError("The last dimension of the input tensor must be 4 (i.e. (x, y, z, w)).")
    
    # Create a tensor for the sign flips: flip x and z, leave y and w unchanged.
    q = q.clone()
    q[...,0] *= -1
    q[...,2] *= -1
    return q

@torch.jit.script
def quatconj(q: torch.Tensor):
    return torch.cat((-q[..., :3], q[..., -1:]), dim=-1)


@torch.jit.script
def axang2quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    # axis: n x 3
    # angle: n
    theta = (angle / 2).unsqueeze(-1)
    axis = axis / (axis.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-9))
    xyz = axis * torch.sin(theta)
    w = torch.cos(theta)
    return quatnormalize(torch.cat((xyz, w), -1))


@torch.jit.script
def quatdiff_normalized(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # quaternion representation of the rotation from unit vector a to b
    # need to check if a == -b
    # if a == -b: q = *a, 0         # 180 degree around any axis
    w = (a * b).sum(-1).add_(1)
    xyz = torch.linalg.cross(a, b)
    q = torch.cat((xyz, w.unsqueeze_(-1)), -1)
    return quatnormalize(q)


@torch.jit.script
def wrap2pi(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


@torch.jit.script
def quat2axang(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    w = q[..., 3]

    sin = torch.sqrt(1 - w * w)
    mask = sin > 1e-5

    angle = 2 * torch.acos(w)
    angle = wrap2pi(angle)
    axis = q[..., 0:3] / sin.unsqueeze_(-1)

    z_axis = torch.zeros_like(axis)
    z_axis[..., -1] = 1

    angle = torch.where(mask, angle, z_axis[..., 0])
    axis = torch.where(mask.unsqueeze_(-1), axis, z_axis)
    return axis, angle


@torch.jit.script
def quat2expmap(q: torch.Tensor) -> torch.Tensor:
    ax, ang = quat2axang(q)
    return ang.unsqueeze(-1) * ax


@torch.jit.script
def slerp(q0, q1, frac):
    c = (
        q0[..., 3] * q1[..., 3]
        + q0[..., 0] * q1[..., 0]
        + q0[..., 1] * q1[..., 1]
        + q0[..., 2] * q1[..., 2]
    )
    q1 = torch.where(c.unsqueeze_(-1) < 0, -q1, q1)

    c = c.abs_()
    s = torch.sqrt(1.0 - c * c)
    t = torch.acos(c)

    c1 = torch.sin((1 - frac) * t) / s
    c2 = torch.sin(frac * t) / s

    x = c1 * q0[..., 0:1] + c2 * q1[..., 0:1]
    y = c1 * q0[..., 1:2] + c2 * q1[..., 1:2]
    z = c1 * q0[..., 2:3] + c2 * q1[..., 2:3]
    w = c1 * q0[..., 3:4] + c2 * q1[..., 3:4]

    q = torch.cat((x, y, z, w), dim=-1)
    q = torch.where(s < 0.001, 0.5 * q0 + 0.5 * q1, q)
    q = torch.where(c >= 1, q0, q)
    return q


@torch.jit.script
def expmap2quat(rotvec: torch.Tensor) -> torch.Tensor:
    angle = rotvec.norm(p=2, dim=-1, keepdim=True)
    axis = rotvec / angle
    ref_angle = torch.zeros_like(angle)
    ref_axis = torch.zeros_like(rotvec)
    ref_axis[..., 0] = 1
    axis = torch.where(angle < 1e-5, ref_axis, axis)
    angle = torch.where(angle < 1e-5, ref_angle, angle)

    theta = angle / 2
    xyz = axis * torch.sin(theta)
    w = torch.cos(theta)
    return quatnormalize(torch.cat((xyz, w), -1))


@torch.jit.script
def orientation_error(desired, current):
    cc = quat_conjugate(current)
    q_r = quat_mul(desired, cc)
    return q_r[:, 0:3] * torch.sign(q_r[:, 3]).unsqueeze(-1)


@torch.jit.script
def quatmul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions q1, q2 in (x,y,z,w) format.
    Returns q = q1 * q2 in (x,y,z,w) format.
    """
    x1, y1, z1, w1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    x2, y2, z2, w2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2

    return torch.stack([x, y, z, w], dim=1)


@torch.jit.script
def add_random_orientation_error(
    quaternions: torch.Tensor, noise_level: float
) -> torch.Tensor:
    """
    Adds random orientation noise to a batch of quaternions.

    Args:
        quaternions (torch.Tensor): A tensor of shape (B,4) containing quaternions in (x, y, z, w) format.
        noise_level (float): Standard deviation of the random rotation angle (in radians).

    Returns:
        torch.Tensor: A new tensor of shape (B,4) with the perturbed quaternions (x, y, z, w).
    """
    # Ensure the input is (B,4)
    assert (
        quaternions.ndim == 2 and quaternions.shape[1] == 4
    ), "quaternions must be of shape (B,4)."

    B = quaternions.shape[0]

    # 1) Generate random rotation axes (uniform direction)
    random_axes = torch.randn(B, 3).to(quaternions.device)
    random_axes = random_axes / (random_axes.norm(dim=1, keepdim=True, p=2) + 1e-9)

    # 2) Generate random rotation angles (Gaussian with mean=0 and std=noise_level)
    random_angles = noise_level * torch.randn(B).to(quaternions.device)

    # 3) Convert axis-angle to quaternion (x,y,z,w)
    #    For a rotation of angle θ around a unit axis (ax,ay,az),
    #    q = [ax * sin(θ/2), ay * sin(θ/2), az * sin(θ/2), cos(θ/2)]
    half_angles = 0.5 * random_angles
    sin_half = torch.sin(half_angles)
    cos_half = torch.cos(half_angles)

    random_quats = torch.stack(
        [
            random_axes[:, 0] * sin_half,
            random_axes[:, 1] * sin_half,
            random_axes[:, 2] * sin_half,
            cos_half,
        ],
        dim=1,
    )

    # 4) Define a helper function for quaternion multiplication in (x,y,z,w) format

    # 5) "Add" the random orientation by quaternion multiplication
    #    Here, we do: new_quat = original_quat * noise_quat
    perturbed_quaternions = quatmul(quaternions, random_quats)

    # 6) Normalize the result to ensure it's a valid unit quaternion
    perturbed_quaternions = perturbed_quaternions / (
        perturbed_quaternions.norm(dim=1, keepdim=True, p=2) + 1e-9
    )

    return perturbed_quaternions

@torch.jit.script
def torch_rand_float(lower, upper, shape, device):
    # type: (float, float, Tuple[int, int], str) -> Tensor
    return (upper - lower) * torch.rand(*shape, device=device) + lower


@torch.jit.script
def get_random_orientation_error(num_quats: int, noise_level: float) -> torch.Tensor:
    """
    Adds random orientation noise to a batch of quaternions.

    Args:
        quaternions (torch.Tensor): A tensor of shape (B,4) containing quaternions in (x, y, z, w) format.
        noise_level (float): Standard deviation of the random rotation angle (in radians).

    Returns:
        torch.Tensor: A new tensor of shape (B,4) with the perturbed quaternions (x, y, z, w).
    """

    B = num_quats

    # 1) Generate random rotation axes (uniform direction)
    random_axes = torch.randn(B, 3)
    random_axes = random_axes / (random_axes.norm(dim=1, keepdim=True, p=2) + 1e-9)

    # 2) Generate random rotation angles (Gaussian with mean=0 and std=noise_level)
    random_angles = noise_level * torch.randn(B)

    # 3) Convert axis-angle to quaternion (x,y,z,w)
    #    For a rotation of angle θ around a unit axis (ax,ay,az),
    #    q = [ax * sin(θ/2), ay * sin(θ/2), az * sin(θ/2), cos(θ/2)]
    half_angles = 0.5 * random_angles
    sin_half = torch.sin(half_angles)
    cos_half = torch.cos(half_angles)

    random_quats = torch.stack(
        [
            random_axes[:, 0] * sin_half,
            random_axes[:, 1] * sin_half,
            random_axes[:, 2] * sin_half,
            cos_half,
        ],
        dim=1,
    )

    return random_quats / (random_quats.norm(dim=1, keepdim=True, p=2) + 1e-9)
