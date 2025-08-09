

from tml_humanoid.utils.common.constant import _G1_29DOF_NO_FEET_ISAAC_XML
import os

from tml_humanoid.src_train.sim_rl.config_tracking_29 import (
    env_cls,
    env_params,
    training_params,
    discriminators
)

env_cls = "HumanoidTrackingTaskTrainingEnv"

# update the env_params 
## For example add random push
env_params["fps"] = 50
env_params["episode_length"] = 1000
env_params["max_push_vel"] = 0.0
env_params["character_model"] = str(_G1_29DOF_NO_FEET_ISAAC_XML)
## Add Domain Randomization
env_params["use_domain_rand"] = True
env_params["friction_range"] = [0.5, 1.25]
env_params["mass_range"] = [-3.0, 3.0]
env_params["stiffness_range"] = [0.7, 1.3]
env_params["reward_weights"]["feet_in_air"] = 0.8
env_params["reward_weights"]["alive"] = 0.0
env_params["reward_weights"]["energy"] = 0.001
env_params["reward_weights"]["feet_sliding"] = 0.5
env_params["reward_weights"]["joint_deviation"] = 0.0
env_params["reward_weights"]["feet_contact_force"] = 0.0
env_params["reward_weights"]["slow_motion"] = 0.0
env_params["reward_weights"]["feet_height"] = 0.0
env_params["reward_weights"]["action_rate"] = 0.0
env_params["reward_weights"]["eef_tracking"] = 1.0
env_params["reward_weights"]["joint_tracking"] = 0.0
env_params["reward_weights"]["feet_stumble"] = 0.5
env_params["too_far_thresh"] = 1.5
env_params["actor_obs_index"] = None
env_params["obs_tracking_quat"] = True
env_params["wrist_perturb_noise"] = 0.2
env_params["vel_noise"] = 1.0
env_params["delay_prob"] = 1.0
env_params["track_hands"] = True
env_params["local_obs"] = True
env_params["use_dq"] = True
env_params["use_omega"] = False
env_params["obs_horizon"] = 5
env_params["obs_frame_skip"] = 6
env_params["n_dof"] = 29
env_params["action_noise"] = 0.0
env_params["delay_steps"] = 1
env_params["ob_horizon"] = 6
env_params["obs_action"] = False

training_params["num_envs"] = 1024
training_params["use_rnn"] = True
training_params["terminate_reward"] = -50
training_params["mirror_loss"] = 0.0
training_params["residual"] = False
training_params["max_epochs"] = 100000
training_params["save_interval"] = 10000
#training_params["critic_lr"] = 2e-5

discriminators = {
    "_/upper_body" : dict(
        parent_link = 'pelvis',
        motion_file = "../../data/AMASS/ref_motion_apr20_29gan.pkl",
        key_links = [
    'left_shoulder_pitch_link',
    'left_shoulder_roll_link',
    'left_shoulder_yaw_link',
    'left_elbow_link',
    # 'left_wrist_roll_link',
    # 'left_wrist_pitch_link',
    # 'left_wrist_yaw_link',
    'left_hand_track_site',
    'right_shoulder_pitch_link',
    'right_shoulder_roll_link',
    'right_shoulder_yaw_link',
    'right_elbow_link',
    # 'right_wrist_roll_link',
    # 'right_wrist_pitch_link',
    # 'right_wrist_yaw_link',
    'right_hand_track_site'
]),
    "_/lower_body" : dict(
        #parent_link = 'pelvis', 
        motion_file = "../../data/AMASS/ref_motion_apr20_29gan.pkl",
        key_links = ['pelvis',
                     'waist_yaw_link',
                     'waist_roll_link',
                     'torso_link',
                     'head_track_site',
                     'left_hip_pitch_link',
                     'left_hip_roll_link',
                     'left_hip_yaw_link',
                     'left_knee_link',
                     'left_ankle_pitch_link',
                     'left_ankle_roll_link',
                     'right_hip_pitch_link',
                     'right_hip_roll_link',
                     'right_hip_yaw_link',
                     'right_knee_link',
                     'right_ankle_pitch_link',
                     'right_ankle_roll_link'])
}