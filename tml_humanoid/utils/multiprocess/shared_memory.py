#!/usr/bin/env python3
"""
Utils of Shared Memory for multiprocessing communication -- both onboard controller & DP policy inference

Authors: @Zi-ang-Cao
Date: Aug 2024
"""

from termcolor import cprint
from multiprocessing.shared_memory import SharedMemory as SM
from multiprocessing.resource_tracker import unregister
import numpy as np
from multiprocessing import resource_tracker


def remove_shm_from_resource_tracker():
    """Monkey-patch multiprocessing.resource_tracker so SharedMemory won't be tracked

    More details at: https://bugs.python.org/issue38119
    """

    def fix_register(name, rtype):
        if rtype == "shared_memory":
            return
        return resource_tracker._resource_tracker.register(name, rtype)
    resource_tracker.register = fix_register

    def fix_unregister(name, rtype):
        if rtype == "shared_memory":
            return
        return resource_tracker._resource_tracker.unregister(name, rtype)
    resource_tracker.unregister = fix_unregister

    if "shared_memory" in resource_tracker._CLEANUP_FUNCS:
        del resource_tracker._CLEANUP_FUNCS["shared_memory"]


def find_shape_dtype(topic_name):
    if "leap_hand_joint" in topic_name:
        shape = (16,)
        dtype = np.float32
    else:
        if "time" in topic_name or "interval" in topic_name:
            shape = (1,)
            dtype = np.float64
        elif (
            ("needs" in topic_name) or ("is" in topic_name) or ("enable" in topic_name)
        ):
            shape = (1,)
            dtype = bool
        elif "joint" in topic_name:
            shape = (7,)
            dtype = np.float32
        elif "quat" in topic_name:
            shape = (4,)
            dtype = np.float32
        else:
            # default
            shape = (3,)
            dtype = np.float32
    return shape, dtype


def register_SHM(topic_name="global_ee_pos", shape_dtype_info=None,
                 just_close=False,
                 first_time_create=False,
                 verbose=False, pid=None):
    if just_close or first_time_create:
        try:
            array_shm = SM(name=topic_name)
            array_shm.close()
            array_shm.unlink()
            cprint(f"unlinked existing shared memory for [{topic_name}].", "red", "on_yellow", attrs=["bold"])
            if just_close:
                return
        except FileNotFoundError:
            if just_close:
                cprint(f"shared memory for {topic_name} is not found!", "red")
            if first_time_create:
                pass

    if shape_dtype_info is None:
        shape, dtype = find_shape_dtype(topic_name)
    else:
        shape = shape_dtype_info["shape"]
        dtype = shape_dtype_info["dtype"]


    if first_time_create:
        data = np.zeros(shape, dtype)
        data_shm = SM(name=topic_name, create=True, size=data.nbytes)
        cprint(f"created shared memory for {topic_name}.", "green")
    else:
        data_shm = SM(name=topic_name)
        try:
            data = np.ndarray(shape, dtype, buffer=data_shm.buf)
        except ValueError:
            cprint(f"shared memory for {topic_name}, shape={shape}, dtype={dtype}, buffer={data_shm.buf}!", "red")
            raise ValueError
        cprint(f"attached shared memory for {topic_name}.", "cyan")
    return data_shm, data


def create_all_SHM_topics(topic_list=["global_ee_pos"], info_dict=None,
                          just_close=False,
                          first_time_create=True, verbose=False, pid=None):
    for topic_name in topic_list:
        if info_dict is not None:
            # shape, dtype
            shape_dtype_info = info_dict["shm"][topic_name]
        else:
            shape_dtype_info = None
        register_SHM(topic_name, shape_dtype_info=shape_dtype_info,
                     just_close=just_close,
                     first_time_create=first_time_create, verbose=verbose,
                     pid=pid)


def set_log_dir(log_dir):
    # Ensure log_dir does not exceed 200 characters
    if len(log_dir) > 200:
        raise ValueError("log_dir exceeds the maximum allowed length of 200 characters")

    # Convert the string to bytes and pad it to ensure a fixed size
    byte_data = log_dir.encode('utf-8')
    padded_data = byte_data.ljust(200, b'\x00')  # Pad with null bytes to make it 200 bytes

    # Create or attach to a shared memory block
    try:
        shared_mem = SM(name='log_dir')
    except FileNotFoundError:
        raise ValueError("Shared memory for 'log_dir' not found. Set it first.")

    # Create a numpy array backed by the shared memory and copy the data
    shared_array = np.ndarray((200,), dtype=np.uint8, buffer=shared_mem.buf)
    shared_array[:] = np.frombuffer(padded_data, dtype=np.uint8)


def get_log_dir(fill_nan=True):
    # Attach to the existing shared memory block
    try:
        existing_shm = SM(name='log_dir')
    except FileNotFoundError:
        if fill_nan:
            return ""
        else:
            return None

    # Create a numpy array backed by the shared memory
    shared_array = np.ndarray((200,), dtype=np.uint8, buffer=existing_shm.buf)

    # Read the byte data and decode it back to a string, stripping any padding
    log_dir = shared_array.tobytes().decode('utf-8').rstrip('\x00')

    # Cleanup (you can choose to keep the memory open if needed)
    existing_shm.close()

    return log_dir


if __name__ == "__main__":
    from tml_humanoid.utils.common.print_util import refreshable_dict_display
    remove_shm_from_resource_tracker()
    topic_list = [
        "obs_state",
        "policy_obs_latency",
        "policy_obs_time",
        "policy_acs",
    ]
    shm_dict = dict()
    shm_info_dict = dict(
        obs_state=dict(
            shape=(2, 13),
            dtype=np.float32,
        ),
        policy_obs_latency=dict(
            shape=(1,),
            dtype=np.float64,
        ),
        policy_obs_time=dict(
            shape=(1,),
            dtype=np.float64,   # time must be float64
        ),
        policy_acs=dict(
            shape=(16, 2, 7),
            dtype=np.float32,
        ),
    )
    for topic_name in topic_list:
        shm_dict[f"{topic_name}_shm"], shm_dict[topic_name] = register_SHM(
            topic_name=topic_name,
            shape_dtype_info = shm_info_dict[topic_name]
        )

    import redis
    redis_clients = [redis.Redis(
        host="iprl-bot3" if i == 0 else "iprl-bot2",
        port=6379, decode_responses=False
    ) for i in range(2)]
    while True:
        var_dict = dict()
        log_dir = get_log_dir(fill_nan=False)
        if log_dir is None:
            var_dict["log_dir"] = "(none)"
        elif len(log_dir) == 0:
            var_dict["log_dir"] = "(empty string)"
        else:
            var_dict["log_dir"] = log_dir.split("/")[-1]

        import copy
        obs_state = copy.deepcopy(shm_dict["obs_state"])
        policy_obs_latency = copy.deepcopy(shm_dict["policy_obs_latency"]).item()
        policy_obs_time = copy.deepcopy(shm_dict["policy_obs_time"]).item()
        policy_acs = copy.deepcopy(shm_dict["policy_acs"])

        var_dict["robot1_global_arm_pos"] = obs_state[0, :3].tolist()
        var_dict["robot2_global_arm_pos"] = obs_state[1, :3].tolist()
        var_dict["robot1_ac0"] = policy_acs[0, 0].tolist()
        var_dict["robot2_ac0"] = policy_acs[0, 1].tolist()
        var_dict["pi_obs_latency"] = policy_obs_latency

        from datetime import datetime
        date_obj = datetime.fromtimestamp(policy_obs_time)
        var_dict["policy_obs_time"] = str(date_obj)

        import pickle
        for i, base_name in enumerate(["bot3", "bot2"]):
            try:
                read_dict = redis_clients[i].get(
                    f"{base_name}_global_EE_pose_with_gripper_status_dict"
                )
                pose_dict = pickle.loads(read_dict)
                var_dict[f"robot{i + 1}_base_pos"] = pose_dict["base_pose"].tolist()
                var_dict[f"robot{i + 1}_local_arm_pos"] = pose_dict["local_ee_posi"].tolist()
                var_dict[f"robot{i + 1}_gripper"] = int(pose_dict["gripper_status"].item())
                var_dict[f"robot{i + 1}_force"] = float(pose_dict["arm_force"][0])
                var_dict[f"robot{i + 1}_force_warning"] = int(pose_dict["arm_force_warning"])
                var_dict[f"robot{i + 1}_force_error"] = int(pose_dict["arm_force_error"])
            except:
                var_dict[f"robot{i + 1}_base_pos"] = "(none)"
                var_dict[f"robot{i + 1}_local_arm_pos"] = "(none)"
                var_dict[f"robot{i + 1}_gripper"] = "(none)"
                var_dict[f"robot{i + 1}_force"] = "(none)"
                var_dict[f"robot{i + 1}_force_warning"] = "(none)"
                var_dict[f"robot{i + 1}_force_error"] = "(none)"

        refreshable_dict_display(var_dict, 25, 60)

        import time
        time.sleep(0.25)
