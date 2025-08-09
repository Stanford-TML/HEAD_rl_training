import joblib
import importlib.util
import sys
import os
# Define the correct module path
ref_motion_module_path = os.path.join(os.path.dirname(__file__), "amass_ref_motion.py")
ref_motion_module_name = "ref_motion"

def load_module_from_file(module_path=ref_motion_module_path, module_name=ref_motion_module_name):
    assert os.path.exists(module_path), f"Module path {module_path} does not exist"
    assert module_name in ["ref_motion"], f"Module name {module_name} is not supported"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
# # Define the correct module path
# module_path = "/home/ziang/code/humanoid_codebase/TML_Humanoid/tml_humanoid/utils/ref_motion/amass_ref_motion.py"
# module_name = "ref_motion"

# # Load the module dynamically
# spec = importlib.util.spec_from_file_location(module_name, module_path)
# ref_motion = importlib.util.module_from_spec(spec)
# sys.modules[module_name] = ref_motion
# spec.loader.exec_module(ref_motion)