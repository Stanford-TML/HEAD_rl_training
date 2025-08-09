
import subprocess
import time
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("--test", action="store_true", default=False)
parser.add_argument("--headless",action="store_true", default=False)
args = parser.parse_args()
def monitor_script():
    while True:
        command = [
            "python", "main.py",
            "--config", "head_and_hand_local_29.py",
            "--motion", "../../data/AMASS/ref_motion_apr20_29full.pkl",
            "--ckpt", "../../exp_out/exp_reproduce_june16_4096",
            "--test" if args.test else "--resume",
        ]
        if args.headless:
            command.append("--headless")

        print("Starting the script with command:")
        print(" ".join(command))
        
        # Launch the script as a subprocess.
        process = subprocess.Popen(command)
        # Wait until the process finishes.
        process.wait()

        if process.returncode != 0:
            print(f"Script crashed with exit code {process.returncode}.")
        else:
            print("Script terminated normally.")

        # Run the cleanup command during the waiting period.
        cleanup_cmd = "ps -ef | grep 'gym_rl' | grep -v grep | awk '{print $2}' | xargs -r kill -9"
        subprocess.run(cleanup_cmd, shell=True)
        print("Cleanup command executed. Restarting in 5 seconds...")
        time.sleep(5)

if __name__ == "__main__":
    monitor_script()
