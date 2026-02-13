"""
Convert RoboCasa expert HDF5 datasets to LeRobot format for pi0 finetuning.

Reads all *_expert_fixed_224 datasets from the data registry, extracts:
  - Images: robot0_agentview_left_image, robot0_eye_in_hand_image, robot0_agentview_right_image
  - State (8D): eef_pos(3) + quat2axisangle(eef_quat)(3) + gripper_qpos(2)
  - Actions (7D): rel_pos(3) + rel_rot_axis_angle(3) + gripper(1)
  - Task: natural language instruction from ep_meta

Usage:
  cd /app/openpi
  uv run examples/robocasa/convert_robocasa_data_to_lerobot.py
"""

import json
import math
import os
import shutil
import sys

os.environ["HF_LEROBOT_HOME"] = "/app/data/lerobot_datasets"

import h5py
import numpy as np
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

# Add /app to path so we can import data registry
sys.path.insert(0, "/app")
from data.dgx_data_registery import DATASETS

REPO_NAME = "robocasa/robocasa_expert"

# All expert_fixed_224 dataset keys
EXPERT_DATASET_KEYS = [
    "PnPSinkToCounter_expert_fixed_224",
    "PnPCounterToSink_expert_fixed_224",
    "PnPCoffeeServeMug_expert_fixed_224",
    "PnPStoveToCounter_expert_fixed_224",
    "PnPCounterToStove_expert_fixed_224",
    "PnPCabToCounter_expert_fixed_224",
    "PnPCounterToCab_expert_fixed_224",
    "PnPMicrowaveToCounter_expert_fixed_224",
    "PnPCounterToMicrowave_expert_fixed_224",
    "PnPCloseDrawer_expert_fixed_224",
]


def quat2axisangle(quat):
    """Convert quaternion [x, y, z, w] to axis-angle (3D)."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((quat[:3] * 2.0 * math.acos(quat[3])) / den).astype(np.float32)


def main():
    output_path = HF_LEROBOT_HOME / REPO_NAME
    if output_path.exists():
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        robot_type="panda",
        fps=20,
        features={
            "image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "right_image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["actions"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    total_episodes = 0
    total_frames = 0

    for dataset_key in EXPERT_DATASET_KEYS:
        paths = DATASETS.get(dataset_key)
        if paths is None:
            print(f"WARNING: {dataset_key} not found in registry, skipping")
            continue

        hdf5_path = paths[0]
        if not os.path.isabs(hdf5_path):
            hdf5_path = os.path.join("/app", hdf5_path)

        if not os.path.exists(hdf5_path):
            print(f"WARNING: {hdf5_path} does not exist, skipping")
            continue

        print(f"Processing {dataset_key}: {hdf5_path}")

        with h5py.File(hdf5_path, "r") as f:
            demo_keys = sorted(
                f["data"].keys(), key=lambda x: int(x.split("_")[1])
            )

            for dk in demo_keys:
                demo = f[f"data/{dk}"]
                num_steps = demo["actions"].shape[0]

                # Get task description
                ep_meta = demo.attrs.get("ep_meta", "{}")
                if isinstance(ep_meta, bytes):
                    ep_meta = ep_meta.decode("utf-8")
                meta = json.loads(ep_meta)
                task_lang = meta.get("lang", dataset_key)

                # Load arrays
                actions = demo["actions"][:, :7].astype(np.float32)
                images = demo["obs/robot0_agentview_left_image"][:]
                wrist_images = demo["obs/robot0_eye_in_hand_image"][:]
                right_images = demo["obs/robot0_agentview_right_image"][:]
                eef_pos = demo["obs/robot0_eef_pos"][:]
                eef_quat = demo["obs/robot0_eef_quat"][:]
                gripper_qpos = demo["obs/robot0_gripper_qpos"][:]

                for t in range(num_steps):
                    # Flip images vertically to correct MuJoCo orientation
                    img = np.ascontiguousarray(images[t][::-1])
                    wrist_img = np.ascontiguousarray(wrist_images[t][::-1])
                    right_img = np.ascontiguousarray(right_images[t][::-1])

                    # Build 8D state: eef_pos(3) + axisangle(3) + gripper_qpos(2)
                    axisangle = quat2axisangle(eef_quat[t])
                    state = np.concatenate([
                        eef_pos[t].astype(np.float32),
                        axisangle,
                        gripper_qpos[t].astype(np.float32),
                    ])

                    dataset.add_frame({
                        "image": img,
                        "wrist_image": wrist_img,
                        "right_image": right_img,
                        "state": state,
                        "actions": actions[t],
                        "task": task_lang,
                    })

                dataset.save_episode()
                total_episodes += 1
                total_frames += num_steps

        print(f"  Added {len(demo_keys)} episodes from {dataset_key}")

    print(f"\nDone! Total: {total_episodes} episodes, {total_frames} frames")
    print(f"Dataset saved to: {output_path}")


if __name__ == "__main__":
    main()
