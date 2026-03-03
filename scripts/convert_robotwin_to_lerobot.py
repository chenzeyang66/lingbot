"""
Script to convert RoboTwin hdf5 data to LeRobot dataset format.
"""
import dataclasses
from pathlib import Path
import shutil
from typing import Literal
import h5py
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
import numpy as np
import torch
import tqdm
import json
import os
import fnmatch
import argparse
import cv2


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True
    tolerance_s: float = 0.0001
    image_writer_processes: int = 4
    image_writer_threads: int = 2
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def create_empty_dataset(
    repo_id: str,
    robot_type: str,
    mode: Literal["video", "image"] = "image",
    *,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> LeRobotDataset:
    motors = [
        "left_arm_0", "left_arm_1", "left_arm_2", "left_arm_3",
        "left_arm_4", "left_arm_5", "left_arm_6", "left_gripper",
        "right_arm_0", "right_arm_1", "right_arm_2", "right_arm_3",
        "right_arm_4", "right_arm_5", "right_arm_6", "right_gripper",
    ]

    cameras = ["head_camera", "left_camera", "right_camera"]

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [motors],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [motors],
        },
    }

    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": (3, 240, 320),
            "names": ["channels", "height", "width"],
        }

    if Path(HF_LEROBOT_HOME / repo_id).exists():
        shutil.rmtree(HF_LEROBOT_HOME / repo_id)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=50,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def load_raw_images_per_camera(ep: h5py.File, cameras: list[str]) -> dict[str, np.ndarray]:
    imgs_per_cam = {}
    for camera in cameras:
        cam_path = f"observation/{camera}/rgb"
        if cam_path not in ep:
            continue
        
        imgs_array = []
        for data in ep[cam_path]:
            if isinstance(data, bytes):
                data = np.frombuffer(data, np.uint8)
            elif hasattr(data, 'tobytes'):
                data = np.frombuffer(data.tobytes(), np.uint8)
            else:
                data = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                imgs_array.append(img)
        imgs_per_cam[camera] = np.array(imgs_array) if imgs_array else None
    return imgs_per_cam


def load_raw_episode_data(ep_path: Path, instruction_path: Path | None = None):
    with h5py.File(ep_path, "r") as ep:
        action = torch.from_numpy(ep["joint_action/vector"][:].astype(np.float32))
        state = action.clone()

        imgs_per_cam = load_raw_images_per_camera(
            ep, ["head_camera", "left_camera", "right_camera"]
        )

    instruction = "perform the task"
    if instruction_path and instruction_path.exists():
        with open(instruction_path, "r") as f:
            instr_data = json.load(f)
            all_instructions = instr_data.get("seen", []) + instr_data.get("unseen", [])
            if all_instructions:
                instruction = np.random.choice(all_instructions)

    return imgs_per_cam, state, action, instruction


def convert_robotwin_data(
    raw_dir: Path,
    repo_id: str,
    mode: Literal["video", "image"] = "image",
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
):
    if (HF_LEROBOT_HOME / repo_id).exists():
        shutil.rmtree(HF_LEROBOT_HOME / repo_id)

    hdf5_files = []
    instruction_files = {}
    
    for root, _, files in os.walk(raw_dir):
        for filename in fnmatch.filter(files, "*.hdf5"):
            file_path = Path(root) / filename
            hdf5_files.append(file_path)
            ep_name = filename.replace(".hdf5", "")
            instr_path = Path(root).parent / "instructions" / f"{ep_name}.json"
            if not instr_path.exists():
                instr_path = Path(root) / f"{ep_name}.json"
            instruction_files[str(file_path)] = instr_path if instr_path.exists() else None

    if not hdf5_files:
        print(f"No HDF5 files found in {raw_dir}")
        return

    print(f"Found {len(hdf5_files)} episodes")

    dataset = create_empty_dataset(
        repo_id,
        robot_type="franka",
        mode=mode,
        dataset_config=dataset_config,
    )

    for ep_path in tqdm.tqdm(hdf5_files, desc="Converting episodes"):
        instr_path = instruction_files.get(str(ep_path))
        imgs_per_cam, state, action, instruction = load_raw_episode_data(ep_path, instr_path)
        num_frames = state.shape[0]

        for i in range(num_frames):
            frame = {
                "observation.state": state[i],
                "action": action[i],
                "task": instruction,
            }

            for camera, img_array in imgs_per_cam.items():
                if img_array is not None and i < len(img_array):
                    frame[f"observation.images.{camera}"] = img_array[i]
            dataset.add_frame(frame)
        dataset.save_episode()

    print(f"Dataset saved to {HF_LEROBOT_HOME / repo_id}")
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Convert RoboTwin data to LeRobot format")
    parser.add_argument("--raw_dir", type=str, required=True, help="Path to raw RoboTwin data")
    parser.add_argument("--repo_id", type=str, required=True, help="Repository ID for the dataset")
    parser.add_argument("--mode", type=str, default="image", choices=["video", "image"])
    args = parser.parse_args()

    convert_robotwin_data(
        raw_dir=Path(args.raw_dir),
        repo_id=args.repo_id,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
