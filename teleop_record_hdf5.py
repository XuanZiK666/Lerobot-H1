#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Tuple

import cv2
import h5py
import numpy as np

from teleop_controller import TeleopController
from teleop_main import (
    load_config,
    build_arm_config,
    build_gripper_config,
    build_teleop_params,
)

# ls /dev/v4l/by-path
DEFAULT_CAMERA_PATH = "/dev/v4l/by-path/pci-0000:80:14.0-usb-0:7:1.0-video-index0"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="遥操作数据采集到 HDF5")
    p.add_argument("--config", "-c", type=str, default="teleop_config.yml")
    p.add_argument("--camera", type=str, default=DEFAULT_CAMERA_PATH, help="摄像头设备路径，建议用 /dev/v4l/by-path/...")
    p.add_argument("--freq", type=float, default=30.0, help="相机采样频率 Hz")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--flush-every", type=int, default=30, help="每 N 帧 flush 一次，降低异常中断损坏文件的风险")
    p.add_argument("--task", type=str, default="test", help="HDF5 根属性 task 字段")
    return p.parse_args()


def resolve_camera_path(path: str) -> str:
    p = Path(path)
    return str(p.resolve()) if p.exists() else path


def next_episode_path() -> Path:
    data_dir = Path("data1")
    data_dir.mkdir(parents=True, exist_ok=True)
    idx = 0
    while (data_dir / f"episode_{idx}.hdf5").exists():
        idx += 1
    return data_dir / f"episode_{idx}.hdf5"


def create_h5(path: Path, h: int, w: int, arm_dof: int, freq: float,
              cam_path: str, task: str) -> h5py.File:
    """
    /
    ├── observations/
    │   ├── qpos                   (N, arm_dof+1) float32   关节+夹爪
    │   └── images/camera_high     (N,) vlen<uint8>         JPEG 字节
    ├── states/time                (N,) float64             可视化时间轴
    └── actions/action             (N, arm_dof+1) float32   关节+夹爪
    """
    f = h5py.File(path, "w")
    total_dof = arm_dof + 1

    f.attrs["created_at"] = datetime.now().isoformat()
    f.attrs["freq_hz"] = float(freq)
    f.attrs["camera_path"] = cam_path
    f.attrs["image_height"] = int(h)
    f.attrs["image_width"] = int(w)
    f.attrs["task"] = str(task)
    f.attrs["arm_dof"] = int(arm_dof)
    f.attrs["total_dof"] = int(total_dof)

    obs = f.create_group("observations")
    obs.create_dataset("qpos", shape=(0, total_dof),
                       maxshape=(None, total_dof), dtype=np.float32,
                       chunks=(256, total_dof))

    obs_images = obs.create_group("images")
    obs_images.create_dataset("camera_high", shape=(0,), maxshape=(None,),
                              dtype=h5py.special_dtype(vlen=np.uint8),
                              chunks=(64,))

    f.create_group("states").create_dataset(
        "time", shape=(0,), maxshape=(None,),
        dtype=np.float64, chunks=(256,))

    f.create_group("actions").create_dataset(
        "action", shape=(0, total_dof), maxshape=(None, total_dof),
        dtype=np.float32, chunks=(256, total_dof))

    return f


def append_one(f: h5py.File, t: float, leader: np.ndarray,
               follower: np.ndarray, gripper: float, rgb: np.ndarray) -> None:
    idx = f["observations/qpos"].shape[0]
    new_n = idx + 1

    for key in ("observations/qpos",
                "observations/images/camera_high",
                "states/time",
                "actions/action"):
        ds = f[key]
        ds.resize((new_n, *ds.shape[1:]))

    img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    _, encoded = cv2.imencode(".jpg", img_bgr)
    jpeg_bytes = encoded.flatten()

    leader_with_gripper = np.append(leader, gripper).astype(np.float32)
    follower_with_gripper = np.append(follower, gripper).astype(np.float32)

    f["observations/qpos"][idx] = leader_with_gripper
    f["observations/images/camera_high"][idx] = jpeg_bytes
    f["states/time"][idx] = t
    f["actions/action"][idx] = follower_with_gripper


def _fsync(f: h5py.File) -> None:
    f.flush()
    try:
        fd = f.id.get_vfd_handle()
        if isinstance(fd, int):
            os.fsync(fd)
    except Exception:
        pass


def stdin_reader(cmd_queue: "queue.Queue[str]") -> None:
    """后台线程，把每行 stdin 输入规范化后丢进队列"""
    while True:
        try:
            line = sys.stdin.readline()
        except Exception:
            return
        if not line:
            return
        cmd = line.strip().lower()
        if cmd:
            cmd_queue.put(cmd)


def record_episode(f: h5py.File, cap: cv2.VideoCapture,
                   controller: TeleopController,
                   cmd_queue: "queue.Queue[str]",
                   dt: float, flush_every: int) -> Tuple[str, int]:
    """采样循环：返回 (退出原因 'e'|'q', 总帧数)"""
    t_start = time.monotonic()
    n = 0
    reason = "e"

    while True:
        loop_t0 = time.monotonic()

        try:
            cmd = cmd_queue.get_nowait()
            if cmd in ("e", "q"):
                reason = cmd
                break
            print(f"[REC] 录制中，未知命令 '{cmd}'（e 结束 / q 保存并退出）")
        except queue.Empty:
            pass

        ok, bgr = cap.read()
        if not ok or bgr is None:
            print("[REC] 警告: 相机读帧失败，跳过")
            time.sleep(0.005)
            continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        st = controller.get_state()
        leader = np.asarray(st["leader_joints"], dtype=np.float32)
        follower = np.asarray(st["follower_joints_cmd"], dtype=np.float32)
        gripper = float(st["gripper_position"])
        t_rel = loop_t0 - t_start

        append_one(f, t_rel, leader, follower, gripper, rgb)
        n += 1

        elapsed = time.monotonic() - loop_t0
        if dt > elapsed:
            time.sleep(dt - elapsed)

        if n % 60 == 0:
            print(f"[REC] 已采集 {n} 帧  (gripper={gripper:.3f})")

        if n % max(1, int(flush_every)) == 0:
            _fsync(f)

    return reason, n


def save_and_close(f: h5py.File, n: int,
                   temp_path: Path, output_path: Path) -> None:
    f.attrs["frames"] = int(n)
    f.attrs["completed"] = True
    _fsync(f)
    f.close()
    if temp_path.exists():
        os.replace(temp_path, output_path)


def main() -> None:
    args = parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    cfg = load_config(str(cfg_path))
    leader_cfg = build_arm_config(cfg.get("teleop", {}), is_leader=True)
    follower_cfg = build_arm_config(cfg.get("robot", {}), is_leader=False)
    gripper_cfg = build_gripper_config(cfg.get("gripper", {}),
                                       cfg.get("teleop", {}),
                                       cfg.get("robot", {}))
    # 控制频率沿用配置（通常 100Hz 保证遥操流畅），args.freq 只控制相机/采样频率
    params = build_teleop_params(cfg.get("control", {}))

    ready_waypoints = [list(wp) for wp in cfg.get("ready_waypoints", [])]

    cam_device = resolve_camera_path(args.camera)
    cap = cv2.VideoCapture(cam_device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头: {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(args.width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(args.height))
    cap.set(cv2.CAP_PROP_FPS, float(args.freq))

    ok, frame0 = cap.read()
    if not ok or frame0 is None:
        raise RuntimeError("摄像头打开成功但读取首帧失败")
    h, w = frame0.shape[:2]

    controller = TeleopController(
        leader_cfg=leader_cfg,
        follower_cfg=follower_cfg,
        gripper_cfg=gripper_cfg if gripper_cfg.enabled else None,
        params=params,
    )

    total_dof = follower_cfg.dof + 1
    print(f"[REC] 相机: {args.camera} -> {cam_device} ({w}x{h} @ {args.freq}Hz)")
    print(f"[REC] 任务: {args.task}")
    print(f"[REC] DOF: {follower_cfg.dof} + gripper = {total_dof}")

    dt = 1.0 / float(args.freq)
    cmd_queue: "queue.Queue[str]" = queue.Queue()

    try:
        controller.initialize()
        controller.start()
        print("[REC] 遥操已启动，机械臂正在跟随 leader")
        print("[REC] 命令: m=移动到初始位姿  s=开始录制  e=结束并保存  q=退出")

        threading.Thread(target=stdin_reader, args=(cmd_queue,), daemon=True).start()

        while True:
            print("[REC] >>> 等待命令 (m/s/q)")
            cmd = cmd_queue.get()

            if cmd == "q":
                break
            if cmd == "m":
                if not ready_waypoints:
                    print("[REC] 未配置 ready_waypoints，检查 yml 配置")
                    continue
                print(f"[REC] 移动到 ready 位姿中（{len(ready_waypoints)} 个航点），请勿干扰机械臂...")
                controller.move_through_waypoints(ready_waypoints)
                print("[REC] 已到达 ready 位姿，遥操已恢复")
                continue
            if cmd != "s":
                print(f"[REC] 未知命令 '{cmd}'，请输入 m / s / q")
                continue

            output_path = next_episode_path()
            temp_path = output_path.with_suffix(output_path.suffix + ".part")
            print(f"[REC] ▶ 开始录制 -> {output_path}")

            f = create_h5(temp_path, h=h, w=w, arm_dof=follower_cfg.dof,
                          freq=args.freq, cam_path=args.camera, task=args.task)
            f.attrs["completed"] = False

            try:
                reason, n = record_episode(f, cap, controller, cmd_queue,
                                           dt, args.flush_every)
            except BaseException:
                try:
                    save_and_close(f, f["observations/qpos"].shape[0],
                                   temp_path, output_path)
                except Exception:
                    pass
                raise

            save_and_close(f, n, temp_path, output_path)
            print(f"[REC] ■ 已保存 {n} 帧 -> {output_path}")

            if reason == "q":
                break

    finally:
        try:
            controller.shutdown()
        except Exception:
            pass
        try:
            cap.release()
        except Exception:
            pass


if __name__ == "__main__":
    main()
