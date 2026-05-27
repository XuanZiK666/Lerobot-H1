#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def print_hdf5_structure(f: h5py.File) -> None:
    print("[INFO] HDF5 数据结构(树形):")

    def print_group(group: h5py.Group, prefix: str = "") -> None:
        entries: list[tuple[str, object, object | None]] = []
        for k, v in group.attrs.items():
            entries.append(("attr", k, v))
        for name, obj in group.items():
            entries.append(("node", name, obj))

        for i, (kind, key, value) in enumerate(entries):
            is_last = i == len(entries) - 1
            branch = "└── " if is_last else "├── "
            next_prefix = prefix + ("    " if is_last else "│   ")

            if kind == "attr":
                print(f"{prefix}{branch}@{key}: {value}")
                continue

            name = str(key)
            obj = value
            if isinstance(obj, h5py.Group):
                print(f"{prefix}{branch}{name}/")
                print_group(obj, next_prefix)
            elif isinstance(obj, h5py.Dataset):
                print(
                    f"{prefix}{branch}{name} "
                    f"[shape={obj.shape}, dtype={obj.dtype}]"
                )

    print("/")
    print_group(f)
    print("[INFO] 数据结构打印完成")


def resolve_layout(f: h5py.File) -> dict[str, str]:
    """兼容三种数据布局：
    - lerobot记录结构：states/time, observations/qpos, actions/action
    - 经典结构：states/time, states/joint_pos, actions/action, states/gripper_position
    - 旧扁平结构：time, leader_joints, follower_joints_cmd, gripper_position
    """
    lerobot_keys = ["states/time", "observations/qpos", "actions/action"]
    classic_keys = [
        "states/time",
        "states/joint_pos",
        "actions/action",
        "states/gripper_position",
    ]
    flat_keys = ["time", "leader_joints", "follower_joints_cmd", "gripper_position"]

    if all(k in f for k in lerobot_keys):
        return {
            "time": "states/time",
            "leader": "observations/qpos",
            "follower": "actions/action",
            "gripper": "",
            "layout": "lerobot",
        }

    if all(k in f for k in classic_keys):
        return {
            "time": "states/time",
            "leader": "states/joint_pos",
            "follower": "actions/action",
            "gripper": "states/gripper_position",
            "layout": "classic",
        }

    if all(k in f for k in flat_keys):
        return {
            "time": "time",
            "leader": "leader_joints",
            "follower": "follower_joints_cmd",
            "gripper": "gripper_position",
            "layout": "flat",
        }

    raise KeyError(
        "无法识别的数据结构。\n"
        "期望其一：\n"
        "1) lerobot: states/time, observations/qpos, actions/action\n"
        "2) 经典: states/time, states/joint_pos, actions/action, states/gripper_position\n"
        "3) 旧版: time, leader_joints, follower_joints_cmd, gripper_position"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="可视化 teleop HDF5 数据")
    p.add_argument("--input", "-i", required=True, help="输入 hdf5 文件路径")
    p.add_argument("--start", type=float, default=0.0, help="起始时间(秒)")
    p.add_argument("--end", type=float, default=-1.0, help="结束时间(秒), <=0 表示到末尾")
    p.add_argument("--stride", type=int, default=1, help="抽帧步长，用于加速绘图/回放")
    p.add_argument("--save-plot", type=str, default="", help="保存图像路径(如 plot.png)")
    return p.parse_args()


def get_slice_indices(t: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    if t.size == 0:
        return np.array([], dtype=np.int64)
    if end_s <= 0:
        end_s = float(t[-1])
    mask = (t >= start_s) & (t <= end_s)
    return np.where(mask)[0]


def main() -> None:
    args = parse_args()
    fpath = Path(args.input)
    if not fpath.exists():
        raise FileNotFoundError(f"文件不存在: {fpath}")

    try:
        f = h5py.File(fpath, "r")
    except OSError as e:
        raise RuntimeError(
            f"HDF5 打开失败（文件可能损坏或未完整写入）: {fpath}\n"
            f"原始错误: {e}\n"
            f"建议：重新录制该 episode，并等待录制程序正常退出后再读取。"
        ) from e

    with f:
        print_hdf5_structure(f)
        layout = resolve_layout(f)
        print(f"[INFO] 识别到数据布局: {layout['layout']}")

        if "completed" in f.attrs and not bool(f.attrs.get("completed", False)):
            print("[WARN] 该文件未标记为 completed=true，可能是异常中断保存")

        t_all = np.asarray(f[layout["time"]][:], dtype=np.float64)
        idx = get_slice_indices(t_all, args.start, args.end)
        if idx.size == 0:
            raise RuntimeError("选定时间段内没有数据")

        idx = idx[:: max(1, args.stride)]
        t = t_all[idx]
        t = t - t[0]

        leader_raw = np.asarray(f[layout["leader"]][idx], dtype=np.float32)
        follower_raw = np.asarray(f[layout["follower"]][idx], dtype=np.float32)

        # 兼容 leader/follower 维度不一致（例如 leader=7维关节, follower=8维含夹爪）
        if leader_raw.ndim != 2 or follower_raw.ndim != 2:
            raise RuntimeError("leader/follower 数据维度异常，期望二维数组")

        dof = min(leader_raw.shape[1], follower_raw.shape[1])
        if dof <= 0:
            raise RuntimeError("关节维度异常，无法可视化")

        leader = leader_raw[:, :dof]
        follower = follower_raw[:, :dof]

        if layout["gripper"]:
            gripper = np.asarray(f[layout["gripper"]][idx], dtype=np.float32)
        elif leader_raw.shape[1] > dof:
            gripper = leader_raw[:, dof]
        elif follower_raw.shape[1] > dof:
            gripper = follower_raw[:, dof]
        else:
            gripper = None

        print(f"[INFO] 文件: {fpath}")
        print(f"[INFO] 样本数: {len(t)}  DOF: {dof}  时长: {t[-1]:.2f}s")
        mae = np.mean(np.abs(follower - leader), axis=0)
        print("[INFO] 各关节平均绝对误差(rad):", [float(f"{v:.4f}") for v in mae])

        import matplotlib.pyplot as plt

        row_n = dof + (1 if gripper is not None else 0)
        fig, axes = plt.subplots(row_n, 1, figsize=(14, max(2 * row_n, 8)), sharex=True)
        if row_n == 1:
            axes = [axes]

        for j in range(dof):
            ax = axes[j]
            ax.plot(t, leader[:, j], linewidth=1.4, label=f"Leader J{j+1}")
            ax.plot(t, follower[:, j], "--", linewidth=1.2, alpha=0.9, label=f"Follower J{j+1}")
            ax.set_ylabel(f"J{j+1}(rad)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)

        if gripper is not None:
            gripper_ax = axes[dof]
            gripper_ax.plot(t, gripper, color="tab:purple", linewidth=1.4, label="Gripper Position")
            gripper_ax.set_ylabel("Gripper")
            gripper_ax.grid(True, alpha=0.3)
            gripper_ax.legend(loc="upper right", fontsize=8)

        axes[0].set_title("Leader/Follower Joint + Gripper Comparison")
        axes[-1].set_xlabel("Time(s)")

        fig.tight_layout()
        if args.save_plot:
            out_plot = Path(args.save_plot)
            out_plot.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_plot, dpi=150)
            print(f"[INFO] 图像已保存: {out_plot}")

        plt.show()


if __name__ == "__main__":
    main()
