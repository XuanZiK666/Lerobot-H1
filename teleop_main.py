#!/usr/bin/env python3
"""遥操作主入口"""

import argparse
import signal
import sys
import time
import yaml
from pathlib import Path

from teleop_controller import (
    TeleopController,
    ArmConfig,
    GripperConfig,
    TeleopParams,
)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def build_arm_config(cfg: dict, is_leader: bool = False) -> ArmConfig:
    return ArmConfig(
        device=cfg.get("port", cfg.get("device", "/dev/ttyACM0")),
        robot_model=cfg.get("robot_model", "a1_r"),
        dof=cfg.get("dof", 7),
        version=cfg.get("version", "A1"),
        model_description_path=cfg.get(
            "onero_description_path",
            cfg.get("model_description_path", "../../onero_description"),
        ),
        baud_rate=cfg.get("baud_rate", 961200),
        slcan_type=cfg.get("slcan_type", "canable"),
        use_velocity=cfg.get("use_velocity", True),
        is_teleop_leader=is_leader,
        mit_kp=cfg.get("mit_kp"),
        mit_kd=cfg.get("mit_kd"),
        home_joints_positions=cfg.get("home_joints_positions"),
        enable_gripper_joystick=cfg.get("enable_gripper_joystick", False),
    )


def build_gripper_config(cfg: dict, leader_cfg: dict, follower_cfg: dict) -> GripperConfig:
    default_device = follower_cfg.get("port", follower_cfg.get("device", "/dev/ttyACM0"))
    default_slcan = follower_cfg.get("slcan_type", leader_cfg.get("slcan_type", "develop"))
    return GripperConfig(
        enabled=cfg.get("enabled", True),
        device=cfg.get("device", default_device),
        motor_type=cfg.get("motor_type", "canable"),
        slcan_type=cfg.get("slcan_type", default_slcan),
        joint_index_for_gripper=cfg.get("joint_index_for_gripper", 6),
        joint_range_min=float(cfg.get("joint_range_min", -0.5)),
        joint_range_max=float(cfg.get("joint_range_max", 0.5)),
        gripper_open_position=float(cfg.get("gripper_open_position", 0.0)),
        gripper_close_position=float(cfg.get("gripper_close_position", 80.0)),
        max_vel=float(cfg.get("max_vel", 100.0)),
    )


def build_teleop_params(cfg: dict) -> TeleopParams:
    params = TeleopParams(
        control_freq=float(cfg.get("fps", cfg.get("control_freq", 100.0))),
        use_leader_velocity=bool(cfg.get("use_leader_velocity", False)),
        joint_limits_check=cfg.get("joint_limits_check", True),
        max_joint_diff_per_step=float(cfg.get("max_joint_diff_per_step", 0.2)),
    )
    for key, attr, cast in [
        ("joint_mapping", "joint_mapping", int),
        ("joint_direction", "joint_direction", float),
        ("joint_offset", "joint_offset", float),
    ]:
        if key in cfg:
            setattr(params, attr, {int(k): cast(v) for k, v in cfg[key].items()})
    return params


def parse_args():
    p = argparse.ArgumentParser(description="机械臂遥操作")
    p.add_argument("--config", "-c", type=str, default=None)
    p.add_argument("--leader", type=str, default=None)
    p.add_argument("--follower", type=str, default=None)
    p.add_argument("--no-gripper", action="store_true")
    p.add_argument("--freq", type=float, default=None)
    return p.parse_args()


# =========================================================================== #
#  命令处理 & 交互循环
# =========================================================================== #

def _process_cmd(cmd: str, controller: TeleopController) -> bool:
    """处理单条命令，返回 True 表示退出。"""
    if not cmd:
        return False

    if cmd in ("s", "start"):
        controller.start()
        print("[Teleop] ▶ 已启动")
    elif cmd in ("i", "info"):
        st = controller.get_state()
        print(f"  运行={st['running']}  循环={st['loop_count']}")
        print(f"  Leader读取:   {['%+.3f' % v for v in st['leader_joints']]}")
        print(f"  Follower指令: {['%+.3f' % v for v in st['follower_joints_cmd']]}")
        print(f"  Follower实际: {['%+.3f' % v for v in st['follower_joints_actual']]}")
        err = [abs(st['follower_joints_cmd'][j] - st['follower_joints_actual'][j])
               for j in range(len(st['follower_joints_cmd']))]
        print(f"  跟踪误差:     {['%.4f' % v for v in err]}")
        print(f"  夹爪: {st['gripper_position']:.0f}%")
    elif cmd in ("pf", "perf"):
        st = controller.get_perf_stats()
        print(f"  actual_hz={st['actual_hz']:.2f}")
    elif cmd in ("q", "quit", "exit"):
        return True
    else:
        print(f"  未知命令: '{cmd}'  可用: s / i / pf / q")
    return False


def interactive_menu(controller: TeleopController) -> None:
    print("""
╔═══════════════════════════════════════════╗
║       遥操作 — 交互命令                  ║
╠═══════════════════════════════════════════╣
║  s — 开始    i — 状态                    ║
║  pf — 性能   q — 退出                    ║
╚═══════════════════════════════════════════╝
""")
    while True:
        try:
            cmd = input("[teleop] >>> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n退出...")
            break
        if _process_cmd(cmd, controller):
            break


# =========================================================================== #
#  main
# =========================================================================== #

def main() -> None:
    args = parse_args()

    # ---- 加载配置 ----
    full_cfg = {}
    if args.config:
        p = Path(args.config)
        if not p.exists():
            print(f"[ERROR] 配置不存在: {p}", file=sys.stderr)
            sys.exit(1)
        full_cfg = load_config(str(p))
    else:
        for name in ("teleop_config.yml", "teleop_config.yaml"):
            p = Path(__file__).parent / name
            if p.exists():
                full_cfg = load_config(str(p))
                break

    teleop_section = full_cfg.get("teleop", {})
    robot_section = full_cfg.get("robot", {})
    gripper_section = full_cfg.get("gripper", {})
    control_section = full_cfg.get("control", {})

    leader_cfg = build_arm_config(teleop_section, is_leader=True)
    follower_cfg = build_arm_config(robot_section, is_leader=False)
    gripper_cfg = build_gripper_config(gripper_section, teleop_section, robot_section)
    teleop_params = build_teleop_params(control_section)

    # ---- 命令行覆盖 ----
    if args.leader:
        leader_cfg.device = args.leader
    if args.follower:
        follower_cfg.device = args.follower
    if args.no_gripper:
        gripper_cfg.enabled = False
    if args.freq:
        teleop_params.control_freq = args.freq

    # ---- 配置摘要 ----
    print(f"\n┌─ 配置摘要 ──────────────────────────────────")
    print(f"│  Leader:   {leader_cfg.device} ({leader_cfg.robot_model})")
    print(f"│  Follower: {follower_cfg.device} ({follower_cfg.robot_model})")
    print(f"│  Gripper:  {'启用 ' + gripper_cfg.device if gripper_cfg.enabled else '禁用'}")
    print(f"│  频率={teleop_params.control_freq}Hz  "
          f"限幅={teleop_params.max_joint_diff_per_step}rad/step")
    print(f"│  Leader速度读取: {'启用' if teleop_params.use_leader_velocity else '禁用(仅读位置)'}")
    print(f"└──────────────────────────────────────────────")

    # ---- 创建控制器 ----
    controller = TeleopController(
        leader_cfg=leader_cfg,
        follower_cfg=follower_cfg,
        gripper_cfg=gripper_cfg if gripper_cfg.enabled else None,
        params=teleop_params,
    )

    # ---- 信号处理 ----
    shutdown_flag = False

    def signal_handler(sig, frame):
        nonlocal shutdown_flag
        if shutdown_flag:
            sys.exit(1)
        shutdown_flag = True
        print("\n安全关闭中 ...")
        controller.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # ---- 初始化 ----
    try:
        controller.initialize()
    except RuntimeError as e:
        print(f"[FATAL] {e}", file=sys.stderr)
        sys.exit(1)

    # ---- 自动启动 + 交互 ----
    try:
        controller.start()
        print("[Teleop] ▶ 已启动")
        time.sleep(0.5)
        interactive_menu(controller)
    except Exception as e:
        print(f"[ERROR] {e}")
    finally:
        controller.shutdown()
        print("程序已退出。")


if __name__ == "__main__":
    main()