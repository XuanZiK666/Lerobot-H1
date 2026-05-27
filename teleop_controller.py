#!/usr/bin/env python3

import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Dict

import oneroarm_api_py as oneroarm

try:
    import onerogripper_api_py as onerogripper
    GRIPPER_SDK_AVAILABLE = True
except ImportError:
    GRIPPER_SDK_AVAILABLE = False


@dataclass
class ArmConfig:
    device: str = "/dev/ttyACM0"
    robot_model: str = "a1_r"
    dof: int = 7
    version: str = "A1"
    model_description_path: str = "../../onero_description"
    baud_rate: int = 961200
    slcan_type: str = "canable"
    use_velocity: bool = True
    is_teleop_leader: bool = False
    mit_kp: Optional[List[float]] = None
    mit_kd: Optional[List[float]] = None
    home_joints_positions: Optional[List[float]] = None
    enable_gripper_joystick: bool = False


@dataclass
class GripperConfig:
    enabled: bool = True
    device: str = "/dev/ttyACM0"
    motor_type: str = "canable"
    slcan_type: str = "develop"
    joint_index_for_gripper: int = 6
    joint_range_min: float = -0.5
    joint_range_max: float = 0.5
    gripper_open_position: float = 0.0
    gripper_close_position: float = 80.0
    max_vel: float = 100.0


@dataclass
class TeleopParams:
    control_freq: float = 100.0
    use_leader_velocity: bool = True
    joint_limits_check: bool = True
    max_joint_diff_per_step: float = 0.2
    joint_mapping: Dict[int, int] = field(
        default_factory=lambda: {i: i for i in range(7)}
    )
    joint_direction: Dict[int, float] = field(
        default_factory=lambda: {i: 1.0 for i in range(7)}
    )
    joint_offset: Dict[int, float] = field(
        default_factory=lambda: {i: 0.0 for i in range(7)}
    )


class SafetyLimiter:
    def __init__(self, dof: int, max_diff: float = 0.2):
        self._dof = dof
        self._max_diff = max_diff
        self._last_cmd: Optional[List[float]] = None

    def reset(self):
        self._last_cmd = None

    def limit(self, target: List[float]) -> List[float]:
        if self._last_cmd is None:
            self._last_cmd = list(target)
            return list(target)
        limited = []
        for i in range(self._dof):
            diff = max(-self._max_diff,
                       min(self._max_diff, target[i] - self._last_cmd[i]))
            limited.append(self._last_cmd[i] + diff)
        self._last_cmd = limited
        return limited


class TeleopController:

    def __init__(
        self,
        leader_cfg: ArmConfig,
        follower_cfg: ArmConfig,
        gripper_cfg: Optional[GripperConfig] = None,
        params: Optional[TeleopParams] = None,
    ):
        self._leader_cfg = leader_cfg
        self._follower_cfg = follower_cfg
        self._gripper_cfg = gripper_cfg or GripperConfig(enabled=False)
        self._params = params or TeleopParams()

        self._leader_arm: Optional[oneroarm.OneroArm] = None
        self._follower_arm: Optional[oneroarm.OneroArm] = None
        self._gripper = None
        self._gripper_joystick = None

        self._limiter = SafetyLimiter(
            self._follower_cfg.dof, self._params.max_joint_diff_per_step
        )

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._leader_joints: List[float] = [0.0] * self._leader_cfg.dof
        self._leader_vels: List[float] = [0.0] * self._leader_cfg.dof
        self._follower_joints_cmd: List[float] = [0.0] * self._follower_cfg.dof
        self._follower_joints_actual: List[float] = [0.0] * self._follower_cfg.dof
        self._gripper_position: float = 0.0
        self._last_gripper_sent_position: Optional[float] = None
        self._loop_count: int = 0

        self._last_loop_t: Optional[float] = None
        self._period_hist = deque(maxlen=5000)

    @staticmethod
    def _uniq_keep_order(values: List[str]) -> List[str]:
        out: List[str] = []
        for v in values:
            if v and v not in out:
                out.append(v)
        return out

    def _refresh_gripper_input(self) -> None:
        if not self._gripper_cfg.enabled or self._gripper_joystick is None:
            return
        try:
            pos = float(self._gripper_joystick.get_joystick_pos())
            self._gripper_position = max(0.0, min(100.0, pos))
        except Exception:
            pass

    def _sync_gripper_hardware(self, force: bool = False) -> None:
        if not self._gripper_cfg.enabled or self._gripper is None:
            return
        pos = max(0.0, min(100.0, self._gripper_position))
        if (
            force
            or self._last_gripper_sent_position is None
            or abs(pos - self._last_gripper_sent_position) > 2.0
        ):
            try:
                self._gripper.set_position(pos)
                self._last_gripper_sent_position = pos
            except Exception:
                pass

    def _build_config(self, cfg: ArmConfig) -> oneroarm.OneroConfig:
        oc = oneroarm.OneroConfig()
        oc.device = cfg.device
        oc.robot_model = cfg.robot_model
        oc.dof = cfg.dof
        oc.version = cfg.version
        oc.model_description_path = cfg.model_description_path

        for attr, val in [
            ("baud_rate", cfg.baud_rate),
            ("slcan_type", cfg.slcan_type),
            ("use_velocity", cfg.use_velocity),
            ("is_teleop_leader", cfg.is_teleop_leader),
        ]:
            if hasattr(oc, attr):
                setattr(oc, attr, val)

        if cfg.mit_kp is not None and hasattr(oc, "mit_kp"):
            oc.mit_kp = cfg.mit_kp
        if cfg.mit_kd is not None and hasattr(oc, "mit_kd"):
            oc.mit_kd = cfg.mit_kd

        return oc

    def initialize(self) -> None:
        leader_oc = self._build_config(self._leader_cfg)
        self._leader_arm = oneroarm.OneroArm(leader_oc)

        if not self._leader_arm.enable_motors():
            raise RuntimeError("[Leader] enable_motors 失败")
        time.sleep(0.5)

        home = self._leader_cfg.home_joints_positions
        if home is not None:
            self._leader_arm.movej(home, speed_scale=0.8, trajectory_connect=0)
            time.sleep(2.0)

        self._leader_arm.ArmGravityCompensation()
        time.sleep(0.5)

        follower_oc = self._build_config(self._follower_cfg)
        self._follower_arm = oneroarm.OneroArm(follower_oc)

        if self._leader_cfg.enable_gripper_joystick and GRIPPER_SDK_AVAILABLE:
            self._gripper_joystick = onerogripper.GripperControl()
            joy_ok = False
            for jt in self._uniq_keep_order([
                self._leader_cfg.slcan_type, "canable", "develop",
            ]):
                try:
                    joy_ok = bool(self._gripper_joystick.initialize_joystick(
                        self._leader_cfg.device, jt,
                    ))
                except Exception:
                    joy_ok = False
                if joy_ok:
                    break
            if not joy_ok:
                self._gripper_joystick = None

        if self._gripper_cfg.enabled:
            if not GRIPPER_SDK_AVAILABLE:
                self._gripper_cfg.enabled = False
            else:
                self._gripper = onerogripper.GripperControl()
                ok = False
                for mt in self._uniq_keep_order([
                    self._gripper_cfg.motor_type,
                    self._gripper_cfg.slcan_type,
                    "canable", "develop",
                ]):
                    try:
                        ok = bool(self._gripper.initialize(
                            self._gripper_cfg.device, mt))
                    except Exception:
                        ok = False
                    if ok:
                        break

                if ok:
                    try:
                        if hasattr(self._gripper, "clear_buffer_before_enable"):
                            self._gripper.clear_buffer_before_enable()
                            time.sleep(0.2)
                        self._gripper.enable_motors()
                        time.sleep(0.3)
                    except Exception:
                        pass
                else:
                    self._gripper = None

        if not self._follower_arm.enable_motors():
            raise RuntimeError("[Follower] enable_motors 失败")
        time.sleep(0.5)

        home_f = self._follower_cfg.home_joints_positions
        if home_f is not None:
            self._follower_arm.movej(home_f, speed_scale=0.8, trajectory_connect=0)
            time.sleep(2.0)

        if self._gripper_cfg.enabled and self._gripper is not None:
            try:
                self._gripper_position = max(
                    0.0, min(100.0, self._gripper_cfg.gripper_open_position))
                self._sync_gripper_hardware(force=True)
            except Exception:
                pass

    def _map_joints(self, leader_joints: List[float]) -> List[float]:
        result = [0.0] * self._follower_cfg.dof
        for l_idx, f_idx in self._params.joint_mapping.items():
            if l_idx < len(leader_joints) and f_idx < self._follower_cfg.dof:
                val = leader_joints[l_idx]
                val *= self._params.joint_direction.get(l_idx, 1.0)
                val += self._params.joint_offset.get(l_idx, 0.0)
                result[f_idx] = val
        return result

    def _map_velocities(self, leader_vels: List[float]) -> List[float]:
        result = [0.0] * self._follower_cfg.dof
        for l_idx, f_idx in self._params.joint_mapping.items():
            if l_idx < len(leader_vels) and f_idx < self._follower_cfg.dof:
                val = leader_vels[l_idx]
                val *= self._params.joint_direction.get(l_idx, 1.0)
                result[f_idx] = val
        return result

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._loop_count = 0
        self._limiter.reset()
        self._last_loop_t = None
        self._period_hist.clear()
        self._thread = threading.Thread(target=self._control_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def move_through_waypoints(
        self,
        waypoints: List[List[float]],
        speed_scale: float = 0.5,
        dwell: float = 2.0,
    ) -> None:

        if not waypoints:
            return

        was_running = self._running
        if was_running:
            self.stop()

        for wp in waypoints:
            target = list(wp)
            # if self._leader_arm is not None:
            #     self._leader_arm.movej(target, speed_scale=speed_scale,
            #                            trajectory_connect=0)
            if self._follower_arm is not None:
                self._follower_arm.movej(target, speed_scale=speed_scale,
                                         trajectory_connect=0)
            time.sleep(dwell)

        self._limiter.reset()

        if was_running:
            self.start()

    def _control_loop(self) -> None:
        dt = 1.0 / self._params.control_freq
        while self._running:
            t0 = time.monotonic()

            if self._last_loop_t is not None:
                with self._lock:
                    self._period_hist.append(t0 - self._last_loop_t)
            self._last_loop_t = t0

            try:
                self._control_step()
            except Exception as e:
                print(f"[control_step error] {e!r}")

            self._loop_count += 1
            elapsed = time.monotonic() - t0
            if dt - elapsed > 0:
                time.sleep(dt - elapsed)

    def _control_step(self) -> None:
        self._refresh_gripper_input()

        leader_state = self._leader_arm.get_arm_state_cached()
        leader_pos = [leader_state.positions[i] for i in range(self._leader_cfg.dof)]
        if self._params.use_leader_velocity:
            leader_vel = [leader_state.velocities[i] for i in range(self._leader_cfg.dof)]
        else:
            leader_vel = [0.0] * self._leader_cfg.dof

        follower_state = self._leader_arm.get_arm_state_from_motor()
        follower_actual = [
            follower_state.positions[i] for i in range(self._follower_cfg.dof)
        ]

        with self._lock:
            self._leader_joints = leader_pos
            self._leader_vels = leader_vel
            self._follower_joints_actual = follower_actual

        target_pos = self._map_joints(leader_pos)
        target_vel = self._map_velocities(leader_vel)

        if self._params.joint_limits_check:
            safe_pos = self._limiter.limit(target_pos)
        else:
            safe_pos = target_pos

        self._follower_arm.send_trajectory_point(safe_pos, target_vel)

        with self._lock:
            self._follower_joints_cmd = safe_pos

        self._sync_gripper_hardware()

    def get_state(self) -> dict:
        with self._lock:
            return {
                "running": self._running,
                "loop_count": self._loop_count,
                "leader_joints": list(self._leader_joints),
                "follower_joints_cmd": list(self._follower_joints_cmd),
                "follower_joints_actual": list(self._follower_joints_actual),
                "gripper_position": self._gripper_position,
            }

    def get_perf_stats(self) -> dict:
        with self._lock:
            periods = list(self._period_hist)
        avg_period = sum(periods) / len(periods) if periods else 0.0
        actual_hz = (1.0 / avg_period) if avg_period > 0 else 0.0
        return {
            "target_hz": self._params.control_freq,
            "actual_hz": actual_hz,
        }

    def shutdown(self) -> None:
        self.stop()
        if self._follower_arm:
            try:
                self._follower_arm.disable_motors()
            except Exception:
                pass
        if self._leader_arm:
            try:
                self._leader_arm.disable_motors()
            except Exception:
                pass
        self._gripper = None
