"""
独立测试主臂摇杆 (leader gripper joystick) 是否收到信号。

用法:
    export LD_LIBRARY_PATH=/home/woan/miniforge3/envs/onero_gripper/lib:$LD_LIBRARY_PATH
    python test_joystick.py                       # 默认 /dev/ttyACM0, 自动尝试 develop/canable
    python test_joystick.py /dev/ttyACM0 develop  # 指定 device 和 slcan_type
"""

import os
import sys
import time


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0"
    forced_type = sys.argv[2] if len(sys.argv) > 2 else None

    print(f"[env] LD_LIBRARY_PATH = {os.environ.get('LD_LIBRARY_PATH', '<unset>')}")
    print(f"[env] device          = {device}")
    print(f"[env] slcan_type      = {forced_type or 'auto (develop -> canable)'}")
    print()

    if not os.path.exists(device):
        print(f"[fatal] 串口设备不存在: {device}")
        print("        检查主臂是否上电、USB 是否插好；ls /dev/ttyACM* 看实际枚举到什么")
        return 2

    try:
        import onerogripper_api_py as onerogripper
    except Exception as e:
        print(f"[fatal] import onerogripper_api_py 失败: {e!r}")
        print("        多半是 LD_LIBRARY_PATH 没导出，或者没在 onero_gripper conda 环境里跑")
        return 3
    print("[ok] onerogripper_api_py 已加载")

    joy = onerogripper.GripperControl()
    print("[ok] GripperControl() 实例化")

    candidates = [forced_type] if forced_type else ["develop", "canable"]
    init_ok = False
    used_type = None
    for t in candidates:
        try:
            ok = bool(joy.initialize_joystick(device, t))
        except Exception as e:
            print(f"[try] initialize_joystick({device!r}, {t!r}) -> 异常 {e!r}")
            continue
        print(f"[try] initialize_joystick({device!r}, {t!r}) -> {ok}")
        if ok:
            init_ok = True
            used_type = t
            break

    if not init_ok:
        print()
        print("[fail] 摇杆初始化失败。可能原因：")
        print("       1. /dev/ttyACM0 不是主臂；用 ls /dev/serial/by-id/ 确认")
        print("       2. 主臂端口被 teleop_main.py 占用；先关掉再跑这个脚本")
        print("       3. slcan_type 不对；按住摇杆同时换一种再试")
        print("       4. 主臂硬件未通电 / 摇杆固件未启动")
        return 4

    print(f"[ok] 摇杆初始化成功 (slcan_type={used_type!r})")
    print()
    print("=== 持续读取 get_joystick_pos()，按 Ctrl+C 退出 ===")
    print("    操作摇杆，看下面的数字是否变化（正常应在 0~100 之间）")
    print()

    last_pos = None
    last_change_t = time.time()
    sample_idx = 0
    try:
        while True:
            try:
                pos = float(joy.get_joystick_pos())
            except Exception as e:
                print(f"[err] get_joystick_pos() 抛异常: {e!r}")
                time.sleep(0.5)
                continue

            now = time.time()
            changed = last_pos is None or abs(pos - last_pos) > 0.01
            if changed:
                last_change_t = now
                marker = "*"
            else:
                marker = " "
            sample_idx += 1
            if changed or sample_idx % 20 == 0:
                idle = now - last_change_t
                print(f"[{sample_idx:5d}] pos = {pos:7.3f}  {marker}  (静止 {idle:5.1f}s)")
            last_pos = pos
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n[exit] 用户中断")
        return 0


if __name__ == "__main__":
    sys.exit(main())