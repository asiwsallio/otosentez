"""xArm'dan YALNIZCA OKUMA: konum, eklem acilari, TCP/dunya ofseti, durum.

Hareket, mod/durum degisikligi veya hata temizleme komutu GONDERMEZ.
Kullanim: python robot_oku.py [ip]     (varsayilan 192.168.1.179)
"""
import json, sys
from xarm.wrapper import XArmAPI

IP = sys.argv[1] if len(sys.argv) > 1 else "192.168.1.179"


def oku(ip=IP):
    arm = XArmAPI(ip, is_radian=False, do_not_open=False)
    try:
        code_p, pos = arm.get_position(is_radian=False)
        code_j, ang = arm.get_servo_angle(is_radian=False)
        return {
            "ip": ip,
            "model": {"eksen": arm.axis, "device_type": arm.device_type,
                      "surum": arm.version, "sn": arm.sn},
            "durum": {"state": arm.state, "mode": arm.mode,
                      "error_code": arm.error_code, "warn_code": arm.warn_code,
                      "motor_enable": getattr(arm, "motor_enable_states", None)},
            "tcp_mm_deg": {"kod": code_p, "x_y_z_roll_pitch_yaw": [round(v, 3) for v in pos]},
            "eklem_deg": {"kod": code_j, "acilar": [round(v, 3) for v in ang]},
            "tcp_offset": arm.tcp_offset,
            "world_offset": arm.world_offset,
            "tcp_load": arm.tcp_load,
        }
    finally:
        arm.disconnect()


if __name__ == "__main__":
    print(json.dumps(oku(), indent=2, ensure_ascii=False, default=str))
