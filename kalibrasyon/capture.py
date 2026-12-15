"""RealSense D435i'den hizalanmis renk + derinlik yakalar.

Cikti (OUT klasorune):
  color.png            1920x1080 renk goruntusu
  depth_m.npy          renk goruntusune hizalanmis derinlik (metre, 0 = gecersiz),
                       N karenin piksel bazinda medyani
  intrinsics.json      renk kamerasinin ic parametreleri
Kullanim: python capture.py <OUT_klasoru> [kare_sayisi]
"""
import sys, json, os
import numpy as np
import cv2
import pyrealsense2 as rs

OUT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
os.makedirs(OUT, exist_ok=True)

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
prof = pipe.start(cfg)
try:
    dev = prof.get_device()
    depth_scale = dev.first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    for _ in range(45):                       # otomatik pozlama otursun
        pipe.wait_for_frames()

    stack, color, intr = [], None, None
    while len(stack) < N:
        fs = align.process(pipe.wait_for_frames())
        d, c = fs.get_depth_frame(), fs.get_color_frame()
        if not d or not c:
            continue
        stack.append(np.asanyarray(d.get_data()).copy())
        color = np.asanyarray(c.get_data()).copy()
        intr = c.profile.as_video_stream_profile().get_intrinsics()

    st = np.stack(stack).astype(np.float32)
    st[st == 0] = np.nan
    valid_ratio = np.mean(~np.isnan(st), axis=0)
    med = np.nanmedian(st, axis=0)
    med[(valid_ratio < 0.5) | np.isnan(med)] = 0
    depth_m = (med * depth_scale).astype(np.float32)

    cv2.imwrite(os.path.join(OUT, "color.png"), color)
    np.save(os.path.join(OUT, "depth_m.npy"), depth_m)
    with open(os.path.join(OUT, "intrinsics.json"), "w") as f:
        json.dump({"width": intr.width, "height": intr.height,
                   "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
                   "model": str(intr.model), "coeffs": list(intr.coeffs),
                   "depth_scale": depth_scale,
                   "serial": dev.get_info(rs.camera_info.serial_number),
                   "frames": N}, f, indent=2)
    print("ok", color.shape, "gecerli derinlik orani:", float(np.mean(depth_m > 0)))
finally:
    pipe.stop()
