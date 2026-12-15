import sys, json
import numpy as np
import cv2
import pyrealsense2 as rs

PX, PY = int(sys.argv[1]), int(sys.argv[2])   # pixel in 1920x1080 color image
OUT = sys.argv[3]                              # output folder
N_FRAMES = 30
WIN = 3                                        # half window -> 7x7

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
prof = pipe.start(cfg)
try:
    depth_sensor = prof.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    align = rs.align(rs.stream.color)

    for _ in range(40):            # warm-up for auto exposure
        pipe.wait_for_frames()

    zs, color_img, intr = [], None, None
    for _ in range(N_FRAMES):
        fs = align.process(pipe.wait_for_frames())
        d, c = fs.get_depth_frame(), fs.get_color_frame()
        if not d or not c:
            continue
        depth = np.asanyarray(d.get_data()).astype(np.float32) * depth_scale
        patch = depth[PY-WIN:PY+WIN+1, PX-WIN:PX+WIN+1]
        valid = patch[patch > 0]
        if valid.size:
            zs.append(float(np.median(valid)))
        color_img = np.asanyarray(c.get_data()).copy()
        intr = c.profile.as_video_stream_profile().get_intrinsics()

    z = float(np.median(zs)) if zs else 0.0
    xyz = rs.rs2_deproject_pixel_to_point(intr, [float(PX), float(PY)], z) if z > 0 else None

    vis = color_img.copy()
    cv2.drawMarker(vis, (PX, PY), (0, 255, 0), cv2.MARKER_CROSS, 40, 2)
    cv2.imwrite(f"{OUT}/live_color.png", color_img)
    cv2.imwrite(f"{OUT}/live_marked.png", vis)
    cv2.imwrite(f"{OUT}/live_crop.png",
                cv2.resize(vis[PY-120:PY+180, PX-140:PX+100], None, fx=3, fy=3))

    print(json.dumps({
        "pixel": [PX, PY],
        "valid_frames": len(zs),
        "depth_m_median": z,
        "depth_m_std": float(np.std(zs)) if zs else None,
        "xyz_camera_m": xyz,
        "depth_scale": depth_scale,
        "color_intrinsics": {"w": intr.width, "h": intr.height, "fx": intr.fx, "fy": intr.fy,
                             "ppx": intr.ppx, "ppy": intr.ppy, "model": str(intr.model),
                             "coeffs": list(intr.coeffs)},
    }, indent=2))
finally:
    pipe.stop()
