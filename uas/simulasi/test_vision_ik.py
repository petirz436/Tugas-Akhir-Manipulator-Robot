#!/usr/bin/env python3
"""
Skrip Verifikasi Fase 2 (2D Vision) & Fase 3 (6-DOF DLS Numerical IK):
1. Uji deteksi warna HSV + proyeksi pinhole kamera overhead pada 3 kotak RGB 5x5x5 cm
   dan bandingkan error lokalisasi terhadap ground-truth MuJoCo.
2. Simpan visualisasi bounding box & centroid ke uas/simulasi/outputs/vision_detection_test.png.
3. Uji konvergensi 6-DOF DLS Numerical IK (top-down grasp) pada seluruh titik kritis workcell.
"""
import os
import sys
import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

from vision import OverheadColorDetector
from kinematics import TaskSpaceIKSolver, top_down_rotation

SCENE_PATH = os.path.join(SIM_DIR, "models", "scene.xml")
OUT_DIR = os.path.join(SIM_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def test_phase2_vision(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    print("=" * 68)
    print("FASE 2 — UJI 2D VISION (HSV SEGMENTATION + PINHOLE BACK-PROJECTION)")
    print("=" * 68)
    detector = OverheadColorDetector(model, camera_name="overhead_cam")
    mode = "Synthetic Pinhole Fallback (Headless)" if detector.use_synthetic_fallback else "MuJoCo Offscreen Renderer"
    print(f"Mode kamera: {mode}")

    detections, rgb_img = detector.detect(data)
    print(f"Total objek terdeteksi: {len(detections)}")

    gt_map = {
        "RED": "cube_red",
        "GREEN": "cube_green",
        "BLUE": "cube_blue",
    }

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(rgb_img)
    ax.set_title("Fase 2: Overhead 2D Vision — HSV Segmentation & Pinhole Localization")
    ax.set_xlabel("u (pixel)")
    ax.set_ylabel("v (pixel)")

    color_hex = {"RED": "#ff3b30", "GREEN": "#34c759", "BLUE": "#007aff"}
    max_err_mm = 0.0

    for det in detections:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, gt_map[det.color])
        gt_pos = data.xpos[bid]
        err_mm = float(np.linalg.norm(det.world_pos - gt_pos)) * 1000.0
        max_err_mm = max(max_err_mm, err_mm)

        print(
            f"  [{det.color:5s}] px=({det.centroid_px[0]:6.1f}, {det.centroid_px[1]:6.1f}) "
            f"est={np.round(det.world_pos, 4)} | gt={np.round(gt_pos, 4)} | "
            f"err={err_mm:.2f} mm | in_pick_zone={det.in_pick_zone}"
        )

        u0, v0, u1, v1 = det.bbox_px
        rect = patches.Rectangle(
            (u0, v0), u1 - u0, v1 - v0,
            linewidth=2, edgecolor=color_hex[det.color], facecolor="none"
        )
        ax.add_patch(rect)
        ax.plot(det.centroid_px[0], det.centroid_px[1], "y+", markersize=10, markeredgewidth=2)
        ax.text(
            u0, max(12, v0 - 8),
            f"{det.color} ({det.world_pos[0]:.3f}, {det.world_pos[1]:.3f})m",
            color="white", fontsize=8, fontweight="bold",
            bbox=dict(facecolor=color_hex[det.color], alpha=0.8, pad=2)
        )

    out_img = os.path.join(OUT_DIR, "vision_detection_test.png")
    fig.tight_layout()
    fig.savefig(out_img, dpi=150)
    plt.close(fig)
    detector.close()
    print(f"Max localization error: {max_err_mm:.2f} mm (target < 3.0 mm)")
    print(f"Visualisasi disimpan ke: {out_img}")
    assert len(detections) == 3, f"Harus mendeteksi 3 kotak RGB, terdeteksi {len(detections)}"
    assert max_err_mm < 3.0, f"Error lokalisasi terlalu besar: {max_err_mm:.2f} mm"


def test_phase3_ik(model: mujoco.MjModel) -> None:
    print("\n" + "=" * 68)
    print("FASE 3 — UJI 6-DOF DAMPED LEAST-SQUARES (DLS) NUMERICAL IK")
    print("=" * 68)
    solver = TaskSpaceIKSolver(model)
    r_down = top_down_rotation(0.0)

    waypoints = [
        ("home",           np.array([0.00,  0.22, 0.32])),
        ("pre_grasp",      np.array([0.00,  0.30, 0.22])),
        ("grasp_pick",     np.array([0.00,  0.30, 0.105])),
        ("lift_pick",      np.array([0.00,  0.30, 0.26])),
        ("over_obstacle",  np.array([0.21,  0.18, 0.28])),
        ("bin_red_pre",    np.array([0.30,  0.06, 0.22])),
        ("bin_red_drop",   np.array([0.30,  0.06, 0.11])),
        ("bin_green_pre",  np.array([0.25, -0.15, 0.22])),
        ("bin_green_drop", np.array([0.25, -0.15, 0.11])),
        ("bin_blue_pre",   np.array([0.05, -0.30, 0.22])),
        ("bin_blue_drop",  np.array([0.05, -0.30, 0.11])),
    ]

    q_prev = None
    all_ok = True
    for name, pos in waypoints:
        res = solver.solve(pos, target_rot=r_down, q_init=q_prev)
        q_prev = res.q if res.converged else None
        status = "OK" if res.converged else "FAIL"
        print(
            f"  [{status:4s}] {name:15s} target={np.round(pos, 3)} | "
            f"pos_err={res.pos_err*1000:5.2f} mm | rot_err={np.rad2deg(res.rot_err):5.2f} deg | "
            f"iter={res.iterations:3d}"
        )
        if not res.converged:
            all_ok = False

    assert all_ok, "Ada waypoint yang gagal konvergen di 6-DOF DLS IK!"
    print("Semua 11 titik kritis workcell KONVERGEN (< 1.0 mm, < 1.15 deg)!")


def main() -> None:
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(150):
        mujoco.mj_step(model, data)

    test_phase2_vision(model, data)
    test_phase3_ik(model)


if __name__ == "__main__":
    main()

