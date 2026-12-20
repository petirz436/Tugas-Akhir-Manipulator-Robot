#!/usr/bin/env python3
"""
Entry Point Utama Simulasi UAS Kelompok 5 (v2 — Continuous Conveyor & 20 Kotak RGBY):
Integrasi Computer Vision & Task Space Kinematics untuk Penyortiran Barang Otomatis

Penggunaan:
  Mode Viewer 3D Interaktif + Live Kamera 2D Vision:
    .venv/bin/python uas/simulasi/main.py
  Mode Headless Verifikasi Cepat (20 kotak acak):
    .venv/bin/python uas/simulasi/main.py --headless --seed 42
"""
import argparse
import os
import sys
import time
from typing import Optional
import mujoco
import numpy as np

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

from control import SortingFSM
from control.sorting_fsm import BIN_DROP_XY
from utils import FFmpegVideoRecorder, generate_evaluation_artifacts

SCENE_PATH = os.path.join(SIM_DIR, "models", "scene.xml")
OUT_DIR = os.path.join(SIM_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def make_vision_saver(show_window: bool = False):
    """Simpan snapshot kamera overhead + ROI + bounding box 4 warna (dan tampilkan live jika show_window=True)."""
    import matplotlib
    if not show_window:
        matplotlib.use("Agg")
    if show_window:
        matplotlib.rcParams["figure.raise_window"] = False
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    state = {"fig": None, "ax": None}
    color_hex = {
        "RED": "#ff3b30",
        "GREEN": "#34c759",
        "BLUE": "#007aff",
        "YELLOW": "#d4a017",
    }

    def _cb(rgb_img, detections, roi_px, shot_idx):
        if show_window:
            plt.ion()
            if state["fig"] is None:
                state["fig"], state["ax"] = plt.subplots(figsize=(6.4, 4.8))
                state["fig"].canvas.manager.set_window_title("Overhead 2D Vision — Robot View (RGBY)")
            fig, ax = state["fig"], state["ax"]
            ax.clear()
        else:
            # Hanya simpan 3 snapshot sampel agar tidak menghambat simulasi
            if shot_idx > 3:
                return
            fig, ax = plt.subplots(figsize=(6.4, 4.8))

        ax.imshow(rgb_img)
        u0_r, v0_r, u1_r, v1_r = roi_px
        ax.add_patch(patches.Rectangle(
            (u0_r, v0_r), u1_r - u0_r, v1_r - v0_r,
            linewidth=1.5, linestyle="--", edgecolor="#00e5ff", facecolor="none"
        ))
        for det in detections:
            u0, v0, u1, v1 = det.bbox_px
            c = color_hex[det.color]
            ax.add_patch(patches.Rectangle((u0, v0), u1 - u0, v1 - v0, linewidth=2, edgecolor=c, facecolor="none"))
            ax.plot(det.centroid_px[0], det.centroid_px[1], "y+", markersize=10, markeredgewidth=2)
            if det.color == "YELLOW":
                tag = f"[PASS] YELLOW ({det.world_pos[0]:.2f}m)"
            elif det.in_pick_zone:
                tag = f"[INTERCEPT] {det.color} ({det.world_pos[0]:.2f}m)"
            else:
                tag = f"{det.color} ({det.world_pos[0]:.2f}m)"
            ax.text(u0, max(14, v0 - 8), tag, color="white", fontsize=8, fontweight="bold",
                    bbox=dict(facecolor=c, alpha=0.88, pad=2))

        ax.set_title(f"Overhead 2D Vision — Deteksi #{shot_idx}")
        ax.set_xlabel("u (pixel)")
        ax.set_ylabel("v (pixel)")
        fig.tight_layout()
        if shot_idx <= 6:
            out_path = os.path.join(OUT_DIR, f"vision_shot_{shot_idx}.png")
            fig.savefig(out_path, dpi=120)

        if show_window:
            fig.canvas.draw_idle()
            fig.canvas.start_event_loop(0.001)
        else:
            plt.close(fig)

    return _cb


def _step_with_gravcomp(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    fsm: SortingFSM,
    n_substeps: int,
) -> None:
    """Jalankan substeps MuJoCo dengan kompensasi gravitasi & konveyor nonstop presisi per substep."""
    dof_idx = fsm.ik.dof_idx
    for _ in range(n_substeps):
        fsm.apply_conveyor_velocity()
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[dof_idx] = data.qfrc_bias[dof_idx]
        mujoco.mj_step(model, data)


def print_final_verification(model: mujoco.MjModel, data: mujoco.MjData):
    print("\n" + "=" * 72)
    print("HASIL AKHIR VERIFIKASI PENYORTIRAN 40 KOTAK (10R, 10G, 10B + 10Y REJECT)")
    print("=" * 72)
    totals = {"RED": 0, "GREEN": 0, "BLUE": 0, "YELLOW": 0}
    total_ok = 0
    per_color = 10

    for color in ("RED", "GREEN", "BLUE", "YELLOW"):
        bx, by = BIN_DROP_XY[color]
        half_x = 0.135 if color == "YELLOW" else 0.095
        half_y = 0.125 if color == "YELLOW" else 0.095
        for i in range(per_color):
            bname = f"cube_{color.lower()}_{i}"
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            pos = data.xpos[bid]
            inside = (
                abs(pos[0] - bx) <= half_x
                and abs(pos[1] - by) <= half_y
                and pos[2] < 0.145
            )
            if inside:
                totals[color] += 1
                total_ok += 1
            else:
                print(f"  [MELESET] {bname:13s} pos={np.round(pos, 3)} | target_bin=({bx:.2f}, {by:.2f})")

    total_items = 4 * per_color
    for color in ("RED", "GREEN", "BLUE", "YELLOW"):
        label = "BAK UJUNG KONVEYOR" if color == "YELLOW" else f"KERANJANG {color}"
        print(f"  {label:20s}: {totals[color]}/{per_color} kotak masuk")
    print(f"  TOTAL AKURASI       : {total_ok}/{total_items} ({100.0 * total_ok / total_items:.1f}%)")
    return total_ok == total_items, totals


def _export_plots(fsm: SortingFSM, totals: dict) -> None:
    artifacts = generate_evaluation_artifacts(fsm.log, totals, OUT_DIR, BIN_DROP_XY)
    if artifacts:
        print("\nGrafik & Laporan Evaluasi (Fase 6) tersimpan di uas/simulasi/outputs/:")
        for k, path in artifacts.items():
            print(f"  - {k:18s}: {path}")


def run_headless(
    max_sim_time: float = 300.0,
    seed: Optional[int] = None,
    save_plots: bool = True,
    record_video: bool = False,
) -> bool:
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)
    control_dt = 0.01
    n_substeps = max(1, int(round(control_dt / model.opt.timestep)))

    fsm = SortingFSM(model, data, control_dt=control_dt, seed=seed, verbose=True)
    fsm.vision_callback = make_vision_saver(show_window=False)

    recorder = None
    vid_renderer = None
    vid_path = os.path.join(OUT_DIR, "demo_sorting_uas.mp4")
    if record_video:
        try:
            vid_renderer = mujoco.Renderer(model, height=540, width=960)
            recorder = FFmpegVideoRecorder(vid_path, width=960, height=540, fps=30)
            print(f"[VIDEO] Merekam sepanjang simulasi (fast offline render) ke: {vid_path}")
        except Exception as e:
            print(f"[VIDEO] Perekaman dilewati: {e}")

    step_idx = 0
    while data.time < max_sim_time:
        done = fsm.step_control()
        _step_with_gravcomp(model, data, fsm, n_substeps)
        if recorder is not None and vid_renderer is not None and (step_idx % 3 == 0):
            vid_renderer.update_scene(data, camera="overview_cam")
            recorder.write_frame(vid_renderer.render())
        step_idx += 1
        if done:
            _step_with_gravcomp(model, data, fsm, int(1.0 / model.opt.timestep))
            break

    if recorder is not None:
        recorder.close()
        print(f"[VIDEO] Selesai merekam ({recorder.frames_written} frames) -> {vid_path}")
    if vid_renderer is not None:
        vid_renderer.close()

    ok, totals = print_final_verification(model, data)
    if save_plots:
        _export_plots(fsm, totals)
    fsm.close()
    return ok


def run_interactive(
    show_cam: bool = False,
    seed: Optional[int] = None,
    record_video: bool = False,
    save_plots: bool = True,
) -> None:
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)
    control_dt = 0.01
    n_substeps = max(1, int(round(control_dt / model.opt.timestep)))

    fsm = SortingFSM(model, data, control_dt=control_dt, seed=seed, verbose=True)
    fsm.vision_callback = make_vision_saver(show_window=show_cam)

    recorder = None
    vid_renderer = None
    vid_path = os.path.join(OUT_DIR, "demo_sorting_uas.mp4")
    if record_video:
        try:
            vid_renderer = mujoco.Renderer(model, height=540, width=960)
            recorder = FFmpegVideoRecorder(vid_path, width=960, height=540, fps=30)
            print(f"[VIDEO] Merekam demo simulasi ke: {vid_path} (30 FPS, overview_cam)")
        except Exception as e:
            print(f"[VIDEO] Perekaman dilewati: {e}")

    step_idx = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -28
            viewer.cam.distance = 1.35
            viewer.cam.lookat[:] = [0.15, 0.05, 0.14]

        while viewer.is_running():
            t0 = time.perf_counter()
            done = fsm.step_control()
            _step_with_gravcomp(model, data, fsm, n_substeps)
            # Sync viewer pada 50 Hz (cukup mulus & hemat CPU/GPU)
            if step_idx % 2 == 0:
                viewer.sync()

            # Rekam setiap 3 step kontrol (~33.3 Hz -> 30 FPS smooth)
            if recorder is not None and vid_renderer is not None and (step_idx % 3 == 0):
                vid_renderer.update_scene(data, camera="overview_cam")
                recorder.write_frame(vid_renderer.render())
            step_idx += 1

            elapsed = time.perf_counter() - t0
            if elapsed < control_dt:
                time.sleep(control_dt - elapsed)
            if done:
                _, totals = print_final_verification(model, data)
                if save_plots:
                    _export_plots(fsm, totals)
                if recorder is not None:
                    recorder.close()
                    print(f"[VIDEO] Selesai merekam ({recorder.frames_written} frames) -> {vid_path}")
                    recorder = None
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.05)
                break

    if recorder is not None:
        recorder.close()
    if vid_renderer is not None:
        vid_renderer.close()
    fsm.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulasi Penyortiran 40 Kotak RGBY Konveyor Nonstop (MuJoCo)")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa viewer GUI untuk verifikasi cepat")
    parser.add_argument("--show-cam", action="store_true", help="Tampilkan jendela popup Matplotlib 2D Vision (bisa bentrok event loop X11 di beberapa desktop)")
    parser.add_argument("--record-video", action="store_true", help="Rekam video demo MP4 ke uas/simulasi/outputs/demo_sorting_uas.mp4")
    parser.add_argument("--no-plots", action="store_true", help="Lewati pembuatan grafik evaluasi otomatis")
    parser.add_argument("--seed", type=int, default=None, help="Seed randomizer (default: acak tiap sesi)")
    args = parser.parse_args()

    if args.headless:
        ok = run_headless(seed=args.seed, save_plots=not args.no_plots, record_video=args.record_video)
        sys.exit(0 if ok else 1)
    else:
        run_interactive(
            show_cam=args.show_cam,
            seed=args.seed,
            record_video=args.record_video,
            save_plots=not args.no_plots,
        )


if __name__ == "__main__":
    main()
