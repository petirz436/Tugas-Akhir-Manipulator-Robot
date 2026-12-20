"""
Modul Fase 6: Evaluasi, Auto-Plotting Grafik Task-Space, & Perekam Video MP4 (FFmpeg)
Menghasilkan bahan evaluasi siap pakai untuk slide PPT UAS:
  1. trajectory_3d.png      — Lintasan 3D Task Space TCP + workcell (konveyor, obstacle, 4 bak)
  2. task_space_xyz.png     — Profil posisi X(t), Y(t), Z(t) Target vs Aktual
  3. velocity_profile.png   — Profil kecepatan linear ||v(t)|| (Catmull-Rom + Time-Scaling) & Gripper
  4. ik_error_summary.png   — Error DLS Numerical IK & Bar Chart Akurasi Penyortiran 20 Kotak
  5. telemetry_log.csv      — Data mentah telemetri untuk analisis tambahan
  6. evaluation_summary.txt — Ringkasan metrik kuantitatif (RMSE, max error, akurasi, durasi)
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
from typing import Dict, Optional
import numpy as np


class FFmpegVideoRecorder:
    """Perekam video MP4 H.264 (yuv420p, kompatibel PowerPoint/Canva) menggunakan ffmpeg pipe."""

    def __init__(self, out_path: str, width: int = 960, height: int = 540, fps: int = 30) -> None:
        self.out_path = out_path
        self.width = width
        self.height = height
        self.fps = fps
        self._proc: Optional[subprocess.Popen] = None
        self.frames_written = 0

        if shutil.which("ffmpeg") is None:
            raise RuntimeError("Binary 'ffmpeg' tidak ditemukan di PATH.")

        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "22",
            "-preset", "fast",
            out_path,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write_frame(self, rgb_uint8: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        if rgb_uint8.shape[:2] != (self.height, self.width):
            raise ValueError(f"Ukuran frame {rgb_uint8.shape[:2]} tidak cocok dengan ({self.height}, {self.width}).")
        self._proc.stdin.write(rgb_uint8.tobytes())
        self.frames_written += 1

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait()
            self._proc = None


def generate_evaluation_artifacts(
    sim_log,
    sorting_totals: Dict[str, int],
    out_dir: str,
    bin_drop_xy: Dict[str, tuple],
) -> Dict[str, str]:
    """Hasilkan seluruh grafik evaluasi, CSV telemetri, dan ringkasan metrik ke out_dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    os.makedirs(out_dir, exist_ok=True)
    t = np.asarray(sim_log.t, dtype=float)
    tgt = np.asarray(sim_log.tcp_target, dtype=float)
    act = np.asarray(sim_log.tcp_actual, dtype=float)
    ik_err_mm = np.asarray(sim_log.ik_pos_err, dtype=float) * 1000.0
    grip = np.asarray(sim_log.gripper_cmd, dtype=float)

    if len(t) < 2:
        return {}

    dt = float(np.median(np.diff(t)))
    vel_tgt = np.gradient(tgt, dt, axis=0)
    vel_act = np.gradient(act, dt, axis=0)
    speed_tgt = np.linalg.norm(vel_tgt, axis=1)
    speed_act = np.linalg.norm(vel_act, axis=1)
    track_err_mm = np.linalg.norm(tgt - act, axis=1) * 1000.0

    # 1. Simpan CSV telemetri (di-downsample tiap 5 step = 20 Hz agar ringan)
    csv_path = os.path.join(out_dir, "telemetry_log.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "state", "x_tgt", "y_tgt", "z_tgt", "x_act", "y_act", "z_act", "speed_act_ms", "ik_err_mm", "track_err_mm", "gripper_cmd"])
        for i in range(0, len(t), 5):
            w.writerow([
                f"{t[i]:.3f}", sim_log.state[i],
                f"{tgt[i,0]:.5f}", f"{tgt[i,1]:.5f}", f"{tgt[i,2]:.5f}",
                f"{act[i,0]:.5f}", f"{act[i,1]:.5f}", f"{act[i,2]:.5f}",
                f"{speed_act[i]:.4f}", f"{ik_err_mm[i]:.3f}", f"{track_err_mm[i]:.3f}", f"{grip[i]:.4f}",
            ])

    # 2. Plot 1: Lintasan 3D Task Space + Elemen Workcell
    fig = plt.figure(figsize=(8.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(tgt[:, 0], tgt[:, 1], tgt[:, 2], "--", color="#1f77b4", linewidth=1.2, alpha=0.75, label="Target Spline TCP")
    ax.plot(act[:, 0], act[:, 1], act[:, 2], "-", color="#d62728", linewidth=1.0, alpha=0.85, label="Aktual TCP (MuJoCo)")

    # Tandai konveyor, sekat obstacle, dan 4 bak/keranjang
    ax.plot([-0.40, 0.40], [0.30, 0.30], [0.08, 0.08], "-", color="#333333", linewidth=6, alpha=0.6, label="Konveyor Nonstop")
    ax.bar3d(0.23, 0.147, 0.0, 0.02, 0.076, 0.14, color="#ff9500", alpha=0.55)

    bin_colors = {"RED": "#e53935", "GREEN": "#43a047", "BLUE": "#1e88e5", "YELLOW": "#f9a825"}
    for cname, (bx, by) in bin_drop_xy.items():
        ax.scatter([bx], [by], [0.03], s=140, c=bin_colors[cname], edgecolors="black", depthshade=False, label=f"Bin {cname}")

    ax.set_title("Lintasan 3D Task Space TCP — Catmull-Rom Spline Collision-Free (40 Kotak)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_xlim(-0.45, 0.65)
    ax.set_ylim(-0.45, 0.45)
    ax.set_zlim(0.0, 0.38)
    ax.view_init(elev=28, azim=130)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    p_traj3d = os.path.join(out_dir, "trajectory_3d.png")
    fig.savefig(p_traj3d, dpi=160)
    plt.close(fig)

    # 3. Plot 2: Posisi Task Space X(t), Y(t), Z(t) (tampilkan 65 detik pertama agar detail terlihat jelas)
    t_win = min(float(t[-1]), 65.0)
    m_win = t <= t_win
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.5), sharex=True)
    labels = ["X (m)", "Y (m)", "Z (m)"]
    for i in range(3):
        axes[i].plot(t[m_win], tgt[m_win, i], "--", color="#1f77b4", linewidth=1.4, label="Target")
        axes[i].plot(t[m_win], act[m_win, i], "-", color="#e53935", linewidth=1.1, alpha=0.9, label="Aktual")
        axes[i].set_ylabel(labels[i])
        axes[i].grid(True, linestyle=":", alpha=0.6)
        if i == 0:
            axes[i].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"Pelacakan Posisi Task Space X, Y, Z (0 – {t_win:.0f} s pertama)")
    axes[2].set_xlabel("Waktu Simulasi (detik)")
    fig.tight_layout()
    p_xyz = os.path.join(out_dir, "task_space_xyz.png")
    fig.savefig(p_xyz, dpi=160)
    plt.close(fig)

    # 4. Plot 3: Profil Kecepatan Linear & Status 2-Finger Gripper
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 5.2), sharex=True)
    ax1.plot(t[m_win], speed_tgt[m_win], "--", color="#1f77b4", linewidth=1.3, label="Target Speed (Catmull-Rom)")
    ax1.plot(t[m_win], speed_act[m_win], "-", color="#2e7d32", linewidth=1.0, alpha=0.85, label="Aktual Speed TCP")
    ax1.axhline(1.05, color="#d62728", linestyle=":", linewidth=1.1, label="Batas v_max (1.05 m/s)")
    ax1.set_ylabel("Kecepatan ||v|| (m/s)")
    ax1.set_title(f"Profil Kecepatan Task Space (Time-Scaling) & Aktuasi 2-Finger Gripper (0 – {t_win:.0f} s)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8)

    ax2.fill_between(t[m_win], 0, grip[m_win] * 1000.0, color="#ff9800", alpha=0.45, label="Perintah Jari Gripper (mm)")
    ax2.plot(t[m_win], grip[m_win] * 1000.0, color="#e65100", linewidth=1.2)
    ax2.set_ylabel("Gripper Close (mm)")
    ax2.set_xlabel("Waktu Simulasi (detik)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    p_vel = os.path.join(out_dir, "velocity_profile.png")
    fig.savefig(p_vel, dpi=160)
    plt.close(fig)

    # 5. Plot 4: Error DLS Numerical IK & Bar Chart Akurasi Penyortiran 20 Kotak
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ax1.plot(t, ik_err_mm, color="#6a1b9a", linewidth=0.9, label=f"DLS IK Error (mean={np.mean(ik_err_mm):.2f} mm)")
    ax1.axhline(1.0, color="#d32f2f", linestyle="--", linewidth=1.1, label="Target Toleransi (1.0 mm)")
    ax1.set_title("Error Konvergensi 6-DOF DLS Numerical IK")
    ax1.set_xlabel("Waktu Simulasi (detik)")
    ax1.set_ylabel("Error Posisi IK (mm)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8)

    cats = ["RED\n(Keranjang)", "GREEN\n(Keranjang)", "BLUE\n(Keranjang)", "YELLOW\n(Bak Ujung)"]
    vals = [sorting_totals.get("RED", 0), sorting_totals.get("GREEN", 0), sorting_totals.get("BLUE", 0), sorting_totals.get("YELLOW", 0)]
    per_color = max(10, max(vals)) if sum(vals) > 20 else 5
    total_target = 4 * per_color
    bars = ax2.bar(cats, vals, color=["#e53935", "#43a047", "#1e88e5", "#f9a825"], edgecolor="black", width=0.58)
    ax2.set_ylim(0, per_color * 1.22)
    ax2.set_ylabel(f"Jumlah Kotak Berhasil (/{per_color})")
    ax2.set_title(f"Akurasi Penyortiran {total_target} Kotak: {sum(vals)}/{total_target} ({100.0*sum(vals)/total_target:.1f}%)")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.25, f"{v}/{per_color}", ha="center", fontweight="bold", fontsize=10)

    fig.tight_layout()
    p_err = os.path.join(out_dir, "ik_error_summary.png")
    fig.savefig(p_err, dpi=160)
    plt.close(fig)

    # 6. Ringkasan Metrik Kuantitatif (evaluation_summary.txt)
    total_ok = sum(vals)
    summary_text = (
        "=== RINGKASAN EVALUASI SIMULASI UAS KELOMPOK 5 ===\n"
        f"Total Durasi Simulasi        : {t[-1]:.2f} detik\n"
        f"Total Sampel Telemetri       : {len(t)} titik (100 Hz)\n"
        f"DLS IK Error (Rata-rata)     : {np.mean(ik_err_mm):.3f} mm\n"
        f"DLS IK Error (P95 / Maks)    : {np.percentile(ik_err_mm, 95):.3f} mm / {np.max(ik_err_mm):.3f} mm\n"
        f"TCP Tracking RMSE (Fisika)   : {np.sqrt(np.mean(track_err_mm**2)):.2f} mm\n"
        f"Kecepatan TCP Maks Aktual    : {np.max(speed_act):.3f} m/s\n"
        f"Akurasi Keranjang RED        : {sorting_totals.get('RED', 0)}/{per_color}\n"
        f"Akurasi Keranjang GREEN      : {sorting_totals.get('GREEN', 0)}/{per_color}\n"
        f"Akurasi Keranjang BLUE       : {sorting_totals.get('BLUE', 0)}/{per_color}\n"
        f"Akurasi Bak Ujung (YELLOW)   : {sorting_totals.get('YELLOW', 0)}/{per_color}\n"
        f"TOTAL AKURASI PENYORTIRAN    : {total_ok}/{total_target} ({100.0 * total_ok / total_target:.1f}%)\n"
    )
    summary_path = os.path.join(out_dir, "evaluation_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    return {
        "trajectory_3d": p_traj3d,
        "task_space_xyz": p_xyz,
        "velocity_profile": p_vel,
        "ik_error_summary": p_err,
        "telemetry_csv": csv_path,
        "summary_txt": summary_path,
    }

