"""
Modul Fase 4: Collision-Free Task-Space Path Planner (AABB Via-Points + Spline)
- Mengekstrak Axis-Aligned Bounding Box (AABB) rintangan ('obstacle_wall') dari MuJoCo
- Memeriksa interseksi segmen 3D & kurva spline terhadap AABB + safety margin (ukuran kotak + jari gripper)
- Secara otomatis menyisipkan via-points aman di atas sekat obstacle agar lintasan 100% collision-free.
  Referensi: Tipary et al. (2021), AssyAuto2021 (Collision-Free Pick-and-Place Trajectory Planning).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import mujoco
import numpy as np

from .catmull_rom import TrajectorySample, plan_catmull_rom_trajectory


@dataclass
class AABB:
    bmin: np.ndarray  # [x_min, y_min, z_min]
    bmax: np.ndarray  # [x_max, y_max, z_max]

    def expanded(self, margin: float) -> "AABB":
        return AABB(self.bmin - margin, self.bmax + margin)

    def contains_point(self, p: np.ndarray) -> bool:
        return bool(np.all(p >= self.bmin) and np.all(p <= self.bmax))

    def intersects_segment(self, p0: np.ndarray, p1: np.ndarray) -> bool:
        """Uji interseksi segmen 3D [p0, p1] dengan AABB (Slab Method)."""
        d = p1 - p0
        tmin, tmax = 0.0, 1.0
        for i in range(3):
            if abs(d[i]) < 1e-12:
                if p0[i] < self.bmin[i] or p0[i] > self.bmax[i]:
                    return False
            else:
                inv_d = 1.0 / d[i]
                t1 = (self.bmin[i] - p0[i]) * inv_d
                t2 = (self.bmax[i] - p0[i]) * inv_d
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    return False
        return True


class TaskSpacePathPlanner:
    """Perencana lintasan bebas tabrakan (collision-free) di Task Space."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        obstacle_geom_name: str = "obstacle_wall",
        safety_margin: float = 0.055,
    ) -> None:
        self.model = model
        self.safety_margin = safety_margin
        self.obstacle_aabb = self._extract_geom_aabb(model, data, obstacle_geom_name)
        self.safe_aabb = self.obstacle_aabb.expanded(safety_margin)

    @staticmethod
    def _extract_geom_aabb(model: mujoco.MjModel, data: mujoco.MjData, geom_name: str) -> AABB:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if gid < 0:
            raise ValueError(f"Geom obstacle '{geom_name}' tidak ditemukan di model MJCF.")
        center = data.geom_xpos[gid].copy()
        half_size = model.geom_size[gid].copy()
        return AABB(bmin=center - half_size, bmax=center + half_size)

    def is_trajectory_collision_free(self, traj: TrajectorySample) -> bool:
        """Periksa apakah seluruh titik sampel lintasan bebas dari AABB obstacle + margin."""
        for p in traj.pos:
            if self.safe_aabb.contains_point(p):
                return False
        return True

    def plan_transfer(
        self,
        p_start: np.ndarray,
        p_goal: np.ndarray,
        dt: float = 0.01,
        v_max: float = 0.28,
        a_max: float = 0.75,
        base_keepout_r: float = 0.26,
    ) -> Tuple[TrajectorySample, List[np.ndarray], bool]:
        """
        Rencanakan lintasan transfer collision-free & singularity-free dari p_start ke p_goal:
        1. Hindari silinder base robot (r_xy < base_keepout_r) agar tidak melewati shoulder singularity
           dengan menyisipkan via-points melengkung pada radius aman di sisi +X.
        2. Pastikan seluruh titik lintasan bebas dari AABB obstacle_wall + safety_margin
           dengan mengangkat via-point di atas sekat obstacle.
        """
        p_start = np.asarray(p_start, dtype=float)
        p_goal = np.asarray(p_goal, dtype=float)

        def chord_hits_base(a: np.ndarray, b: np.ndarray) -> bool:
            ab = b[:2] - a[:2]
            denom = float(np.dot(ab, ab))
            if denom < 1e-9:
                return float(np.linalg.norm(a[:2])) < base_keepout_r
            t = float(np.clip(-np.dot(a[:2], ab) / denom, 0.0, 1.0))
            closest = a[:2] + t * ab
            return float(np.linalg.norm(closest)) < base_keepout_r

        def traj_is_safe(traj: TrajectorySample) -> bool:
            if not self.is_trajectory_collision_free(traj):
                return False
            r_xy = np.linalg.norm(traj.pos[:, :2], axis=1)
            return bool(np.all(r_xy >= base_keepout_r - 0.02))

        # Cek apakah transfer lurus bebas obstacle DAN bebas base singularity
        if not self.safe_aabb.intersects_segment(p_start, p_goal) and not chord_hits_base(p_start, p_goal):
            waypoints = [p_start, p_goal]
            traj = plan_catmull_rom_trajectory(waypoints, dt=dt, v_max=v_max, a_max=a_max)
            if traj_is_safe(traj):
                return traj, waypoints, True

        # Bangkitkan via-points melengkung (arc) pada radius aman di sisi +X melewati atas obstacle_wall
        theta_s = float(np.arctan2(p_start[1], p_start[0]))
        theta_g = float(np.arctan2(p_goal[1], p_goal[0]))
        # Pastikan busur melintas lewat sisi +X (sudut antara -pi/2 .. +pi/2)
        dtheta = theta_g - theta_s
        r_arc = float(max(0.29, 0.5 * (np.linalg.norm(p_start[:2]) + np.linalg.norm(p_goal[:2]))))
        n_mid = 1 if abs(dtheta) < 1.3 else 2

        clearance_z = float(self.safe_aabb.bmax[2]) + 0.045
        for extra_z in (0.0, 0.03, 0.06, 0.09):
            z_safe = max(clearance_z + extra_z, float(p_start[2]) + 0.03, float(p_goal[2]) + 0.03)
            mids: List[np.ndarray] = []
            for k in range(1, n_mid + 1):
                frac = k / (n_mid + 1)
                th = theta_s + frac * dtheta
                mids.append(np.array([r_arc * np.cos(th), r_arc * np.sin(th), z_safe], dtype=float))
            waypoints = [p_start] + mids + [p_goal]
            traj = plan_catmull_rom_trajectory(waypoints, dt=dt, v_max=v_max, a_max=a_max)
            if traj_is_safe(traj):
                return traj, waypoints, True

        return traj, waypoints, False

