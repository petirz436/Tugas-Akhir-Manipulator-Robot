"""
Modul Fase 2 (v2): 2D Computer Vision (Overhead Camera — 4 Warna RGBY & Multi-Objek)
- Konversi RGB -> HSV murni dengan NumPy
- Conveyor Belt ROI Mask agar keranjang & obstacle di luar konveyor diabaikan 100%
- Segmentasi 4 warna: RED, GREEN, BLUE (target sortir) & YELLOW (reject / pass-through)
- Pemisahan multi-objek per warna (horizontal run clustering di sepanjang sumbu konveyor)
- Proyeksi balik kamera pinhole (u, v, z_top) -> Task Space Base Frame (x, y, z)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import mujoco
import numpy as np


@dataclass
class DetectedObject:
    color: str                         # "RED" | "GREEN" | "BLUE" | "YELLOW"
    centroid_px: Tuple[float, float]   # (u, v) piksel
    bbox_px: Tuple[int, int, int, int] # (u_min, v_min, u_max, v_max)
    area_px: int
    world_pos: np.ndarray              # [x, y, z] estimasi pusat kotak di frame base robot (m)
    in_pick_zone: bool                 # True jika berada dalam jendela intercept zona pick


def rgb_to_hsv_np(rgb_uint8: np.ndarray) -> np.ndarray:
    """Konversi citra RGB uint8 (H, W, 3) ke HSV float32: H in [0, 360), S in [0, 1], V in [0, 1]."""
    rgb = rgb_uint8.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.max(rgb, axis=-1)
    cmin = np.min(rgb, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-6
    r_max = mask & (cmax == r)
    g_max = mask & (cmax == g)
    b_max = mask & (cmax == b)

    h[r_max] = (60.0 * (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0))
    h[g_max] = (60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0))
    h[b_max] = (60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0))

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return np.stack([h, s, v], axis=-1)


class OverheadColorDetector:
    """Detektor 2D Vision multi-objek 4 warna (RGBY) untuk kamera overhead MuJoCo."""

    def __init__(
        self,
        model: mujoco.MjModel,
        camera_name: str = "overhead_cam",
        width: int = 320,
        height: int = 240,
        z_surface: float = 0.08,
        cube_size: float = 0.05,
        pick_x_range: Tuple[float, float] = (-0.24, 0.18),
        min_area_px: int = 35,
    ) -> None:
        self.model = model
        self.camera_name = camera_name
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' tidak ditemukan di model MJCF.")

        self.width = width
        self.height = height
        self.z_surface = z_surface
        self.cube_size = cube_size
        self.z_top = z_surface + cube_size
        self.z_center = z_surface + 0.5 * cube_size
        self.pick_x_range = pick_x_range
        self.min_area_px = min_area_px

        fovy_rad = np.deg2rad(model.cam_fovy[self.cam_id])
        self.fy = (0.5 * height) / np.tan(0.5 * fovy_rad)
        self.fx = self.fy
        self.cx = 0.5 * width
        self.cy = 0.5 * height

        # Cache daftar body kotak untuk synthetic fallback (mendukung 3 maupun 20 kotak)
        self._cube_bodies: List[Tuple[int, Tuple[int, int, int]]] = []
        color_rgb_map = {
            "cube_red": (235, 38, 38),
            "cube_green": (38, 210, 64),
            "cube_blue": (38, 102, 242),
            "cube_yellow": (245, 214, 30),
        }
        for bid in range(model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if not bname:
                continue
            for prefix, rgb_val in color_rgb_map.items():
                if bname.startswith(prefix):
                    self._cube_bodies.append((bid, rgb_val))
                    break

        self._renderer: Optional[mujoco.Renderer] = None
        self.use_synthetic_fallback = False
        try:
            self._renderer = mujoco.Renderer(model, height=height, width=width)
        except Exception:
            self._renderer = None
            self.use_synthetic_fallback = True

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def get_camera_extrinsics(self, data: mujoco.MjData) -> Tuple[np.ndarray, np.ndarray]:
        cam_pos = data.cam_xpos[self.cam_id].copy()
        cam_rot = data.cam_xmat[self.cam_id].reshape(3, 3).copy()
        return cam_pos, cam_rot

    def capture_rgb(self, data: mujoco.MjData) -> np.ndarray:
        if self._renderer is not None:
            self._renderer.update_scene(data, camera=self.camera_name)
            return self._renderer.render()
        return self._render_synthetic_pinhole(data)

    def _project_world_to_px(self, p_world: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray) -> Tuple[float, float]:
        p_cam = cam_rot.T @ (p_world - cam_pos)
        depth = -p_cam[2]
        u = self.cx + self.fx * (p_cam[0] / depth)
        v = self.cy - self.fy * (p_cam[1] / depth)
        return float(u), float(v)

    def _render_synthetic_pinhole(self, data: mujoco.MjData) -> np.ndarray:
        img = np.full((self.height, self.width, 3), 215, dtype=np.uint8)
        cam_pos, cam_rot = self.get_camera_extrinsics(data)

        def fill_world_rect(x0: float, x1: float, y0: float, y1: float, z: float, rgb: Tuple[int, int, int]) -> None:
            c1 = self._project_world_to_px(np.array([x0, y0, z]), cam_pos, cam_rot)
            c2 = self._project_world_to_px(np.array([x1, y1, z]), cam_pos, cam_rot)
            u_min = max(0, int(np.floor(min(c1[0], c2[0]))))
            u_max = min(self.width, int(np.ceil(max(c1[0], c2[0]))))
            v_min = max(0, int(np.floor(min(c1[1], c2[1]))))
            v_max = min(self.height, int(np.ceil(max(c1[1], c2[1]))))
            if u_max > u_min and v_max > v_min:
                img[v_min:v_max, u_min:u_max] = rgb

        fill_world_rect(-0.42, 0.42, 0.23, 0.37, self.z_surface, (32, 34, 38))

        half = 0.5 * self.cube_size
        for bid, color_rgb in self._cube_bodies:
            pos = data.xpos[bid]
            if abs(pos[1] - 0.30) < 0.09 and -0.45 < pos[0] < 0.45 and pos[2] > 0.06:
                fill_world_rect(
                    pos[0] - half, pos[0] + half,
                    pos[1] - half, pos[1] + half,
                    pos[2] + half,
                    color_rgb,
                )
        return img

    def pixel_to_world(self, u: float, v: float, data: mujoco.MjData, z_plane: Optional[float] = None) -> np.ndarray:
        if z_plane is None:
            z_plane = self.z_top

        cam_pos, cam_rot = self.get_camera_extrinsics(data)
        ray_cam = np.array([
            (u - self.cx) / self.fx,
            -(v - self.cy) / self.fy,
            -1.0,
        ], dtype=float)
        ray_world = cam_rot @ ray_cam
        t = (z_plane - cam_pos[2]) / ray_world[2]
        hit_top = cam_pos + t * ray_world
        return np.array([hit_top[0], hit_top[1], self.z_center], dtype=float)

    def get_conveyor_roi_px(self, data: mujoco.MjData) -> Tuple[int, int, int, int]:
        """Region of Interest (ROI) khusus sabuk konveyor agar keranjang & obstacle diabaikan."""
        cam_pos, cam_rot = self.get_camera_extrinsics(data)
        c1 = self._project_world_to_px(np.array([-0.36, 0.235, self.z_surface]), cam_pos, cam_rot)
        c2 = self._project_world_to_px(np.array([0.26, 0.365, self.z_surface]), cam_pos, cam_rot)
        u0 = max(0, int(np.floor(min(c1[0], c2[0]))))
        u1 = min(self.width, int(np.ceil(max(c1[0], c2[0]))))
        v0 = max(0, int(np.floor(min(c1[1], c2[1]))))
        v1 = min(self.height, int(np.ceil(max(c1[1], c2[1]))))
        return u0, v0, u1, v1

    def _split_horizontal_blobs(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        """Pisahkan beberapa kotak berwarna sama sepanjang sumbu horizontal konveyor (kolom u)."""
        col_has = np.any(mask, axis=0)
        if not np.any(col_has):
            return []
        padded = np.concatenate([[False], col_has, [False]])
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        return [(int(s), int(e)) for s, e in zip(starts, ends)]

    def detect_from_rgb(self, rgb_img: np.ndarray, data: mujoco.MjData) -> List[DetectedObject]:
        """Segmentasi HSV 4 warna (RED, GREEN, BLUE, YELLOW) di dalam ROI sabuk konveyor."""
        hsv = rgb_to_hsv_np(rgb_img)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

        u0_roi, v0_roi, u1_roi, v1_roi = self.get_conveyor_roi_px(data)
        roi_mask = np.zeros((self.height, self.width), dtype=bool)
        roi_mask[v0_roi:v1_roi, u0_roi:u1_roi] = True

        sv_ok = roi_mask & (s >= 0.45) & (v >= 0.25)
        color_masks: Dict[str, np.ndarray] = {
            "RED": sv_ok & ((h <= 12.0) | (h >= 348.0)),
            "YELLOW": roi_mask & (s >= 0.55) & (v >= 0.45) & (h >= 42.0) & (h <= 72.0),
            "GREEN": sv_ok & (h >= 85.0) & (h <= 160.0),
            "BLUE": sv_ok & (h >= 195.0) & (h <= 255.0),
        }

        detections: List[DetectedObject] = []
        for color_name, full_mask in color_masks.items():
            for u_start, u_end in self._split_horizontal_blobs(full_mask):
                sub_mask = full_mask[:, u_start:u_end]
                ys, xs_local = np.nonzero(sub_mask)
                area = int(xs_local.size)
                if area < self.min_area_px:
                    continue
                xs = xs_local + u_start
                u_c = float(np.mean(xs))
                v_c = float(np.mean(ys))
                bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                world_pos = self.pixel_to_world(u_c, v_c, data)

                in_pick = (
                    self.pick_x_range[0] <= world_pos[0] <= self.pick_x_range[1]
                    and abs(world_pos[1] - 0.30) <= 0.055
                )

                detections.append(
                    DetectedObject(
                        color=color_name,
                        centroid_px=(u_c, v_c),
                        bbox_px=bbox,
                        area_px=area,
                        world_pos=world_pos,
                        in_pick_zone=in_pick,
                    )
                )

        # Urutkan dari yang paling maju (x terbesar) ke belakang
        detections.sort(key=lambda d: -float(d.world_pos[0]))
        return detections

    def detect(self, data: mujoco.MjData) -> Tuple[List[DetectedObject], np.ndarray]:
        rgb = self.capture_rgb(data)
        return self.detect_from_rgb(rgb, data), rgb
