# Integrasi Computer Vision dan Task Space Kinematics untuk Penyortiran Barang Otomatis pada Manipulator Industri

Simulasi sel kerja (*workcell*) penyortiran otomatis berbasis **Python** dan **MuJoCo (MJCF)** yang mengintegrasikan **2D Computer Vision**, **Collision-Free Task-Space Trajectory Planning**, dan **6-DOF Damped Least-Squares (DLS) Numerical Inverse Kinematics**.

Manipulator **6-DOF MyCobot 280 (skala 2.0×, reach ~0.56 m)** dilengkapi **2-Finger Parallel Gripper** berbasis fisika kontak murni (`condim=4`), **kamera 2D overhead**, **konveyor nonstop (`0.090 m/s`)**, **sekat obstacle**, **40 kubus acak `5×5×5 cm` (10 Merah, 10 Hijau, 10 Biru, 10 Kuning)**, serta **3 keranjang sortir 2 lapis** + **1 bak penampung ujung konveyor**.

### Anggota Kelompok 5 — RK A2
*Teknik Robotika dan Kecerdasan Buatan · Fakultas Teknologi Maju dan Multidisiplin · Universitas Airlangga*

| Nama | NIM |
| :--- | :---: |
| Dana Maulana | 163241069 |
| M Fathir Rabbany | 163241035 |
| Ardi Pratama | 163241056 |
| Farel Daffa Ramadhan | 163241040 |
| Rayyan Rabani Basith | 163241073 |

---

## 1. Demo Simulasi & Hasil Evaluasi

### Video Simulasi MuJoCo (40 Kubus Acak, Konveyor Nonstop)

<video src="https://github.com/petirz436/Tugas-Akhir-Manipulator-Robot/raw/main/uas/simulasi/outputs/demo_sorting_uas.mp4" controls width="100%"></video>

> Jika pemutar video tidak muncul langsung di browser, unduh atau putar langsung melalui tautan berikut: [demo_sorting_uas.mp4](uas/simulasi/outputs/demo_sorting_uas.mp4)

### Ringkasan Metrik Evaluasi (`--seed 42`)
- **Akurasi Penyortiran Total:** **`40/40 (100.0%)`** (`RED 10/10`, `GREEN 10/10`, `BLUE 10/10`, `YELLOW 10/10` ke bak ujung)
- **Error 6-DOF DLS Numerical IK:** rata-rata **`0.544 mm`**, P95 **`0.968 mm`**
- **Total Durasi Siklus 40 Kubus:** **`221.99 detik`** (`22.200` sampel telemetri pada `100 Hz`)

### Grafik Hasil Evaluasi

| Lintasan 3D Task Space TCP (`Catmull–Rom Spline`) | Error Konvergensi DLS IK & Akurasi Sortir (`40/40`) |
| :---: | :---: |
| ![Lintasan 3D Task Space](uas/simulasi/outputs/trajectory_3d.png) | ![Error IK dan Akurasi](uas/simulasi/outputs/ik_error_summary.png) |

| Pelacakan Posisi `X(t), Y(t), Z(t)` | Profil Kecepatan (`Time-Scaling`) & Gripper |
| :---: | :---: |
| ![Task Space XYZ](uas/simulasi/outputs/task_space_xyz.png) | ![Profil Kecepatan](uas/simulasi/outputs/velocity_profile.png) |

| Deteksi Kamera 2D Overhead (`RGB → HSV` + `Conveyor ROI`) |
| :---: |
| ![Deteksi 2D Vision](uas/simulasi/outputs/vision_shot_1.png) |

---

## 2. Alur Algoritma (Flowchart & Deskripsi)

### Diagram Alur Sistem (*Offline Precomputation* & *Online Execution*)

```mermaid
flowchart TD
    subgraph OFFLINE ["Fase 1: Offline Precomputation"]
        O1["Load Model MJCF: MyCobot 280 (2x) + 2-Finger Gripper + Workcell"] --> O2["Kalibrasi Kamera Overhead (Intrinsik fovy & Ekstrinsik) + Conveyor ROI"]
        O2 --> O3["Ekstraksi AABB Sekat Obstacle + Safety Margin & Zona Keep-Out Base"]
        O3 --> O4["Acak Antrean 40 Kotak RGBY (10/warna, bebas Kuning berurutan)"]
    end

    subgraph ONLINE ["Fase 2: Online Planning & Execution (Loop Konveyor Nonstop)"]
        N1["Konveyor Gerakkan Kotak Terus-Menerus (v_belt = 0.09 m/s)"] --> N2["Capture Frame overhead_cam -> Konversi RGB ke HSV dalam ROI"]
        N2 --> N3{"Ada Objek di Zona Tangkap?"}
        N3 -- Tidak --> N1
        N3 -- "Ya (YELLOW)" --> N4["Log Pass-Through -> Biarkan Kotak Jatuh ke Bak Ujung Konveyor"]
        N4 --> N1
        N3 -- "Ya (RED/GREEN/BLUE)" --> N5["Proyeksi Pinhole (u,v) -> Koordinat Task Space (x0, y, z)"]
        N5 --> N6["Dynamic Predictive Intercept: Pre-Grasp -> Descend -> Jepit Gripper (v_rel = 0)"]
        N6 --> N7["Bangkitkan Via-Points Collision-Free & Singularity-Free ke Slot Keranjang"]
        N7 --> N8["Catmull-Rom Spline + Time-Scaling di Task Space"]
        N8 --> N9["DLS Numerical IK 6-DOF -> Kirim Target Sudut Sendi + Kompensasi Gravitasi"]
        N9 --> N10["Buka Gripper di Slot Keranjang Tujuan -> Retreat ke Pose Ready"]
        N10 --> N11{"Semua 40 Kotak Selesai?"}
        N11 -- Belum --> N1
        N11 -- Ya --> N12["Ekspor 4 Grafik Evaluasi, CSV Telemetri & Video Demo MP4"]
    end

    O4 --> N1
```

### Penjelasan Deskriptif Alur Algoritma
1. **Inisialisasi (Offline):** Model robot, gripper, konveyor, sekat obstacle, dan 4 keranjang dimuat; kamera dikalibrasi; antrean 40 kubus (`10R, 10G, 10B, 10Y`) diacak dengan aturan tidak boleh ada `YELLOW` muncul berurutan.
2. **Pemindaian Konveyor Nonstop:** Sabuk konveyor menggerakkan kubus secara kontinu (`0.090 m/s`), sementara modul 2D Vision memindai area *Conveyor ROI* pada `~11 Hz` menggunakan segmentasi HSV.
3. **Klasifikasi & Keputusan Sortir:** Jika objek di zona tangkap berwarna `YELLOW`, sistem melewatkannya (*pass-through*) hingga jatuh ke `bin_yellow` di ujung konveyor. Jika `RED`, `GREEN`, atau `BLUE`, centroid piksel `(u, v)` diproyeksikan ke koordinat Task Space 3D.
4. **Dynamic Predictive Intercept:** Gripper bergerak ke atas kubus lalu turun dan menutup sambil bergerak searah konveyor ($v_{\text{relatif}} = 0$) berdasarkan prediksi $x_{\text{pred}}(t) = x_0 + v_{\text{belt}} \cdot \Delta t$.
5. **Perencanaan Lintasan Bebas Tabrakan:** *Path planner* memeriksa potensi tabrakan terhadap **AABB** `obstacle_wall` dan radius aman base (`r >= 0.26 m`), menyisipkan *via-points* melengkung di atas sekat, lalu menghaluskannya dengan **Catmull–Rom Spline ($\beta=1$) + Time-Scaling**.
6. **Eksekusi Kinematika & Penempatan:** Setiap titik lintasan dipecahkan oleh **6-DOF DLS Numerical IK** menjadi sudut sendi `j1..j6`, dikirim ke aktuator PD dengan kompensasi gravitasi (`qfrc_bias`), lalu kubus dilepas ke **10 slot 2 lapis** di keranjang tujuan.
7. **Evaluasi Otomatis:** Setelah seluruh 40 kubus selesai diproses, sistem mengekspor 4 grafik evaluasi, `telemetry_log.csv`, `evaluation_summary.txt`, dan video `.mp4` (jika `--record-video` aktif).

---

## 3. Penjelasan Metode Inti

| Modul | Metode & Implementasi | Lokasi Kode |
| :--- | :--- | :--- |
| **2D Computer Vision** | Konversi `RGB → HSV` (NumPy `320×240`), *Conveyor ROI Mask*, *Horizontal Blob Splitting* (multi-objek), dan *Pinhole Ray–Plane Intersection* $(u,v,z_{\text{top}}) \rightarrow (x,y,z)$. | [`uas/simulasi/vision/color_detector.py`](uas/simulasi/vision/color_detector.py) |
| **Path & Trajectory Planning** | *AABB Collision Checking (3D Slab Method)* + *Base Singularity Keep-Out Arc* (`r ≥ 0.26 m`), diinterpolasi dengan **Catmull–Rom Spline ($\beta=1$)** + *Quintic Time-Law* + *Time-Scaling* ($v_{\max}, a_{\max}$). | [`uas/simulasi/planning/path_planner.py`](uas/simulasi/planning/path_planner.py)<br>[`uas/simulasi/planning/catmull_rom.py`](uas/simulasi/planning/catmull_rom.py) |
| **Task Space Kinematics** | *Forward Kinematics*, *Jacobian Geometri 6×6*, dan **6-DOF Damped Least-Squares (DLS) Numerical IK** ($\Delta \mathbf{q} = \mathbf{J}_w^T (\mathbf{J}_w\mathbf{J}_w^T + \lambda^2\mathbf{I})^{-1}\mathbf{e}_w$) + *top-down orientation lock*. | [`uas/simulasi/kinematics/ik_solver.py`](uas/simulasi/kinematics/ik_solver.py) |
| **Kontrol & Fisika** | *Finite State Machine (FSM)* konveyor nonstop + *Predictive Intercept*, kompensasi gravitasi (`qfrc_bias`), dan *2-Finger PD Force-Closure* (`condim=4`). | [`uas/simulasi/control/sorting_fsm.py`](uas/simulasi/control/sorting_fsm.py)<br>[`uas/simulasi/models/robot_gripper.xml`](uas/simulasi/models/robot_gripper.xml) |

---

## 4. Cara Menjalankan Simulasi

### Prasyarat
- Python `3.10+`
- Paket Python: `mujoco`, `numpy`, `matplotlib`
- Opsional untuk merekam video `.mp4`: `ffmpeg`

```bash
git clone https://github.com/petirz436/Tugas-Akhir-Manipulator-Robot.git
cd Tugas-Akhir-Manipulator-Robot
pip install mujoco numpy matplotlib
```

### Perintah Eksekusi
1. **Simulasi Interaktif 3D (Viewer MuJoCo):**
   ```bash
   python uas/simulasi/main.py
   ```
2. **Simulasi Interaktif + Rekam Video Demo `.mp4`:**
   ```bash
   python uas/simulasi/main.py --record-video
   ```
3. **Verifikasi Cepat Tanpa GUI (*Headless* + Export Grafik & CSV):**
   ```bash
   python uas/simulasi/main.py --headless --seed 42
   ```
4. **Uji Akurasi Modul Vision & 6-DOF DLS IK:**
   ```bash
   python uas/simulasi/test_vision_ik.py
   ```

### Kontrol Viewer MuJoCo
| Kontrol | Fungsi |
| :--- | :--- |
| **Drag Klik Kiri** | Putar sudut pandang kamera (*orbit*) |
| **Drag Klik Kanan** | Geser posisi kamera (*pan*) |
| **Scroll Mouse** | Zoom in / Zoom out |
| **`[` / `]`** | Berpindah kamera (`Free` ↔ `overview_cam` ↔ `overhead_cam`) |
| **`Spasi`** | Pause / Resume simulasi |

---

## 5. Struktur Repository

```text
.
├── README.md
├── .gitignore
└── uas/
    ├── bacaan/                        # 3 paper jurnal & konferensi acuan
    │   ├── AssyAuto2021.pdf           # Paper Utama (Tipary et al., 2021)
    │   ├── electronics-09-01424.pdf   # Pendukung: Catmull–Rom Spline (Kim et al., 2020)
    │   └── 2019-COMRob2.pdf           # Pendukung: Visual Estimation (Orozco-Soto et al., 2019)
    └── simulasi/
        ├── main.py                    # Entry point simulasi (interaktif, headless, video)
        ├── verify_scene.py            # Verifikasi model MJCF & fisika awal
        ├── test_vision_ik.py          # Pengujian akurasi 2D Vision & 6-DOF DLS IK
        ├── models/                    # scene.xml, robot_gripper.xml, workcell.xml
        ├── vision/                    # color_detector.py (HSV + ROI + Pinhole)
        ├── kinematics/                # ik_solver.py (FK, Jacobian, DLS IK)
        ├── planning/                  # path_planner.py (AABB) & catmull_rom.py (Spline)
        ├── control/                   # sorting_fsm.py (Conveyor Nonstop & FSM)
        ├── utils/                     # logger_plotter.py (Grafik, CSV & FFmpeg MP4)
        └── outputs/                   # Grafik evaluasi, video MP4 & log telemetri
```

---

## 6. Referensi Ilmiah
1. **Tipary, B., Kovács, A., & Erdős, G. (2021).** *Planning and optimization of robotic pick-and-place operations in highly constrained industrial environments.* ([`AssyAuto2021.pdf`](uas/bacaan/AssyAuto2021.pdf))
2. **Kim, J., Jin, M., Park, S. H., Chung, S. Y., & Hwang, M. J. (2020).** *Task Space Trajectory Planning for Robot Manipulators to Follow 3-D Curved Contours.* Electronics, 9(9), 1424. ([`electronics-09-01424.pdf`](uas/bacaan/electronics-09-01424.pdf))
3. **Orozco-Soto, S. M., et al. (2019).** *Task-Space Control of Robot Manipulator using Robust Visual Estimation.* XXI Congreso Mexicano de Robótica (COMRob). ([`2019-COMRob2.pdf`](uas/bacaan/2019-COMRob2.pdf))
