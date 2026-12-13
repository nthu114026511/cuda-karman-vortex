# CUDA Karman Vortex Simulator

這是一個最小化的 CUDA headless 2D Karman vortex street 模擬程式。預設場景是上往下流過圓柱的 incompressible Stable Fluids 近似，用來產生 Re=300 的 density / vorticity snapshots。

## 預設場景

- Domain: `x ∈ [-1.2, 1.2]`, `y ∈ [-8.0, 1.2]`
- Grid: `nx = 512`, `ny = 2048`, cell-centered（4090 導向預設；可用環境變數降規）
- Time: `T = 24.0`; `dt` 會依 `KARMAN_MAX_CFL=0.28` 自動下修，高解析度預設約 `0.000839`。若要看更長的尾流演化，可用 `KARMAN_T=40`
- Inflow: top full-width `u = 0`, `v = -1.5`
- Outflow: bottom zero-gradient
- Side walls: slip wall
- Cylinder: center `(0.0, 0.2)`, radius `0.2`, no-slip mask
- Viscosity: `nu = 0.002`
- Reynolds number: `Re = U * D / nu = 1.5 * 0.4 / 0.002 = 300`
- Dye source: top two rows, `|x| <= 0.35`
- Wake seed: 圓柱後方的小型確定性擾動，預設 `KARMAN_WAKE_SEED=0.02`，避免高解析度尾流鎖在完全對稱狀態

## 預覽

![Density snapshots](media/karman_density_snapshots.png)

![Vorticity snapshots](media/karman_vorticity_snapshots.png)

預設執行也會輸出 `karman_vortex_street_snapshots.png`，用紅/藍渦量核心疊在淡密度場上，作為主要 Karman vortex street 呈現。

動畫預覽：

![Density animation](media/karman_density.gif)

![Vorticity animation](media/karman_vorticity.gif)

## Requirements

Linux + NVIDIA GPU 環境建議安裝：

```bash
sudo apt install build-essential cmake
# 另需 NVIDIA driver 與 CUDA Toolkit，並確保 nvcc 在 PATH 中。
```

預設 CUDA architecture 是 `89`（RTX 4090 / Ada）。其他 GPU 可覆寫：

```bash
CUDA_ARCHITECTURES=86 ./build.sh
```

## Build

```bash
./build.sh
```

成功後會產生：

```bash
build/fluid
```

## Run

直接跑預設垂直 Karman street 展示：

```bash
./build/fluid
```

如果只是 smoke test，可先降到舊展示解析度：

```bash
KARMAN_NX=64 KARMAN_NY=256 KARMAN_STEPS=400 ./build/fluid
```

預設輸出到 `outputs/<時間>_<解析度>/`，避免不同 run 或不同解析度互相覆蓋。例如：

```text
outputs/20260601_123045_512x2048/
├── karman_density.png
├── karman_density_snapshots.png
├── karman_vorticity.png
├── karman_vorticity_snapshots.png
├── karman_vortex_street.png
└── karman_vortex_street_snapshots.png
```

如果改跑 `KARMAN_NX=64 KARMAN_NY=256`，資料夾會以 `_64x256` 結尾。

常用覆寫：

```bash
KARMAN_NX=1024 KARMAN_NY=4096 ./build/fluid
KARMAN_RE=300 ./build/fluid
KARMAN_RE=240 ./build/fluid
KARMAN_T=16 ./build/fluid
KARMAN_T=40 ./build/fluid
KARMAN_MAX_CFL=0.20 ./build/fluid
KARMAN_DT=0.00075 KARMAN_T=16 ./build/fluid
KARMAN_WAKE_SEED=0 ./build/fluid
KARMAN_NX=64 KARMAN_NY=256 KARMAN_STEPS=400 KARMAN_OUT_DIR=/tmp/karman_smoke ./build/fluid
KARMAN_ITERS=48 ./build/fluid
KARMAN_OUT_DIR=outputs_full ./build/fluid
KARMAN_OMEGA_SCALE=0.18 ./build/fluid
```

效能註記： pressure projection 的 RHS mean correction 已在 GPU 上做 reduction，不再每步把 divergence buffer 複製回 CPU。這對 `512x2048` 以上解析度特別重要。

## 產生 GIF

先輸出 visual frames：

```bash
KARMAN_WRITE_FRAMES=1 ./build/fluid
```

轉 density GIF：

```bash
python3 tools/ppm_to_gif.py outputs/frames_density media/karman_density.gif \
  --pattern 'frame_*.ppm' --fps 20 --width 192
```

轉 vorticity GIF：

```bash
python3 tools/ppm_to_gif.py outputs/frames_vorticity media/karman_vorticity.gif \
  --pattern 'omega_*.ppm' --fps 20 --width 192
```

`outputs/` 是可重生產物，已被 `.gitignore` 忽略。`media/` 內的 PNG/GIF 是預先產生的展示結果，可以提交到 GitHub。

## Repository Layout

```text
.
├── CMakeLists.txt
├── build.sh
├── README.md
├── media/
├── src/
│   ├── fluid.cu
│   ├── fluid.h
│   └── main.cpp
└── tools/
    └── ppm_to_gif.py
```

## Notes

這個整理版只保留 CUDA headless Karman vortex 模擬。不包含 GUI、Web UI、LBM solver、Python reference 或舊 benchmark。


## Credits

本專案改寫自 [AndrewBlackwell/cuda-fluids](https://github.com/AndrewBlackwell/cuda-fluids)，原始 Stable Fluids CUDA 實作的著作權屬原作者所有。
