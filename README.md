# CUDA Karman Vortex Simulator

這是一個最小化的 CUDA headless 2D Karman vortex street 模擬程式。預設場景是上往下流過圓柱的 incompressible Stable Fluids 近似，用來產生 Re=300 的 density / vorticity snapshots。

## 預設場景

- Domain: `x ∈ [-1.2, 1.2]`, `y ∈ [-8.0, 1.2]`
- Grid: `nx = 64`, `ny = 256`, cell-centered
- Time: `dt = 0.00625`, `steps = 6400`, `T = 40.0`
- Inflow: top full-width `u = 0`, `v = -1.5`
- Outflow: bottom zero-gradient
- Side walls: slip wall
- Cylinder: center `(0.0, 0.2)`, radius `0.2`, no-slip mask
- Viscosity: `nu = 0.002`
- Reynolds number: `Re = U * D / nu = 1.5 * 0.4 / 0.002 = 300`
- Dye source: top two rows, `|x| <= 0.35`

## 預覽

![Density snapshots](media/karman_density_snapshots.png)

![Vorticity snapshots](media/karman_vorticity_snapshots.png)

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

直接跑完整 T=40 模擬：

```bash
./build/fluid
```

預設輸出到 `outputs/`：

- `outputs/karman_density.png`
- `outputs/karman_density_snapshots.png`
- `outputs/karman_vorticity.png`
- `outputs/karman_vorticity_snapshots.png`

常用覆寫：

```bash
KARMAN_STEPS=400 KARMAN_OUT_DIR=/tmp/karman_smoke ./build/fluid
KARMAN_OUT_DIR=outputs_full ./build/fluid
KARMAN_OMEGA_SCALE=0.18 ./build/fluid
```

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
