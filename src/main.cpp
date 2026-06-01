#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <ctime>
#include <vector>

#include "fluid.h"

struct KarmanSnapshot
{
    int step = 0;
    float time = 0.0f;
    std::vector<std::uint8_t> density;
    std::vector<std::uint8_t> vorticity;
};

static int envInt(const char *name, int fallback)
{
    const char *value = std::getenv(name);
    return value ? std::atoi(value) : fallback;
}

static float envFloat(const char *name, float fallback)
{
    const char *value = std::getenv(name);
    return value ? (float)std::atof(value) : fallback;
}

static bool envBool(const char *name, bool fallback)
{
    const char *value = std::getenv(name);
    return value ? std::atoi(value) != 0 : fallback;
}

static bool envPresent(const char *name)
{
    return std::getenv(name) != nullptr;
}

static std::string envString(const char *name, const std::string &fallback)
{
    const char *value = std::getenv(name);
    return value ? value : fallback;
}

static int fluidWidth(const FluidParams &p)
{
    return p.nx > 0 ? p.nx : p.N;
}

static int fluidHeight(const FluidParams &p)
{
    return p.ny > 0 ? p.ny : p.N;
}

static float domainWidth(const FluidParams &p)
{
    return p.domain_xmax - p.domain_xmin;
}

static float domainHeight(const FluidParams &p)
{
    return p.domain_ymax - p.domain_ymin;
}

static std::string resolutionTag(const FluidParams &p)
{
    return std::to_string(fluidWidth(p)) + "x" + std::to_string(fluidHeight(p));
}

static std::string runFolderName(const FluidParams &p)
{
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&t, &tm);

    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tm);
    return std::string(stamp) + "_" + resolutionTag(p);
}

static float reynoldsNumber(const FluidParams &p)
{
    float d = 2.0f * p.karman_radius;
    return p.visc > 0.0f ? p.karman_U * d / p.visc : 0.0f;
}

static float advectiveCfl(const FluidParams &p)
{
    float dx = domainWidth(p) / (float)std::max(1, fluidWidth(p));
    float dy = domainHeight(p) / (float)std::max(1, fluidHeight(p));
    float speed = std::max(std::abs(p.karman_U), 1.0e-6f);
    return p.dt * speed / std::max(std::min(dx, dy), 1.0e-6f);
}

static float cflLimitedDt(const FluidParams &p, float maxCfl)
{
    float dx = domainWidth(p) / (float)std::max(1, fluidWidth(p));
    float dy = domainHeight(p) / (float)std::max(1, fluidHeight(p));
    float speed = std::max(std::abs(p.karman_U), 1.0e-6f);
    return maxCfl * std::min(dx, dy) / speed;
}

static FluidParams makeKarmanParams()
{
    FluidParams p;
    p.N = 2048;
    p.nx = 512;
    p.ny = 2048;
    p.dt = 0.00625f;
    p.visc = 0.002f;
    p.diff = 0.0f;
    p.iters = 32;
    p.vel_decay = 1.0f;
    p.dye_decay = 1.0f;
    p.dye_amount = 0.0f;
    p.domain_xmin = -1.2f;
    p.domain_xmax = 1.2f;
    p.domain_ymin = -8.0f;
    p.domain_ymax = 1.2f;
    p.karman = true;
    p.karman_U = 1.5f;
    p.karman_cx = 0.0f;
    p.karman_cy = 0.2f;
    p.karman_radius = 0.2f;
    p.karman_perturb = 0.03f;
    p.karman_perturb_mode = 3;
    p.karman_drive = 0.0f;
    p.karman_wake_seed = 0.02f;
    p.karman_wake_seed_duration = 12.0f;
    p.karman_inlet_width = 0.35f;
    p.karman_splitter_strength = 0.0f;
    p.karman_vorticity_confinement = 0.0f;
    return p;
}

static void writePPM(const std::string &path,
                     const std::vector<std::uint8_t> &rgba,
                     int w, int h)
{
    std::ofstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("failed to open PPM output: " + path);
    f << "P6\n" << w << " " << h << "\n255\n";
    for (int y = 0; y < h; ++y)
    {
        for (int x = 0; x < w; ++x)
        {
            size_t i = ((size_t)y * w + x) * 4;
            f.put((char)rgba[i + 0]);
            f.put((char)rgba[i + 1]);
            f.put((char)rgba[i + 2]);
        }
    }
}

static void appendU32BE(std::vector<std::uint8_t> &out, std::uint32_t v)
{
    out.push_back((std::uint8_t)((v >> 24) & 0xff));
    out.push_back((std::uint8_t)((v >> 16) & 0xff));
    out.push_back((std::uint8_t)((v >> 8) & 0xff));
    out.push_back((std::uint8_t)(v & 0xff));
}

static std::uint32_t crc32Bytes(const std::uint8_t *data, size_t size)
{
    std::uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < size; ++i)
    {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return crc ^ 0xffffffffu;
}

static std::uint32_t adler32Bytes(const std::uint8_t *data, size_t size)
{
    std::uint32_t a = 1;
    std::uint32_t b = 0;
    for (size_t i = 0; i < size; ++i)
    {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

static void writePngChunk(std::ofstream &f, const char type[4], const std::vector<std::uint8_t> &data)
{
    std::vector<std::uint8_t> typeAndData;
    typeAndData.reserve(4 + data.size());
    for (int i = 0; i < 4; ++i)
        typeAndData.push_back((std::uint8_t)type[i]);
    typeAndData.insert(typeAndData.end(), data.begin(), data.end());

    std::vector<std::uint8_t> len;
    appendU32BE(len, (std::uint32_t)data.size());
    f.write((const char *)len.data(), (std::streamsize)len.size());
    f.write(type, 4);
    if (!data.empty())
        f.write((const char *)data.data(), (std::streamsize)data.size());

    std::vector<std::uint8_t> crc;
    appendU32BE(crc, crc32Bytes(typeAndData.data(), typeAndData.size()));
    f.write((const char *)crc.data(), (std::streamsize)crc.size());
}

static void writePNG(const std::string &path,
                     const std::vector<std::uint8_t> &rgba,
                     int w, int h)
{
    std::vector<std::uint8_t> raw;
    raw.reserve((size_t)h * ((size_t)w * 4 + 1));
    for (int y = 0; y < h; ++y)
    {
        raw.push_back(0);
        size_t offset = (size_t)y * (size_t)w * 4;
        raw.insert(raw.end(), rgba.begin() + (std::ptrdiff_t)offset,
                   rgba.begin() + (std::ptrdiff_t)(offset + (size_t)w * 4));
    }

    std::vector<std::uint8_t> zlib;
    zlib.push_back(0x78);
    zlib.push_back(0x01);
    size_t pos = 0;
    while (pos < raw.size())
    {
        std::uint16_t block = (std::uint16_t)std::min<size_t>(65535, raw.size() - pos);
        bool final = pos + block == raw.size();
        zlib.push_back(final ? 1 : 0);
        zlib.push_back((std::uint8_t)(block & 0xff));
        zlib.push_back((std::uint8_t)((block >> 8) & 0xff));
        std::uint16_t nlen = (std::uint16_t)~block;
        zlib.push_back((std::uint8_t)(nlen & 0xff));
        zlib.push_back((std::uint8_t)((nlen >> 8) & 0xff));
        zlib.insert(zlib.end(), raw.begin() + (std::ptrdiff_t)pos,
                    raw.begin() + (std::ptrdiff_t)(pos + block));
        pos += block;
    }
    appendU32BE(zlib, adler32Bytes(raw.data(), raw.size()));

    std::ofstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("failed to open PNG output: " + path);
    const std::uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    f.write((const char *)sig, 8);

    std::vector<std::uint8_t> ihdr;
    appendU32BE(ihdr, (std::uint32_t)w);
    appendU32BE(ihdr, (std::uint32_t)h);
    ihdr.push_back(8);
    ihdr.push_back(6);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    writePngChunk(f, "IHDR", ihdr);
    writePngChunk(f, "IDAT", zlib);
    writePngChunk(f, "IEND", {});
}

static void putPixel(std::vector<std::uint8_t> &img, int w, int h,
                     int x, int y,
                     std::uint8_t r, std::uint8_t g, std::uint8_t b,
                     std::uint8_t a = 255)
{
    if (x < 0 || x >= w || y < 0 || y >= h)
        return;
    size_t idx = ((size_t)y * w + x) * 4;
    img[idx + 0] = r;
    img[idx + 1] = g;
    img[idx + 2] = b;
    img[idx + 3] = a;
}

static void drawLine(std::vector<std::uint8_t> &img, int w, int h,
                     int x0, int y0, int x1, int y1,
                     std::uint8_t r, std::uint8_t g, std::uint8_t b,
                     int thickness = 1)
{
    int dx = std::abs(x1 - x0);
    int sx = x0 < x1 ? 1 : -1;
    int dy = -std::abs(y1 - y0);
    int sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    for (;;)
    {
        for (int oy = -thickness / 2; oy <= thickness / 2; ++oy)
            for (int ox = -thickness / 2; ox <= thickness / 2; ++ox)
                putPixel(img, w, h, x0 + ox, y0 + oy, r, g, b);
        if (x0 == x1 && y0 == y1)
            break;
        int e2 = 2 * err;
        if (e2 >= dy)
        {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx)
        {
            err += dx;
            y0 += sy;
        }
    }
}

static void drawRect(std::vector<std::uint8_t> &img, int w, int h,
                     int x, int y, int rw, int rh,
                     std::uint8_t r, std::uint8_t g, std::uint8_t b,
                     int thickness = 1)
{
    drawLine(img, w, h, x, y, x + rw - 1, y, r, g, b, thickness);
    drawLine(img, w, h, x, y + rh - 1, x + rw - 1, y + rh - 1, r, g, b, thickness);
    drawLine(img, w, h, x, y, x, y + rh - 1, r, g, b, thickness);
    drawLine(img, w, h, x + rw - 1, y, x + rw - 1, y + rh - 1, r, g, b, thickness);
}

static void drawCylinderOverlay(std::vector<std::uint8_t> &img, int w, int h,
                                int ox, int oy, int panelW, int panelH,
                                const FluidParams &p)
{
    float lx = domainWidth(p);
    float ly = domainHeight(p);
    int cx = ox + (int)std::round((p.karman_cx - p.domain_xmin) / lx * (float)(panelW - 1));
    int cy = oy + (int)std::round((p.domain_ymax - p.karman_cy) / ly * (float)(panelH - 1));
    int rx = std::max(1, (int)std::round(p.karman_radius / lx * (float)panelW));
    int ry = std::max(1, (int)std::round(p.karman_radius / ly * (float)panelH));

    for (int y = cy - ry - 2; y <= cy + ry + 2; ++y)
    {
        for (int x = cx - rx - 2; x <= cx + rx + 2; ++x)
        {
            float qx = (float)(x - cx) / (float)rx;
            float qy = (float)(y - cy) / (float)ry;
            float q = qx * qx + qy * qy;
            if (q <= 1.0f)
                putPixel(img, w, h, x, y, 0, 0, 0);
            else if (q <= 1.22f)
                putPixel(img, w, h, x, y, 235, 235, 235);
        }
    }
}

static void renderSnapshotPanel(const std::vector<std::uint8_t> &src,
                                int srcW, int srcH,
                                const FluidParams &p,
                                std::vector<std::uint8_t> &dst,
                                int dstW, int dstH,
                                int ox, int oy,
                                int panelW, int panelH)
{
    for (int y = 0; y < panelH; ++y)
    {
        int srcY = srcH - 1 - (int)((long long)y * srcH / panelH);
        for (int x = 0; x < panelW; ++x)
        {
            int srcX = (int)((long long)x * srcW / panelW);
            size_t srcIdx = ((size_t)srcY * srcW + srcX) * 4;
            size_t dstIdx = ((size_t)(oy + y) * dstW + (ox + x)) * 4;
            dst[dstIdx + 0] = src[srcIdx + 0];
            dst[dstIdx + 1] = src[srcIdx + 1];
            dst[dstIdx + 2] = src[srcIdx + 2];
            dst[dstIdx + 3] = 255;
        }
    }

    drawRect(dst, dstW, dstH, ox, oy, panelW, panelH, 235, 235, 235, 2);
    drawLine(dst, dstW, dstH, ox, oy, ox + panelW - 1, oy, 36, 220, 92, 4);
    drawCylinderOverlay(dst, dstW, dstH, ox, oy, panelW, panelH, p);
}


static std::vector<std::uint8_t> makeVortexStreetRGBA(const KarmanSnapshot &snap)
{
    std::vector<std::uint8_t> out(snap.density.size(), 255);
    size_t pixels = snap.density.size() / 4;
    for (size_t p = 0; p < pixels; ++p)
    {
        size_t i = p * 4;
        float dye = (float)snap.density[i] / 255.0f;
        float vr = (float)snap.vorticity[i + 0] / 255.0f;
        float vg = (float)snap.vorticity[i + 1] / 255.0f;
        float vb = (float)snap.vorticity[i + 2] / 255.0f;

        float pos = std::max(0.0f, vr - std::max(vg, vb));
        float neg = std::max(0.0f, vb - std::max(vr, vg));
        float mag = std::max(pos, neg);

        float base = 0.04f + 0.34f * std::pow(std::max(dye, 0.0f), 0.75f);
        float r = base;
        float g = base;
        float b = base;

        if (mag > 0.015f)
        {
            float a = std::pow(std::min(1.0f, (mag - 0.015f) / 0.62f), 0.65f);
            float tr = pos >= neg ? 1.0f : 0.04f;
            float tg = pos >= neg ? 0.18f : 0.42f;
            float tb = pos >= neg ? 0.04f : 1.0f;
            r = (1.0f - a) * r + a * tr;
            g = (1.0f - a) * g + a * tg;
            b = (1.0f - a) * b + a * tb;
        }

        out[i + 0] = (std::uint8_t)std::round(std::min(1.0f, std::max(0.0f, r)) * 255.0f);
        out[i + 1] = (std::uint8_t)std::round(std::min(1.0f, std::max(0.0f, g)) * 255.0f);
        out[i + 2] = (std::uint8_t)std::round(std::min(1.0f, std::max(0.0f, b)) * 255.0f);
        out[i + 3] = 255;
    }
    return out;
}

static std::vector<std::uint8_t> composeVortexStreetSnapshots(const std::vector<KarmanSnapshot> &snaps,
                                                              const FluidParams &p,
                                                              int cols,
                                                              int panelH,
                                                              int gutter,
                                                              int &outW,
                                                              int &outH)
{
    cols = std::max(1, std::min(cols, (int)snaps.size()));
    int panelW = std::max(1, (int)std::round((double)panelH * (double)domainWidth(p) / (double)domainHeight(p)));
    int rows = (int)((snaps.size() + (size_t)cols - 1) / (size_t)cols);
    outW = cols * panelW + (cols + 1) * gutter;
    outH = rows * panelH + (rows + 1) * gutter;
    std::vector<std::uint8_t> out((size_t)outW * outH * 4, 255);

    for (size_t n = 0; n < snaps.size(); ++n)
    {
        int col = (int)n % cols;
        int row = (int)n / cols;
        int x = gutter + col * (panelW + gutter);
        int y = gutter + row * (panelH + gutter);
        std::vector<std::uint8_t> src = makeVortexStreetRGBA(snaps[n]);
        renderSnapshotPanel(src, fluidWidth(p), fluidHeight(p), p, out, outW, outH, x, y, panelW, panelH);
    }
    return out;
}

static std::vector<std::uint8_t> composeSnapshots(const std::vector<KarmanSnapshot> &snaps,
                                                  const FluidParams &p,
                                                  bool vorticity,
                                                  int cols,
                                                  int panelH,
                                                  int gutter,
                                                  int &outW,
                                                  int &outH)
{
    cols = std::max(1, std::min(cols, (int)snaps.size()));
    int panelW = std::max(1, (int)std::round((double)panelH * (double)domainWidth(p) / (double)domainHeight(p)));
    int rows = (int)((snaps.size() + (size_t)cols - 1) / (size_t)cols);
    outW = cols * panelW + (cols + 1) * gutter;
    outH = rows * panelH + (rows + 1) * gutter;
    std::vector<std::uint8_t> out((size_t)outW * outH * 4, 255);

    for (size_t n = 0; n < snaps.size(); ++n)
    {
        int col = (int)n % cols;
        int row = (int)n / cols;
        int x = gutter + col * (panelW + gutter);
        int y = gutter + row * (panelH + gutter);
        const auto &src = vorticity ? snaps[n].vorticity : snaps[n].density;
        renderSnapshotPanel(src, fluidWidth(p), fluidHeight(p), p, out, outW, outH, x, y, panelW, panelH);
    }
    return out;
}

static void writeKarmanPNGs(const std::vector<KarmanSnapshot> &snapshots,
                            const FluidParams &p,
                            const std::filesystem::path &outDir,
                            int panelH)
{
    if (snapshots.empty())
        return;
    std::filesystem::create_directories(outDir);
    int gutter = 12;
    std::vector<KarmanSnapshot> endpoints;
    endpoints.push_back(snapshots.front());
    endpoints.push_back(snapshots.back());

    int w = 0;
    int h = 0;
    auto densityPair = composeSnapshots(endpoints, p, false, 2, panelH, gutter, w, h);
    writePNG((outDir / "karman_density.png").string(), densityPair, w, h);

    auto vorticityPair = composeSnapshots(endpoints, p, true, 2, panelH, gutter, w, h);
    writePNG((outDir / "karman_vorticity.png").string(), vorticityPair, w, h);

    auto vortexPair = composeVortexStreetSnapshots(endpoints, p, 2, panelH, gutter, w, h);
    writePNG((outDir / "karman_vortex_street.png").string(), vortexPair, w, h);

    auto densityGrid = composeSnapshots(snapshots, p, false, 3, panelH, gutter, w, h);
    writePNG((outDir / "karman_density_snapshots.png").string(), densityGrid, w, h);

    auto vorticityGrid = composeSnapshots(snapshots, p, true, 3, panelH, gutter, w, h);
    writePNG((outDir / "karman_vorticity_snapshots.png").string(), vorticityGrid, w, h);

    auto vortexGrid = composeVortexStreetSnapshots(snapshots, p, 3, panelH, gutter, w, h);
    writePNG((outDir / "karman_vortex_street_snapshots.png").string(), vortexGrid, w, h);
}

static std::vector<int> snapshotStepsForRun(int totalSteps, float dt)
{
    std::vector<int> steps;
    int interval = std::max(1, (int)std::round(8.0f / dt));
    for (int s = 0; s <= totalSteps; s += interval)
        steps.push_back(s);
    if (steps.empty() || steps.back() != totalSteps)
        steps.push_back(totalSteps);
    return steps;
}

static int runKarman()
{
    FluidParams p = makeKarmanParams();
    p.nx = std::max(1, envInt("KARMAN_NX", p.nx));
    p.ny = std::max(1, envInt("KARMAN_NY", p.ny));
    p.N = p.ny;
    p.karman_U = envFloat("KARMAN_U", p.karman_U);
    p.visc = envFloat("KARMAN_NU", p.visc);
    float targetRe = envFloat("KARMAN_RE", 0.0f);
    if (targetRe > 0.0f)
        p.visc = p.karman_U * 2.0f * p.karman_radius / targetRe;
    p.dt = envFloat("KARMAN_DT", p.dt);
    p.karman_perturb = envFloat("KARMAN_PERTURB", p.karman_perturb);
    p.karman_wake_seed = envFloat("KARMAN_WAKE_SEED", p.karman_wake_seed);
    p.karman_wake_seed_duration = envFloat("KARMAN_WAKE_SEED_DURATION", p.karman_wake_seed_duration);
    p.karman_vorticity_confinement = envFloat("KARMAN_VORTICITY_CONFINEMENT", p.karman_vorticity_confinement);
    p.iters = std::max(1, envInt("KARMAN_ITERS", p.iters));
    float maxCfl = envFloat("KARMAN_MAX_CFL", 0.28f);
    if (!envPresent("KARMAN_DT") && maxCfl > 0.0f)
        p.dt = std::min(p.dt, cflLimitedDt(p, maxCfl));
    float targetTime = envFloat("KARMAN_T", 24.0f);
    int totalSteps = envPresent("KARMAN_STEPS")
                         ? std::max(0, envInt("KARMAN_STEPS", 6400))
                         : std::max(0, (int)std::ceil(targetTime / std::max(p.dt, 1.0e-9f)));
    std::filesystem::path outRoot = envString("KARMAN_OUT_DIR", "outputs");
    std::filesystem::path outDir = outRoot / runFolderName(p);
    bool writeFrames = envBool("KARMAN_WRITE_FRAMES", false);
    float frameDt = envFloat("KARMAN_FRAME_DT", 0.05f);
    float omegaScale = envFloat("KARMAN_OMEGA_SCALE", 0.18f);
    int panelH = std::max(256, envInt("KARMAN_PANEL_HEIGHT", 920));
    int stepsPerFrame = std::max(1, (int)std::round(frameDt / p.dt));

    std::fprintf(stderr,
                 "[karman] grid=%dx%d, domain=[%.2f, %.2f] x [%.2f, %.2f]\n",
                 fluidWidth(p), fluidHeight(p),
                 p.domain_xmin, p.domain_xmax, p.domain_ymin, p.domain_ymax);
    std::fprintf(stderr,
                 "[karman] steps=%d, dt=%.6f, T=%.3f, frame_dt=%.3f, CFL=%.3f, Re=%.1f, U=%.3f, nu=%.6f, r=%.3f, iters=%d\n",
                 totalSteps, p.dt, totalSteps * p.dt, stepsPerFrame * p.dt,
                 advectiveCfl(p), reynoldsNumber(p), p.karman_U, p.visc, p.karman_radius, p.iters);
    std::fprintf(stderr,
                 "[karman] perturb=%.4f, wake_seed=%.4f, wake_seed_duration=%.3f, vorticity_confinement=%.3f\n",
                 p.karman_perturb, p.karman_wake_seed, p.karman_wake_seed_duration,
                 p.karman_vorticity_confinement);

    std::filesystem::create_directories(outDir);
    std::filesystem::path densityFrameDir = outDir / "frames_density";
    std::filesystem::path vorticityFrameDir = outDir / "frames_vorticity";
    if (writeFrames)
    {
        std::filesystem::create_directories(densityFrameDir);
        std::filesystem::create_directories(vorticityFrameDir);
    }

    Fluid2D sim(fluidWidth(p), fluidHeight(p));
    sim.initializeScene(p);

    std::vector<KarmanSnapshot> snapshots;
    std::vector<int> snapshotSteps = snapshotStepsForRun(totalSteps, p.dt);
    size_t nextSnapshot = 0;
    std::vector<std::uint8_t> density;
    std::vector<std::uint8_t> vorticity;

    auto captureSnapshot = [&](int step) {
        KarmanSnapshot snap;
        snap.step = step;
        snap.time = step * p.dt;
        sim.toRGBA(snap.density, 3.0f, 1.0f);
        sim.toOmegaRGBA(snap.vorticity, omegaScale, domainWidth(p), domainHeight(p));
        snapshots.push_back(std::move(snap));
    };

    auto dumpFrame = [&](int visualFrame) {
        if (!writeFrames)
            return;
        char name[256];
        sim.toRGBA(density, 3.0f, 1.0f);
        std::snprintf(name, sizeof(name), "frame_%06d.ppm", visualFrame);
        writePPM((densityFrameDir / name).string(), density, fluidWidth(p), fluidHeight(p));

        sim.toOmegaRGBA(vorticity, omegaScale, domainWidth(p), domainHeight(p));
        std::snprintf(name, sizeof(name), "omega_%06d.ppm", visualFrame);
        writePPM((vorticityFrameDir / name).string(), vorticity, fluidWidth(p), fluidHeight(p));
    };

    captureSnapshot(0);
    nextSnapshot = 1;
    dumpFrame(0);
    int visualFrame = 0;

    auto start = std::chrono::high_resolution_clock::now();
    for (int step = 1; step <= totalSteps; ++step)
    {
        sim.step(p);

        if (step % stepsPerFrame == 0)
        {
            ++visualFrame;
            dumpFrame(visualFrame);
        }

        if (nextSnapshot < snapshotSteps.size() && step == snapshotSteps[nextSnapshot])
        {
            captureSnapshot(step);
            ++nextSnapshot;
        }
    }
    sim.synchronize();

    writeKarmanPNGs(snapshots, p, outDir, panelH);

    auto end = std::chrono::high_resolution_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();
    std::fprintf(stderr,
                 "[karman] completed %.2fs, sim steps/s %.2f, snapshots=%zu, out=%s\n",
                 seconds, totalSteps / std::max(seconds, 1.0e-9),
                 snapshots.size(), outDir.string().c_str());
    return 0;
}

int main()
{
    try
    {
        return runKarman();
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
