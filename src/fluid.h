#pragma once

#include <vector>
#include <cstdint>

struct FluidParams
{
    int N = 2048;  // fallback height for older constructor paths
    int nx = 512;  // 0 => use N
    int ny = 2048; // 0 => use N
    float dt = 0.00625f;
    float visc = 0.002f; // physical viscosity, Re = U * D / nu = 300
    float diff = 0.0f;  // dye diffusion (often 0 for crisp filaments)
    int iters = 32;     // solver iterations (diffusion + pressure)
    float vel_decay = 1.0f;
    float dye_decay = 1.0f;
    float splat_radius = 8.0f; // measured in cells
    float force = 1500.0f;     // velocity injection scale
    float dye_amount = 70.0f;  // dye injection scale

    float domain_xmin = -1.2f;
    float domain_xmax = 1.2f;
    float domain_ymin = -8.0f;
    float domain_ymax = 1.2f;

    // Karman scene support for Stable Fluids. The cylinder is still a
    // hard-mask approximation, not a wall-resolved CFD boundary.
    bool karman = true;
    float karman_U = 1.5f;
    float karman_cx = 0.0f;
    float karman_cy = 0.2f;
    float karman_radius = 0.2f;
    float karman_perturb = 0.03f;
    int karman_perturb_mode = 3;
    float karman_drive = 0.0f;
    float karman_wake_seed = 0.0f;
    float karman_wake_seed_duration = 12.0f;
    float karman_inlet_width = 0.35f; // physical dye half-width around cylinder center x
    float karman_splitter_strength = 0.0f;
    float karman_vorticity_confinement = 0.0f;
};

class Fluid2D
{
public:
    explicit Fluid2D(int N);
    Fluid2D(int nx, int ny);
    ~Fluid2D();

    int N() const { return mNy; }
    int width() const { return mNx; }
    int height() const { return mNy; }

    void addSplat(float x, float y, float dx, float dy,
                  float r, float g, float b,
                  const FluidParams &p);

    void step(const FluidParams &p);
    void initializeScene(const FluidParams &p);

    void toRGBA(std::vector<std::uint8_t> &outRGBA,
                float gain = 1.2f, float gamma = 2.2f) const;

    void toOmega(std::vector<float> &outOmega,
                 float lx = 1.0f, float ly = 1.0f) const;
    void toOmegaRGBA(std::vector<std::uint8_t> &outRGBA,
                     float scale = 0.05f,
                     float lx = 1.0f, float ly = 1.0f) const;

    void synchronize() const;

    void clear();

private:
    int mNx;
    int mNy;
    int mPitch;
    int mSize; // (nx+2)*(ny+2) including boundary padding
    int mFrame;

    // device memory pointers
    float *d_u, *d_v, *d_u0, *d_v0;
    float *d_rD, *d_gD, *d_bD, *d_r0, *d_g0, *d_b0;
    // Persistent device buffer for RGBA output (avoid repeated alloc/free)
    mutable uint8_t *d_rgba;
    mutable size_t d_rgba_size;
    mutable float *d_omega;
    mutable size_t d_omega_size;
    float *d_reduce_a;
    float *d_reduce_b;
    size_t d_reduce_size;

    // pinned host memory for faster transfers
    mutable uint8_t *h_rgba_pinned;
    mutable size_t h_rgba_pinned_size;
    mutable float *h_omega_pinned;
    mutable size_t h_omega_pinned_size;
    // stable fluids core
    void add_source(float *x, const float *s, float dt);
    void set_bnd(int b, float *x);
    void lin_solve(int b, float *x, const float *x0, float a, float c, int iters);
    void diffuse(int b, float *x, const float *x0, float diff, float dt, int iters, float lx, float ly);
    void advect(int b, float *d, const float *d0, const float *u, const float *v, float dt, float lx, float ly);
    void project(float *u, float *v, float *p, float *div, int iters, float lx, float ly, float dt);

    // velocity and density step functions
    void vel_step(float visc, float dt, int iters, float lx, float ly);
    void dens_step(float *x, float *x0, float diff, float dt, int iters, float lx, float ly);
};
