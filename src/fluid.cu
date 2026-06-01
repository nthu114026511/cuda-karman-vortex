#include "fluid.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <cstdlib>

#ifndef CUDA_FLUIDS_ENABLE_PROFILING
#define CUDA_FLUIDS_ENABLE_PROFILING 0
#endif

#if CUDA_FLUIDS_ENABLE_PROFILING
#define PROFILE_KERNELS
#endif

#define CUDA_CHECK(call)                                                     \
    do                                                                       \
    {                                                                        \
        cudaError_t err = call;                                              \
        if (err != cudaSuccess)                                              \
        {                                                                    \
            fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err));                                \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

#ifdef PROFILE_KERNELS
#include <fstream>
#include <string>
static cudaEvent_t prof_start, prof_stop;
static bool prof_initialized = false;
static FILE *prof_file = nullptr;
static int prof_frame_count = 0;

void init_profiling()
{
    if (!prof_initialized)
    {
        cudaEventCreate(&prof_start);
        cudaEventCreate(&prof_stop);
        prof_file = fopen("kernel_profile.csv", "w");
        fprintf(prof_file, "frame,kernel,time_ms\n");
        prof_initialized = true;
    }
}

void cleanup_profiling()
{
    if (prof_initialized)
    {
        if (prof_file)
            fclose(prof_file);
        cudaEventDestroy(prof_start);
        cudaEventDestroy(prof_stop);
    }
}

#define PROFILE_KERNEL(kernel_name, kernel_call)                                   \
    do                                                                             \
    {                                                                              \
        cudaEventRecord(prof_start);                                               \
        kernel_call;                                                               \
        cudaEventRecord(prof_stop);                                                \
        cudaEventSynchronize(prof_stop);                                           \
        float ms = 0;                                                              \
        cudaEventElapsedTime(&ms, prof_start, prof_stop);                          \
        if (prof_file)                                                             \
            fprintf(prof_file, "%d,%s,%.6f\n", prof_frame_count, kernel_name, ms); \
    } while (0)
#else
#define PROFILE_KERNEL(kernel_name, kernel_call) kernel_call
void init_profiling() {}
void cleanup_profiling() {}
#endif

#define BLOCK_SIZE 16
#define REDUCE_BLOCK_SIZE 256

__device__ inline int IX(int i, int j, int pitch)
{
    return i + pitch * j;
}

__device__ inline float clampf(float x, float a, float b)
{
    return x < a ? a : (x > b ? b : x);
}

/**
 * @brief kernel to add source field scaled by dt
 */
__global__ void add_source_kernel(float *x, const float *s, float dt, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        x[idx] += dt * s[idx];
    }
}

/**
 * @brief kernel to set boundary conditions
 */
__global__ void set_bnd_kernel(int b, float *x, int nx, int ny, int pitch)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (k <= ny)
    {
        x[IX(0, k, pitch)] = (b == 1) ? -x[IX(1, k, pitch)] : x[IX(1, k, pitch)];
        x[IX(nx + 1, k, pitch)] = (b == 1) ? -x[IX(nx, k, pitch)] : x[IX(nx, k, pitch)];
    }
    if (k <= nx)
    {
        x[IX(k, 0, pitch)] = (b == 2) ? -x[IX(k, 1, pitch)] : x[IX(k, 1, pitch)];
        x[IX(k, ny + 1, pitch)] = (b == 2) ? -x[IX(k, ny, pitch)] : x[IX(k, ny, pitch)];
    }

    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        float sx = (b == 1) ? -1.0f : 1.0f;
        float sy = (b == 2) ? -1.0f : 1.0f;
        float cornerScale = 0.5f * (sx + sy);
        x[IX(0, 0, pitch)] = cornerScale * x[IX(1, 1, pitch)];
        x[IX(0, ny + 1, pitch)] = cornerScale * x[IX(1, ny, pitch)];
        x[IX(nx + 1, 0, pitch)] = cornerScale * x[IX(nx, 1, pitch)];
        x[IX(nx + 1, ny + 1, pitch)] = cornerScale * x[IX(nx, ny, pitch)];
    }
}

/**
 * @brief kernel for Gauss-Seidel iteration
 */
__global__ void lin_solve_kernel(int b, float *x, const float *x0,
                                 float a, float invC, int nx, int ny, int pitch, int parity)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i <= nx && j <= ny)
    {
        if ((i + j) % 2 == parity)
        {
            int idx = IX(i, j, pitch);
            x[idx] = (x0[idx] + a * (x[IX(i - 1, j, pitch)] + x[IX(i + 1, j, pitch)] +
                                     x[IX(i, j - 1, pitch)] + x[IX(i, j + 1, pitch)])) *
                     invC;
        }
    }
}

/**
 * @brief kernel for advection using semi-Lagrangian method
 */
__device__ inline float sample_zero_bc(const float *field, int i, int j, int nx, int ny, int pitch)
{
    if (i < 1 || i > nx || j < 1 || j > ny)
        return 0.0f;
    return field[IX(i, j, pitch)];
}

__global__ void advect_kernel(int b, float *d, const float *d0,
                              const float *u, const float *v,
                              float dtX, float dtY, int nx, int ny, int pitch)
{
    (void)b;
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i <= nx && j <= ny)
    {
        float x = i - dtX * u[IX(i, j, pitch)];
        float y = j - dtY * v[IX(i, j, pitch)];

        int i0 = (int)floorf(x);
        int i1 = i0 + 1;
        int j0 = (int)floorf(y);
        int j1 = j0 + 1;

        float s1 = x - (float)i0, s0 = 1.0f - s1;
        float t1 = y - (float)j0, t0 = 1.0f - t1;

        float v00 = sample_zero_bc(d0, i0, j0, nx, ny, pitch);
        float v01 = sample_zero_bc(d0, i0, j1, nx, ny, pitch);
        float v10 = sample_zero_bc(d0, i1, j0, nx, ny, pitch);
        float v11 = sample_zero_bc(d0, i1, j1, nx, ny, pitch);
        d[IX(i, j, pitch)] = s0 * (t0 * v00 + t1 * v01) +
                             s1 * (t0 * v10 + t1 * v11);
    }
}

/**
 * @brief kernel to compute divergence for projection
 */
__global__ void project_divergence_kernel(float *rhs, float *p,
                                          const float *u, const float *v,
                                          int nx, int ny, int pitch,
                                          float invDx, float invDy, float invDt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i <= nx && j <= ny)
    {
        float du = sample_zero_bc(u, i + 1, j, nx, ny, pitch) - sample_zero_bc(u, i - 1, j, nx, ny, pitch);
        float dv = sample_zero_bc(v, i, j + 1, nx, ny, pitch) - sample_zero_bc(v, i, j - 1, nx, ny, pitch);
        float div = 0.5f * (du * invDx + dv * invDy);
        rhs[IX(i, j, pitch)] = -div * invDt;
        p[IX(i, j, pitch)] = 0.0f;
    }
}

__global__ void reduce_interior_sum_kernel(const float *x, float *partial,
                                           int nx, int ny, int pitch, int totalCells)
{
    __shared__ float local[REDUCE_BLOCK_SIZE];
    int tid = threadIdx.x;
    int cell = blockIdx.x * blockDim.x + tid;
    float sum = 0.0f;

    if (cell < totalCells)
    {
        int i = cell % nx + 1;
        int j = cell / nx + 1;
        if (j <= ny)
            sum = x[IX(i, j, pitch)];
    }

    local[tid] = sum;
    __syncthreads();

    for (int offset = REDUCE_BLOCK_SIZE / 2; offset > 0; offset >>= 1)
    {
        if (tid < offset)
            local[tid] += local[tid + offset];
        __syncthreads();
    }

    if (tid == 0)
        partial[blockIdx.x] = local[0];
}

__global__ void reduce_array_sum_kernel(const float *x, float *partial, int count)
{
    __shared__ float local[REDUCE_BLOCK_SIZE];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    local[tid] = idx < count ? x[idx] : 0.0f;
    __syncthreads();

    for (int offset = REDUCE_BLOCK_SIZE / 2; offset > 0; offset >>= 1)
    {
        if (tid < offset)
            local[tid] += local[tid + offset];
        __syncthreads();
    }

    if (tid == 0)
        partial[blockIdx.x] = local[0];
}

__global__ void subtract_interior_mean_kernel(float *x, const float *sum, float invCount,
                                             int nx, int ny, int pitch)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i <= nx && j <= ny)
        x[IX(i, j, pitch)] -= sum[0] * invCount;
}

__global__ void poisson_neumann_kernel(float *p, const float *rhs,
                                       float invDx2, float invDy2, float invDiag,
                                       int nx, int ny, int pitch, int parity)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i <= nx && j <= ny && ((i + j) & 1) == parity)
    {
        p[IX(i, j, pitch)] = (rhs[IX(i, j, pitch)] +
                              invDx2 * (p[IX(i - 1, j, pitch)] + p[IX(i + 1, j, pitch)]) +
                              invDy2 * (p[IX(i, j - 1, pitch)] + p[IX(i, j + 1, pitch)])) * invDiag;
    }
}

/**
 * @brief kernel to subtract pressure gradient
 */
__global__ void project_gradient_kernel(float *u, float *v, const float *p,
                                        int nx, int ny, int pitch,
                                        float invDx, float invDy, float dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i <= nx && j <= ny)
    {
        float dpdx = sample_zero_bc(p, i + 1, j, nx, ny, pitch) - sample_zero_bc(p, i - 1, j, nx, ny, pitch);
        float dpdy = sample_zero_bc(p, i, j + 1, nx, ny, pitch) - sample_zero_bc(p, i, j - 1, nx, ny, pitch);
        u[IX(i, j, pitch)] -= dt * 0.5f * invDx * dpdx;
        v[IX(i, j, pitch)] -= dt * 0.5f * invDy * dpdy;
    }
}

/**
 * @brief kernel to apply decay/dissipation
 */
__global__ void apply_decay_kernel(float *u, float *v,
                                   float *rD, float *gD, float *bD,
                                   float vel_decay, float dye_decay, int nx, int ny, int pitch)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i <= nx && j <= ny)
    {
        int idx = IX(i, j, pitch);
        u[idx] *= vel_decay;
        v[idx] *= vel_decay;
        rD[idx] *= dye_decay;
        gD[idx] *= dye_decay;
        bD[idx] *= dye_decay;
    }
}

/**
 * @brief kernel to clear source fields
 */
__global__ void clear_sources_kernel(float *u0, float *v0,
                                     float *r0, float *g0, float *b0, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        u0[idx] = 0.0f;
        v0[idx] = 0.0f;
        r0[idx] = 0.0f;
        g0[idx] = 0.0f;
        b0[idx] = 0.0f;
    }
}

/**
 * @brief kernel to add Gaussian splat
 */
__global__ void add_splat_kernel(float *u0, float *v0,
                                 float *r0, float *g0, float *b0,
                                 int cx, int cy, float rad, int rInt,
                                 float fx, float fy,
                                 float r, float g, float b,
                                 float dye_amount, int nx, int ny, int pitch)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + cx - rInt;
    int j = blockIdx.y * blockDim.y + threadIdx.y + cy - rInt;

    if (i >= 1 && i <= nx && j >= 1 && j <= ny)
    {
        float dx = (float)(i - cx);
        float dy = (float)(j - cy);
        float d2 = dx * dx + dy * dy;

        if (d2 <= (rInt * rInt))
        {
            float w = expf(-d2 / (2.0f * rad * rad));

            int idx = IX(i, j, pitch);
            atomicAdd(&u0[idx], fx * w);
            atomicAdd(&v0[idx], fy * w);

            float add = dye_amount * w;
            atomicAdd(&r0[idx], add * r);
            atomicAdd(&g0[idx], add * g);
            atomicAdd(&b0[idx], add * b);
        }
    }
}

__device__ inline float phys_x(int i, int nx, float xmin, float xmax)
{
    return xmin + ((float)i - 0.5f) * (xmax - xmin) / (float)nx;
}

__device__ inline float phys_y(int j, int ny, float ymin, float ymax)
{
    return ymin + ((float)j - 0.5f) * (ymax - ymin) / (float)ny;
}

__global__ void karman_density_bc_kernel(float *rD, float *gD, float *bD,
                                         int nx, int ny, int pitch,
                                         float xmin, float xmax,
                                         float ymin, float ymax,
                                         float cx, float cy, float radius,
                                         float dyeHalfWidth)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i > nx || j > ny)
        return;

    float dy = (ymax - ymin) / (float)ny;
    float x = phys_x(i, nx, xmin, xmax);
    float y = phys_y(j, ny, ymin, ymax);
    int idx = IX(i, j, pitch);

    if (y > ymax - 2.0f * dy && fabsf(x - cx) <= dyeHalfWidth)
    {
        rD[idx] = 1.0f;
        gD[idx] = 1.0f;
        bD[idx] = 1.0f;
    }

    float ox = x - cx;
    float oy = y - cy;
    if (ox * ox + oy * oy <= radius * radius)
    {
        rD[idx] = 0.0f;
        gD[idx] = 0.0f;
        bD[idx] = 0.0f;
    }
}

__global__ void karman_velocity_bc_kernel(float *u, float *v,
                                          float *rD, float *gD, float *bD,
                                          int nx, int ny, int pitch,
                                          float U,
                                          float cx, float cy, float radius,
                                          float drive,
                                          float xmin, float xmax,
                                          float ymin, float ymax)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i > nx || j > ny)
        return;

    int idx = IX(i, j, pitch);
    float x = phys_x(i, nx, xmin, xmax);
    float y = phys_y(j, ny, ymin, ymax);
    float inflowV = -U;

    if (drive > 0.0f)
    {
        float d = clampf(drive, 0.0f, 1.0f);
        u[idx] = (1.0f - d) * u[idx];
        v[idx] = (1.0f - d) * v[idx] + d * inflowV;
    }

    // Bottom outflow: zero-gradient copy from the nearest interior row.
    if (j == 1 && ny >= 2)
    {
        u[idx] = u[IX(i, 2, pitch)];
        v[idx] = v[IX(i, 2, pitch)];
    }

    // Left/right slip walls: normal velocity is zero, tangential is zero-gradient.
    if (i == 1 && nx >= 2)
    {
        u[idx] = 0.0f;
        v[idx] = v[IX(2, j, pitch)];
    }
    else if (i == nx && nx >= 2)
    {
        u[idx] = 0.0f;
        v[idx] = v[IX(nx - 1, j, pitch)];
    }

    // Top full-width inflow. Apply after side walls so top corners still receive inflow.
    if (j == ny)
    {
        u[idx] = 0.0f;
        v[idx] = inflowV;
    }

    float ox = x - cx;
    float oy = y - cy;
    if (ox * ox + oy * oy <= radius * radius)
    {
        u[idx] = 0.0f;
        v[idx] = 0.0f;
        rD[idx] = 0.0f;
        gD[idx] = 0.0f;
        bD[idx] = 0.0f;
    }
}

__global__ void karman_reset_perturb_kernel(float *u, float *v,
                                            int nx, int ny, int pitch,
                                            float cx, float cy, float radius,
                                            float strength, int mode,
                                            float xmin, float xmax,
                                            float ymin, float ymax)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i > nx || j > ny || strength <= 0.0f)
        return;

    float x = phys_x(i, nx, xmin, xmax);
    float y = phys_y(j, ny, ymin, ymax);
    float ox = x - cx;
    float oy = y - cy;
    if (ox * ox + oy * oy <= radius * radius)
        return;

    float wakeY = cy - radius;
    float wakeEnvelope = expf(-((y - wakeY) * (y - wakeY)) / (0.35f * 0.35f));
    float phase = (float)(mode > 0 ? mode : 1) * 3.14159265358979323846f *
                  (x - xmin) / fmaxf(xmax - xmin, 1.0e-6f) + 0.37f;
    u[IX(i, j, pitch)] += strength * wakeEnvelope * sinf(phase);
    (void)v;
}

__global__ void karman_wake_seed_kernel(float *u, float *v,
                                        int nx, int ny, int pitch,
                                        float U,
                                        float cx, float cy, float radius,
                                        float strength,
                                        float time, float dt, float duration,
                                        float xmin, float xmax,
                                        float ymin, float ymax)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i > nx || j > ny || strength <= 0.0f)
        return;
    if (duration > 0.0f && time > duration)
        return;

    float x = phys_x(i, nx, xmin, xmax);
    float y = phys_y(j, ny, ymin, ymax);
    float ox = x - cx;
    float oy = y - cy;
    if (ox * ox + oy * oy <= radius * radius)
        return;

    float lateral = ox / fmaxf(radius, 1.0e-6f);
    float downstream = (cy - y) / fmaxf(radius, 1.0e-6f);
    if (downstream < -0.25f || downstream > 7.0f || fabsf(lateral) > 3.5f)
        return;

    float streamWindow = expf(-0.5f * (downstream - 1.55f) * (downstream - 1.55f) / (1.25f * 1.25f));
    float crossWindow = expf(-0.5f * lateral * lateral / (1.65f * 1.65f));
    float fade = duration > 0.0f ? fmaxf(0.0f, 1.0f - time / duration) : 1.0f;
    float frequency = 0.21f * fabsf(U) / fmaxf(2.0f * radius, 1.0e-6f);
    float phase = 6.28318530717958647692f * frequency * time + 0.45f * lateral;
    float accel = strength * U * fabsf(U) / fmaxf(radius, 1.0e-6f);
    float kick = dt * accel * streamWindow * crossWindow * fade;

    int idx = IX(i, j, pitch);
    u[idx] += kick * sinf(phase);
    v[idx] += 0.18f * kick * lateral * cosf(phase);
}

/**
 * @brief kernel to convert dye to RGBA
 */
__global__ void toRGBA_kernel(const float *rD, const float *gD, const float *bD,
                              uint8_t *rgba, float gain, float invGamma, int nx, int ny, int pitch)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y < ny)
    {
        int gridIdx = IX(x + 1, y + 1, pitch);
        int imgIdx = (y * nx + x) * 4;

        float rVal = rD[gridIdx] * gain;
        float gVal = gD[gridIdx] * gain;
        float bVal = bD[gridIdx] * gain;

        rVal = rVal / (1.0f + rVal);
        gVal = gVal / (1.0f + gVal);
        bVal = bVal / (1.0f + bVal);

        // gamma correction
        rVal = powf(fmaxf(rVal, 0.0f), invGamma);
        gVal = powf(fmaxf(gVal, 0.0f), invGamma);
        bVal = powf(fmaxf(bVal, 0.0f), invGamma);

        // convert to uint8
        rgba[imgIdx + 0] = (uint8_t)(fminf(rVal * 255.0f, 255.0f));
        rgba[imgIdx + 1] = (uint8_t)(fminf(gVal * 255.0f, 255.0f));
        rgba[imgIdx + 2] = (uint8_t)(fminf(bVal * 255.0f, 255.0f));
        rgba[imgIdx + 3] = 255;
    }
}

__device__ inline float vorticity_at(const float *u, const float *v,
                                           int i, int j, int nx, int ny, int pitch,
                                           float invDx, float invDy)
{
    float dv_dx = 0.5f * invDx * (sample_zero_bc(v, i + 1, j, nx, ny, pitch) - sample_zero_bc(v, i - 1, j, nx, ny, pitch));
    float du_dy = 0.5f * invDy * (sample_zero_bc(u, i, j + 1, nx, ny, pitch) - sample_zero_bc(u, i, j - 1, nx, ny, pitch));
    return dv_dx - du_dy;
}

__global__ void karman_vorticity_confinement_kernel(float *u, float *v,
                                                    int nx, int ny, int pitch,
                                                    float U,
                                                    float cx, float cy, float radius,
                                                    float strength,
                                                    float xmin, float xmax,
                                                    float ymin, float ymax)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i <= 1 || i >= nx || j <= 1 || j >= ny || strength <= 0.0f)
        return;

    float lx = xmax - xmin;
    float ly = ymax - ymin;
    float invDx = (float)nx / fmaxf(lx, 1.0e-6f);
    float invDy = (float)ny / fmaxf(ly, 1.0e-6f);
    float x = phys_x(i, nx, xmin, xmax);
    float y = phys_y(j, ny, ymin, ymax);
    float ox = x - cx;
    float oy = y - cy;
    if (ox * ox + oy * oy <= radius * radius)
        return;

    float lateral = ox / fmaxf(radius, 1.0e-6f);
    float downstream = (cy - y) / fmaxf(radius, 1.0e-6f);
    if (downstream < -0.35f || downstream > 28.0f || fabsf(lateral) > 4.0f)
        return;

    float omega = vorticity_at(u, v, i, j, nx, ny, pitch, invDx, invDy);
    float magL = fabsf(vorticity_at(u, v, i - 1, j, nx, ny, pitch, invDx, invDy));
    float magR = fabsf(vorticity_at(u, v, i + 1, j, nx, ny, pitch, invDx, invDy));
    float magD = fabsf(vorticity_at(u, v, i, j - 1, nx, ny, pitch, invDx, invDy));
    float magU = fabsf(vorticity_at(u, v, i, j + 1, nx, ny, pitch, invDx, invDy));
    float gx = 0.5f * (magR - magL);
    float gy = 0.5f * (magU - magD);
    float glen = sqrtf(gx * gx + gy * gy) + 1.0e-6f;

    float nxGrad = gx / glen;
    float nyGrad = gy / glen;
    float start = clampf((downstream + 0.35f) / 1.15f, 0.0f, 1.0f);
    float farFade = expf(-0.022f * fmaxf(downstream - 2.0f, 0.0f));
    float crossFade = expf(-0.5f * lateral * lateral / (2.45f * 2.45f));
    float window = start * farFade * crossFade;
    float swirl = tanhf(0.85f * omega);
    float force = 0.12f * strength * U * window * swirl;

    int idx = IX(i, j, pitch);
    u[idx] += nyGrad * force;
    v[idx] -= nxGrad * force;
}

__global__ void omega_kernel(const float *u, const float *v,
                             float *omega, int nx, int ny, int pitch,
                             float lx, float ly)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y < ny)
    {
        int i = x + 1;
        int j = y + 1;
        float invDx = (float)nx / fmaxf(lx, 1.0e-6f);
        float invDy = (float)ny / fmaxf(ly, 1.0e-6f);
        omega[y * nx + x] = vorticity_at(u, v, i, j, nx, ny, pitch, invDx, invDy);
    }
}

__global__ void omega_toRGBA_kernel(const float *u, const float *v,
                                    uint8_t *rgba, float scale, int nx, int ny, int pitch,
                                    float lx, float ly)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y < ny)
    {
        int i = x + 1;
        int j = y + 1;
        int imgIdx = (y * nx + x) * 4;
        float invDx = (float)nx / fmaxf(lx, 1.0e-6f);
        float invDy = (float)ny / fmaxf(ly, 1.0e-6f);
        float omega = vorticity_at(u, v, i, j, nx, ny, pitch, invDx, invDy);
        float s = tanhf(omega * scale);

        float r = 1.0f;
        float g = 1.0f;
        float b = 1.0f;
        if (s > 0.0f)
        {
            g = 1.0f - s;
            b = 1.0f - s;
        }
        else
        {
            r = 1.0f + s;
            g = 1.0f + s;
        }

        rgba[imgIdx + 0] = (uint8_t)(fminf(fmaxf(r, 0.0f), 1.0f) * 255.0f);
        rgba[imgIdx + 1] = (uint8_t)(fminf(fmaxf(g, 0.0f), 1.0f) * 255.0f);
        rgba[imgIdx + 2] = (uint8_t)(fminf(fmaxf(b, 0.0f), 1.0f) * 255.0f);
        rgba[imgIdx + 3] = 255;
    }
}

Fluid2D::Fluid2D(int N) : Fluid2D(N, N)
{
}

Fluid2D::Fluid2D(int nx, int ny) : mNx(nx), mNy(ny), mPitch(nx + 2), mSize((nx + 2) * (ny + 2)),
                                   mFrame(0),
                                   d_rgba(nullptr), d_rgba_size(0),
                                   d_omega(nullptr), d_omega_size(0),
                                   d_reduce_a(nullptr), d_reduce_b(nullptr), d_reduce_size(0),
                                   h_rgba_pinned(nullptr), h_rgba_pinned_size(0),
                                   h_omega_pinned(nullptr), h_omega_pinned_size(0)
{
    // temp: print gpu info
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    fprintf(stderr, "using GPU: %s\n", prop.name);
    fprintf(stderr, "capability: %d.%d\n", prop.major, prop.minor);
    fprintf(stderr, "global memory: %.2f GB\n", prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    fprintf(stderr, "mem clock rate: %.2f GHz\n", prop.memoryClockRate / 1e6);

    // allocate device memory
    CUDA_CHECK(cudaMalloc(&d_u, mSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, mSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v0, mSize * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_rD, mSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gD, mSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bD, mSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b0, mSize * sizeof(float)));

    d_reduce_size = std::max<size_t>(1, ((size_t)mNx * (size_t)mNy + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE);
    CUDA_CHECK(cudaMalloc(&d_reduce_a, d_reduce_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_reduce_b, d_reduce_size * sizeof(float)));

    // init to 0, async
    CUDA_CHECK(cudaMemsetAsync(d_u, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_v, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_u0, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_v0, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_rD, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_gD, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_bD, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_r0, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_g0, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_b0, 0, mSize * sizeof(float)));

    CUDA_CHECK(cudaDeviceSynchronize());

    init_profiling();

    fprintf(stderr, "[CUDA] Fluid simulation initialized (%dx%d grid, %.2f MB VRAM)\n",
            mNx, mNy, (10 * mSize * sizeof(float)) / (1024.0 * 1024.0));
}

Fluid2D::~Fluid2D()
{
    cleanup_profiling();

    cudaError_t err;

    if ((err = cudaFree(d_u)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_u) failed: %s\n", cudaGetErrorString(err));
    if ((err = cudaFree(d_v)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_v) failed: %s\n", cudaGetErrorString(err));
    if ((err = cudaFree(d_u0)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_u0) failed: %s\n", cudaGetErrorString(err));
    if ((err = cudaFree(d_v0)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_v0) failed: %s\n", cudaGetErrorString(err));
    if ((err = cudaFree(d_rD)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_rD) failed: %s\n", cudaGetErrorString(err));
    if ((err = cudaFree(d_gD)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_gD) failed: %s\n", cudaGetErrorString(err));
    if ((err = cudaFree(d_bD)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_bD) failed: %s\n", cudaGetErrorString(err));
    if ((err = cudaFree(d_r0)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_r0) failed: %s\n", cudaGetErrorString(err));
    if ((err = cudaFree(d_g0)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_g0) failed: %s\n", cudaGetErrorString(err));
    if ((err = cudaFree(d_b0)) != cudaSuccess)
        fprintf(stderr, "cudaFree(d_b0) failed: %s\n", cudaGetErrorString(err));

    if (d_rgba)
    {
        if ((err = cudaFree(d_rgba)) != cudaSuccess)
            fprintf(stderr, "cudaFree(d_rgba) failed: %s\n", cudaGetErrorString(err));
    }

    if (d_omega)
    {
        if ((err = cudaFree(d_omega)) != cudaSuccess)
            fprintf(stderr, "cudaFree(d_omega) failed: %s\n", cudaGetErrorString(err));
    }

    if (d_reduce_a)
    {
        if ((err = cudaFree(d_reduce_a)) != cudaSuccess)
            fprintf(stderr, "cudaFree(d_reduce_a) failed: %s\n", cudaGetErrorString(err));
    }

    if (d_reduce_b)
    {
        if ((err = cudaFree(d_reduce_b)) != cudaSuccess)
            fprintf(stderr, "cudaFree(d_reduce_b) failed: %s\n", cudaGetErrorString(err));
    }

    if (h_rgba_pinned)
    {
        if ((err = cudaFreeHost(h_rgba_pinned)) != cudaSuccess)
            fprintf(stderr, "cudaFreeHost(h_rgba_pinned) failed: %s\n", cudaGetErrorString(err));
    }

    if (h_omega_pinned)
    {
        if ((err = cudaFreeHost(h_omega_pinned)) != cudaSuccess)
            fprintf(stderr, "cudaFreeHost(h_omega_pinned) failed: %s\n", cudaGetErrorString(err));
    }

    cudaDeviceReset();
}

void Fluid2D::clear()
{
    CUDA_CHECK(cudaMemsetAsync(d_u, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_v, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_u0, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_v0, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_rD, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_gD, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_bD, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_r0, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_g0, 0, mSize * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_b0, 0, mSize * sizeof(float)));

    CUDA_CHECK(cudaDeviceSynchronize());
    mFrame = 0;
}

void Fluid2D::add_source(float *x, const float *s, float dt)
{
    int blockSize = 256;
    int gridSize = (mSize + blockSize - 1) / blockSize;
    PROFILE_KERNEL("add_source",
                   (add_source_kernel<<<gridSize, blockSize>>>(x, s, dt, mSize)));
    // cudaGetLastError() doesn't synchronize, just checks for launch errors
    // actual execution errors will be caught by next synchronizing call
}

void Fluid2D::set_bnd(int b, float *x)
{
    int blockSize = 256;
    int gridSize = (std::max(mNx, mNy) + blockSize - 1) / blockSize;
    set_bnd_kernel<<<gridSize, blockSize>>>(b, x, mNx, mNy, mPitch);
}

void Fluid2D::lin_solve(int b, float *x, const float *x0, float a, float c, int iters)
{
    float invC = 1.0f / c;
    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((mNx + BLOCK_SIZE - 1) / BLOCK_SIZE, (mNy + BLOCK_SIZE - 1) / BLOCK_SIZE);

    for (int k = 0; k < iters; ++k)
    {
        // red-black Gauss-Seidel
        lin_solve_kernel<<<gridSize, blockSize>>>(b, x, x0, a, invC, mNx, mNy, mPitch, 0);
        set_bnd(b, x);

        lin_solve_kernel<<<gridSize, blockSize>>>(b, x, x0, a, invC, mNx, mNy, mPitch, 1);
        set_bnd(b, x);
    }
    // this boundary checks for errors, too
    CUDA_CHECK(cudaGetLastError());
}

void Fluid2D::diffuse(int b, float *x, const float *x0, float diff, float dt, int iters, float lx, float ly)
{
    float invDx = (float)mNx / std::max(lx, 1.0e-6f);
    float invDy = (float)mNy / std::max(ly, 1.0e-6f);
    float scale = std::sqrt(invDx * invDy);
    float a = dt * diff * scale * scale;
    lin_solve(b, x, x0, a, 1.0f + 4.0f * a, iters);
}

void Fluid2D::advect(int b, float *d, const float *d0, const float *u, const float *v, float dt, float lx, float ly)
{
    float dtX = dt * (float)mNx / std::max(lx, 1.0e-6f);
    float dtY = dt * (float)mNy / std::max(ly, 1.0e-6f);
    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((mNx + BLOCK_SIZE - 1) / BLOCK_SIZE, (mNy + BLOCK_SIZE - 1) / BLOCK_SIZE);

    PROFILE_KERNEL("advect",
                   (advect_kernel<<<gridSize, blockSize>>>(b, d, d0, u, v, dtX, dtY, mNx, mNy, mPitch)));
}

void Fluid2D::project(float *u, float *v, float *p, float *div, int iters, float lx, float ly, float dt)
{
    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((mNx + BLOCK_SIZE - 1) / BLOCK_SIZE, (mNy + BLOCK_SIZE - 1) / BLOCK_SIZE);
    float invDx = (float)mNx / std::max(lx, 1.0e-6f);
    float invDy = (float)mNy / std::max(ly, 1.0e-6f);
    float invDx2 = invDx * invDx;
    float invDy2 = invDy * invDy;
    float invDiag = 1.0f / (2.0f * invDx2 + 2.0f * invDy2);
    float invDt = 1.0f / std::max(dt, 1.0e-9f);

    PROFILE_KERNEL("project_div",
                   (project_divergence_kernel<<<gridSize, blockSize>>>(div, p, u, v, mNx, mNy, mPitch, invDx, invDy, invDt)));

    // Neumann pressure projection is solvable only if the RHS has zero mean.
    // Keep that correction on the GPU; host readback here stalls high-res runs.
    int totalCells = std::max(1, mNx * mNy);
    int reduceCount = (totalCells + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;
    reduce_interior_sum_kernel<<<reduceCount, REDUCE_BLOCK_SIZE>>>(
        div, d_reduce_a, mNx, mNy, mPitch, totalCells);

    float *reduceIn = d_reduce_a;
    float *reduceOut = d_reduce_b;
    while (reduceCount > 1)
    {
        int nextCount = (reduceCount + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;
        reduce_array_sum_kernel<<<nextCount, REDUCE_BLOCK_SIZE>>>(reduceIn, reduceOut, reduceCount);
        std::swap(reduceIn, reduceOut);
        reduceCount = nextCount;
    }

    subtract_interior_mean_kernel<<<gridSize, blockSize>>>(
        div, reduceIn, 1.0f / (float)totalCells, mNx, mNy, mPitch);

    set_bnd(0, div);
    set_bnd(0, p);

    for (int k = 0; k < iters; ++k)
    {
        poisson_neumann_kernel<<<gridSize, blockSize>>>(p, div, invDx2, invDy2, invDiag, mNx, mNy, mPitch, 0);
        set_bnd(0, p);
        poisson_neumann_kernel<<<gridSize, blockSize>>>(p, div, invDx2, invDy2, invDiag, mNx, mNy, mPitch, 1);
        set_bnd(0, p);
    }

    PROFILE_KERNEL("project_grad",
                   (project_gradient_kernel<<<gridSize, blockSize>>>(u, v, p, mNx, mNy, mPitch, invDx, invDy, dt)));
    set_bnd(1, u);
    set_bnd(2, v);
}

void Fluid2D::vel_step(float visc, float dt, int iters, float lx, float ly)
{
    add_source(d_u, d_u0, dt);
    add_source(d_v, d_v0, dt);

    // Diffuse velocity
    std::swap(d_u0, d_u);
    diffuse(1, d_u, d_u0, visc, dt, iters, lx, ly);
    std::swap(d_v0, d_v);
    diffuse(2, d_v, d_v0, visc, dt, iters, lx, ly);

    project(d_u, d_v, d_u0, d_v0, iters, lx, ly, dt);

    // Advect velocity
    std::swap(d_u0, d_u);
    std::swap(d_v0, d_v);
    advect(1, d_u, d_u0, d_u0, d_v0, dt, lx, ly);
    advect(2, d_v, d_v0, d_u0, d_v0, dt, lx, ly);

    project(d_u, d_v, d_u0, d_v0, iters, lx, ly, dt);
}

void Fluid2D::dens_step(float *x, float *x0, float diff, float dt, int iters, float lx, float ly)
{
    add_source(x, x0, dt);
    std::swap(x0, x);
    diffuse(0, x, x0, diff, dt, iters, lx, ly);
    std::swap(x0, x);
    advect(0, x, x0, d_u, d_v, dt, lx, ly);
}

void Fluid2D::addSplat(float xN, float yN, float dxN, float dyN,
                       float r, float g, float b, const FluidParams &p)
{
    int cx = (int)std::floor(1.0f + xN * (mNx - 1));
    int cy = (int)std::floor(1.0f + yN * (mNy - 1));

    float rad = std::max(1.0f, p.splat_radius);
    int rInt = (int)std::ceil(rad);

    float fx = dxN * p.force;
    float fy = dyN * p.force;

    dim3 blockSize(8, 8);
    dim3 gridSize((2 * rInt + blockSize.x - 1) / blockSize.x,
                  (2 * rInt + blockSize.y - 1) / blockSize.y);

    PROFILE_KERNEL("splat",
                   (add_splat_kernel<<<gridSize, blockSize>>>(
                       d_u0, d_v0, d_r0, d_g0, d_b0,
                       cx, cy, rad, rInt, fx, fy, r, g, b, p.dye_amount, mNx, mNy, mPitch)));
}

void Fluid2D::initializeScene(const FluidParams &p)
{
    if (!p.karman)
        return;

    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((mNx + BLOCK_SIZE - 1) / BLOCK_SIZE, (mNy + BLOCK_SIZE - 1) / BLOCK_SIZE);

    karman_velocity_bc_kernel<<<gridSize, blockSize>>>(
        d_u, d_v, d_rD, d_gD, d_bD,
        mNx,
        mNy,
        mPitch,
        p.karman_U,
        p.karman_cx,
        p.karman_cy,
        p.karman_radius,
        1.0f,
        p.domain_xmin,
        p.domain_xmax,
        p.domain_ymin,
        p.domain_ymax);

    if (p.karman_perturb > 0.0f)
    {
        karman_reset_perturb_kernel<<<gridSize, blockSize>>>(
            d_u, d_v,
            mNx,
            mNy,
            mPitch,
            p.karman_cx,
            p.karman_cy,
            p.karman_radius,
            p.karman_perturb,
            p.karman_perturb_mode,
            p.domain_xmin,
            p.domain_xmax,
            p.domain_ymin,
            p.domain_ymax);
    }

    karman_density_bc_kernel<<<gridSize, blockSize>>>(
        d_rD, d_gD, d_bD,
        mNx,
        mNy,
        mPitch,
        p.domain_xmin,
        p.domain_xmax,
        p.domain_ymin,
        p.domain_ymax,
        p.karman_cx,
        p.karman_cy,
        p.karman_radius,
        p.karman_inlet_width);

    CUDA_CHECK(cudaGetLastError());
}

void Fluid2D::step(const FluidParams &p)
{
    float lx = p.domain_xmax - p.domain_xmin;
    float ly = p.domain_ymax - p.domain_ymin;

    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((mNx + BLOCK_SIZE - 1) / BLOCK_SIZE, (mNy + BLOCK_SIZE - 1) / BLOCK_SIZE);

    int blockSize1D = 256;

    if (p.karman)
    {
        float initialDrive = (mFrame == 0 && p.karman_drive <= 0.0f) ? 1.0f : p.karman_drive;
        karman_velocity_bc_kernel<<<gridSize, blockSize>>>(
            d_u, d_v, d_rD, d_gD, d_bD,
            mNx,
            mNy,
            mPitch,
            p.karman_U,
            p.karman_cx,
            p.karman_cy,
            p.karman_radius,
            initialDrive,
            p.domain_xmin,
            p.domain_xmax,
            p.domain_ymin,
            p.domain_ymax);

        if (mFrame == 0 && p.karman_perturb > 0.0f)
        {
            karman_reset_perturb_kernel<<<gridSize, blockSize>>>(
                d_u, d_v,
                mNx,
                mNy,
                mPitch,
                p.karman_cx,
                p.karman_cy,
                p.karman_radius,
                p.karman_perturb,
                p.karman_perturb_mode,
                p.domain_xmin,
                p.domain_xmax,
                p.domain_ymin,
                p.domain_ymax);
        }

        if (p.karman_wake_seed > 0.0f)
        {
            karman_wake_seed_kernel<<<gridSize, blockSize>>>(
                d_u, d_v,
                mNx,
                mNy,
                mPitch,
                p.karman_U,
                p.karman_cx,
                p.karman_cy,
                p.karman_radius,
                p.karman_wake_seed,
                (float)mFrame * p.dt,
                p.dt,
                p.karman_wake_seed_duration,
                p.domain_xmin,
                p.domain_xmax,
                p.domain_ymin,
                p.domain_ymax);
        }

        if (p.karman_vorticity_confinement > 0.0f)
        {
            karman_vorticity_confinement_kernel<<<gridSize, blockSize>>>(
                d_u, d_v,
                mNx,
                mNy,
                mPitch,
                p.karman_U,
                p.karman_cx,
                p.karman_cy,
                p.karman_radius,
                p.karman_vorticity_confinement,
                p.domain_xmin,
                p.domain_xmax,
                p.domain_ymin,
                p.domain_ymax);
        }
    }

    vel_step(p.visc, p.dt, p.iters, lx, ly);

    if (p.karman)
    {
        karman_velocity_bc_kernel<<<gridSize, blockSize>>>(
            d_u, d_v, d_rD, d_gD, d_bD,
            mNx,
            mNy,
            mPitch,
            p.karman_U,
            p.karman_cx,
            p.karman_cy,
            p.karman_radius,
            0.0f,
            p.domain_xmin,
            p.domain_xmax,
            p.domain_ymin,
            p.domain_ymax);
    }

    dens_step(d_rD, d_r0, p.diff, p.dt, p.iters, lx, ly);
    dens_step(d_gD, d_g0, p.diff, p.dt, p.iters, lx, ly);
    dens_step(d_bD, d_b0, p.diff, p.dt, p.iters, lx, ly);

    if (p.karman)
    {
        karman_velocity_bc_kernel<<<gridSize, blockSize>>>(
            d_u, d_v, d_rD, d_gD, d_bD,
            mNx,
            mNy,
            mPitch,
            p.karman_U,
            p.karman_cx,
            p.karman_cy,
            p.karman_radius,
            0.0f,
            p.domain_xmin,
            p.domain_xmax,
            p.domain_ymin,
            p.domain_ymax);
        karman_density_bc_kernel<<<gridSize, blockSize>>>(
            d_rD, d_gD, d_bD,
            mNx,
            mNy,
            mPitch,
            p.domain_xmin,
            p.domain_xmax,
            p.domain_ymin,
            p.domain_ymax,
            p.karman_cx,
            p.karman_cy,
            p.karman_radius,
            p.karman_inlet_width);
    }

#ifdef PROFILE_KERNELS
    prof_frame_count++;
#endif

    // apply dissipation
    PROFILE_KERNEL("decay",
                   (apply_decay_kernel<<<gridSize, blockSize>>>(
                       d_u, d_v, d_rD, d_gD, d_bD, p.vel_decay, p.dye_decay, mNx, mNy, mPitch)));

    // clear
    int gridSize1D = (mSize + blockSize1D - 1) / blockSize1D;
    PROFILE_KERNEL("clear_sources",
                   (clear_sources_kernel<<<gridSize1D, blockSize1D>>>(
                       d_u0, d_v0, d_r0, d_g0, d_b0, mSize)));

    mFrame++;

    CUDA_CHECK(cudaGetLastError());
}

void Fluid2D::toRGBA(std::vector<std::uint8_t> &outRGBA, float gain, float gamma) const
{
    const size_t required_size = (size_t)mNx * (size_t)mNy * 4;
    outRGBA.resize(required_size);

    // allocate device buffer on first call
    if (d_rgba_size != required_size)
    {
        if (d_rgba)
        {
            CUDA_CHECK(cudaFree(d_rgba));
        }
        CUDA_CHECK(cudaMalloc(&d_rgba, required_size));
        d_rgba_size = required_size;
    }

    if (required_size > 256 * 1024)
    {
        if (h_rgba_pinned_size != required_size)
        {
            if (h_rgba_pinned)
            {
                CUDA_CHECK(cudaFreeHost(h_rgba_pinned));
            }
            CUDA_CHECK(cudaMallocHost(&h_rgba_pinned, required_size));
            h_rgba_pinned_size = required_size;
        }
    }

    float invGamma = 1.0f / std::max(0.0001f, gamma);

    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((mNx + BLOCK_SIZE - 1) / BLOCK_SIZE, (mNy + BLOCK_SIZE - 1) / BLOCK_SIZE);

    PROFILE_KERNEL("toRGBA",
                   (toRGBA_kernel<<<gridSize, blockSize>>>(d_rD, d_gD, d_bD, d_rgba, gain, invGamma, mNx, mNy, mPitch)));

    // copy result back to host; pinned mem if large, direct if small enough
    if (h_rgba_pinned && required_size > 256 * 1024)
    {
        CUDA_CHECK(cudaMemcpy(h_rgba_pinned, d_rgba, required_size, cudaMemcpyDeviceToHost));
        memcpy(outRGBA.data(), h_rgba_pinned, required_size);
    }
    else
    {
        CUDA_CHECK(cudaMemcpy(outRGBA.data(), d_rgba, required_size, cudaMemcpyDeviceToHost));
    }
}

void Fluid2D::synchronize() const
{
    CUDA_CHECK(cudaDeviceSynchronize());
}

void Fluid2D::toOmega(std::vector<float> &outOmega, float lx, float ly) const
{
    const size_t required_count = (size_t)mNx * (size_t)mNy;
    const size_t required_size = required_count * sizeof(float);
    outOmega.resize(required_count);

    if (d_omega_size != required_size)
    {
        if (d_omega)
        {
            CUDA_CHECK(cudaFree(d_omega));
        }
        CUDA_CHECK(cudaMalloc(&d_omega, required_size));
        d_omega_size = required_size;
    }

    if (required_size > 256 * 1024)
    {
        if (h_omega_pinned_size != required_size)
        {
            if (h_omega_pinned)
            {
                CUDA_CHECK(cudaFreeHost(h_omega_pinned));
            }
            CUDA_CHECK(cudaMallocHost(&h_omega_pinned, required_size));
            h_omega_pinned_size = required_size;
        }
    }

    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((mNx + BLOCK_SIZE - 1) / BLOCK_SIZE, (mNy + BLOCK_SIZE - 1) / BLOCK_SIZE);

    PROFILE_KERNEL("omega",
                   (omega_kernel<<<gridSize, blockSize>>>(d_u, d_v, d_omega, mNx, mNy, mPitch, lx, ly)));

    if (h_omega_pinned && required_size > 256 * 1024)
    {
        CUDA_CHECK(cudaMemcpy(h_omega_pinned, d_omega, required_size, cudaMemcpyDeviceToHost));
        memcpy(outOmega.data(), h_omega_pinned, required_size);
    }
    else
    {
        CUDA_CHECK(cudaMemcpy(outOmega.data(), d_omega, required_size, cudaMemcpyDeviceToHost));
    }
}

void Fluid2D::toOmegaRGBA(std::vector<std::uint8_t> &outRGBA, float scale, float lx, float ly) const
{
    const size_t required_size = (size_t)mNx * (size_t)mNy * 4;
    outRGBA.resize(required_size);

    if (d_rgba_size != required_size)
    {
        if (d_rgba)
        {
            CUDA_CHECK(cudaFree(d_rgba));
        }
        CUDA_CHECK(cudaMalloc(&d_rgba, required_size));
        d_rgba_size = required_size;
    }

    if (required_size > 256 * 1024)
    {
        if (h_rgba_pinned_size != required_size)
        {
            if (h_rgba_pinned)
            {
                CUDA_CHECK(cudaFreeHost(h_rgba_pinned));
            }
            CUDA_CHECK(cudaMallocHost(&h_rgba_pinned, required_size));
            h_rgba_pinned_size = required_size;
        }
    }

    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((mNx + BLOCK_SIZE - 1) / BLOCK_SIZE, (mNy + BLOCK_SIZE - 1) / BLOCK_SIZE);

    PROFILE_KERNEL("omega_rgba",
                   (omega_toRGBA_kernel<<<gridSize, blockSize>>>(d_u, d_v, d_rgba, scale, mNx, mNy, mPitch, lx, ly)));

    if (h_rgba_pinned && required_size > 256 * 1024)
    {
        CUDA_CHECK(cudaMemcpy(h_rgba_pinned, d_rgba, required_size, cudaMemcpyDeviceToHost));
        memcpy(outRGBA.data(), h_rgba_pinned, required_size);
    }
    else
    {
        CUDA_CHECK(cudaMemcpy(outRGBA.data(), d_rgba, required_size, cudaMemcpyDeviceToHost));
    }
}
