// Implementation of the spectral-synthesis terrain pipeline.

#include "terrain.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

#include "helper_cuda.h"
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>
#include "helper_math.h"

static const int BLOCK_DIM = 16; // 16x16 = 256 threads per block

static dim3 gridFor(int N)
{
    return dim3((N + BLOCK_DIM - 1) / BLOCK_DIM, (N + BLOCK_DIM - 1) / BLOCK_DIM);
}

// create and destroy methods for TerrainContext. Allocates GPU memory and creates cuRAND/cuFFT objects.
void createTerrainContext(TerrainContext &ctx, int N)
{
    ctx.N = N;
    ctx.noiseValid = false;
    ctx.currentSeed = 0;

    checkCudaErrors(cudaMalloc((void **)&ctx.d_noise, N * N * sizeof(cufftComplex)));
    checkCudaErrors(cudaMalloc((void **)&ctx.d_spec, N * N * sizeof(cufftComplex)));
    checkCudaErrors(cudaMalloc((void **)&ctx.d_heights, N * N * sizeof(float)));
    checkCudaErrors(cudaMalloc((void **)&ctx.d_vertices, N * N * sizeof(cg::VertexAndNormal)));
    checkCudaErrors(cudaMalloc((void **)&ctx.d_flux, N * N * sizeof(float4)));
    checkCudaErrors(curandCreateGenerator(&ctx.rng, CURAND_RNG_PSEUDO_DEFAULT));
    // create the cuFFT plan
    checkCudaErrors(cufftPlan2d(&ctx.plan, N, N, CUFFT_C2C));
}

void destroyTerrainContext(TerrainContext &ctx)
{

    checkCudaErrors(cufftDestroy(ctx.plan));
    checkCudaErrors(curandDestroyGenerator(ctx.rng));
    checkCudaErrors(cudaFree(ctx.d_noise));
    checkCudaErrors(cudaFree(ctx.d_spec));
    checkCudaErrors(cudaFree(ctx.d_heights));
    checkCudaErrors(cudaFree(ctx.d_vertices));
    checkCudaErrors(cudaFree(ctx.d_flux));
}

// Step 1: Generate White noise (cuRAND).
void generateWhiteNoise(curandGenerator_t gen, cufftComplex *d_noise, int N,
                        unsigned long long seed)
{
    checkCudaErrors(curandSetPseudoRandomGeneratorSeed(gen, seed));

    // Generate Gaussian noise with mean 0 and standard deviation 1
    // need 2 * N * N floats because each cufftComplex has 2 floats (real and imaginary)
    checkCudaErrors(curandGenerateNormal(gen, (float *)d_noise, 2 * N * N, 0.0f, 1.0f));
}

// Step 2: Spectral shaping kernel.
// uses the beta parameter to shape the spectrum of noise into a fractal terrain spectrum. The output is stored in spec.
__global__ void shapeSpectrumKernel(const cufftComplex *noise, cufftComplex *spec,
                                    int N, float beta)
{

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N)
        return;

    int idx = y * N + x;

    // compute the frequency magnitude f = sqrt(kx^2 + ky^2) where kx and ky are the frequency indices

    // ffts are ordered in a way where 0 is the DC, then positive in the first half and negative in the second.
    // so here we check if y and x are in the first half or the second half
    // if they are in the second half, we need to wrap them around to negative frequencies
    int kx = (x <= N / 2) ? x : x - N;
    int ky = (y <= N / 2) ? y : y - N;
    float f = sqrtf(kx * kx + ky * ky);

    // set the DC component to 0 to center around 0.
    if (kx == 0 && ky == 0)
    {
        spec[idx].x = 0;
        spec[idx].y = 0;
    }
    else
    {
        float scale = 1.0f / powf(f, beta / 2.0f);
        spec[idx].x = noise[idx].x * scale;
        spec[idx].y = noise[idx].y * scale;
    }
}

// Step 3: Inverse FFT (cuFFT)
// this will transform the frequencies into heights. The output is stored in d_spec.
void inverseFFT(cufftHandle plan, cufftComplex *d_spec)
{
    checkCudaErrors(cufftExecC2C(plan, d_spec, d_spec, CUFFT_INVERSE));
}

// Step 4: Extract real part of the complex output and normalize by N*N
// the height outputs are not normalized by cuFFT, so we need to divide by N*N to get the correct heights.
__global__ void extractRealKernel(const cufftComplex *in, float *heights, int N)
{

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N)
        return;

    // we dont read the y value from the complex output bc we only need the real.
    int idx = y * N + x;
    heights[idx] = in[idx].x / (float)(N * N);
}

// Step 5: Min / max reduction
// we can use thrust to compute the min and max of the heights array. This will be used to normalize the heights to [0, amplitude].
void computeMinMax(const float *d_heights, int n, float *outMin, float *outMax)
{
    auto p = thrust::device_pointer_cast(d_heights);
    auto r = thrust::minmax_element(p, p + n);
    *outMin = *r.first;
    *outMax = *r.second;
}

// Step 6: Normalize heights to [0, amplitude]
__global__ void normalizeKernel(float *heights, int N, float minH, float maxH,
                                float amplitude)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N)
        return;
    int idx = y * N + x;

    if (maxH == minH)
    {
        heights[idx] = 0.0f; // avoid divide by zero, set all heights to 0 if min and max are the same
        return;
    }

    // normalize to [0, 1] and then scale to [0, amplitude]
    heights[idx] = (heights[idx] - minH) / (maxH - minH) * amplitude;
}

// Step 7: Erosion kernels
__global__ void applyFluxKernel(float *heights, const float4 *flux, int N)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N)
        return;

    int idx = y * N + x;
    float4 out = flux[idx];
    // subtract the flux values in the flux buffer for this index
    heights[idx] -= (out.x + out.y + out.z + out.w);

    int left = y * N + (x - 1 + N) % N;
    int right = y * N + (x + 1) % N;
    int down = ((y - 1 + N) % N) * N + x;
    int up = ((y + 1) % N) * N + x;

    // add the flux values from the neighbors to this index
    heights[idx] += flux[left].y;
    heights[idx] += flux[right].x;
    heights[idx] += flux[down].w;
    heights[idx] += flux[up].z;
}

// compute the flux from each cell to its neighbors based on the height differences and the talus angle.
// take these values and store them in the flux buffer for the flux kernel
__global__ void computeErosionKernel(const float *heights, float4 *flux, int N, float T, float erosionRate)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N)
        return;

    int idx = y * N + x;

    // get each neighbor's height
    float hL = heights[y * N + (x - 1 + N) % N];
    float hR = heights[y * N + (x + 1) % N];
    float hD = heights[((y - 1 + N) % N) * N + x];
    float hU = heights[((y + 1) % N) * N + x];
    float h = heights[idx];

    float dTotal = 0.0f;
    float dMax = 0.0f;
    float dL = h - hL;
    float dR = h - hR;
    float dD = h - hD;
    float dU = h - hU;
    // compute the distances if they are > T. track the max
    if (dL > T)
    {
        dTotal += dL;
        dMax = fmaxf(dMax, dL);
    }
    if (dR > T)
    {
        dTotal += dR;
        dMax = fmaxf(dMax, dR);
    }
    if (dD > T)
    {
        dTotal += dD;
        dMax = fmaxf(dMax, dD);
    }
    if (dU > T)
    {
        dTotal += dU;
        dMax = fmaxf(dMax, dU);
    }
    // this means nothing is too steep, no erosion
    if (dTotal == 0.0f)
    {
        flux[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    // calculate the erosion using the max difference and rate
    float amount = erosionRate * (dMax - T);
    float4 outFlux;
    // compute the flux to each neighbor based on the distance and the max distance
    outFlux.x = (dL > T) ? amount * (dL / dTotal) : 0.0f;
    outFlux.y = (dR > T) ? amount * (dR / dTotal) : 0.0f;
    outFlux.z = (dD > T) ? amount * (dD / dTotal) : 0.0f;
    outFlux.w = (dU > T) ? amount * (dU / dTotal) : 0.0f;
    flux[idx] = outFlux;
}

// we assume that N % BLOCK_DIM == 0, so that we can use shared memory to store a tile of the heights array
__global__ void computeErosionKernelShared(const float *heights, float4 *flux, int N, float T, float erosionRate)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int idx = y * N + x;

    __shared__ float tile[BLOCK_DIM + 2][BLOCK_DIM + 2]; // 18 x 18

    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    tile[ty][tx] = heights[idx];

    // threads on the block's edges have to wrap around 
    if (threadIdx.x == 0)
        tile[ty][0] = heights[y * N + (x - 1 + N) % N];
    if (threadIdx.x == BLOCK_DIM - 1)
        tile[ty][BLOCK_DIM + 1] = heights[y * N + (x + 1) % N];
    if (threadIdx.y == 0)
        tile[0][tx] = heights[((y - 1 + N) % N) * N + x];
    if (threadIdx.y == BLOCK_DIM - 1)
        tile[BLOCK_DIM + 1][tx] = heights[((y + 1) % N) * N + x];

    // this makes sure that all threads have written to shared memory before we read from it
    __syncthreads();

    // read from shared memory 
    float h = tile[ty][tx];
    float hL = tile[ty][tx - 1];
    float hR = tile[ty][tx + 1];
    float hD = tile[ty - 1][tx];
    float hU = tile[ty + 1][tx];

    float dTotal = 0.0f;
    float dMax = 0.0f;
    float dL = h - hL;
    float dR = h - hR;
    float dD = h - hD;
    float dU = h - hU;

    // compute the distances if they are > T. track the max
    if (dL > T)
    {
        dTotal += dL;
        dMax = fmaxf(dMax, dL);
    }
    if (dR > T)
    {
        dTotal += dR;
        dMax = fmaxf(dMax, dR);
    }
    if (dD > T)
    {
        dTotal += dD;
        dMax = fmaxf(dMax, dD);
    }
    if (dU > T)
    {
        dTotal += dU;
        dMax = fmaxf(dMax, dU);
    }
    // this means nothing is too steep, no erosion
    if (dTotal == 0.0f)
    {
        flux[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    // calculate the erosion using the max difference and rate
    float amount = erosionRate * (dMax - T);
    float4 outFlux;
    // compute the flux to each neighbor based on the distance and the max distance
    outFlux.x = (dL > T) ? amount * (dL / dTotal) : 0.0f;
    outFlux.y = (dR > T) ? amount * (dR / dTotal) : 0.0f;
    outFlux.z = (dD > T) ? amount * (dD / dTotal) : 0.0f;
    outFlux.w = (dU > T) ? amount * (dU / dTotal) : 0.0f;
    flux[idx] = outFlux;
}

// Step 8: Build mesh: positions + normals
__global__ void buildMeshKernel(const float *heights, cg::VertexAndNormal *vertices,
                                int N, float spacing)
{

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N)
        return;

    int idx = y * N + x;

    // height in the z dimension, x and y are grid positions in the world space.
    float px = (x - N / 2) * spacing;
    float py = (y - N / 2) * spacing;
    float pz = heights[idx];

    // OpenGL will want the normal of the surface for lighting.
    // sample the heights of the left, right, down, and up neighbors. wrap around for edges.
    float hL = heights[y * N + (x - 1 + N) % N];
    float hR = heights[y * N + (x + 1) % N];
    float hD = heights[((y - 1 + N) % N) * N + x];
    float hU = heights[((y + 1) % N) * N + x];

    // compute the normal using the cross product of the vectors from the center point to the neighbors.
    // 2*spacing is used here to avoid having to divide by 2 later.
    float3 n = normalize(make_float3(hL - hR, hD - hU, 2 * spacing));

    vertices[idx].vertex.x = px;
    vertices[idx].vertex.y = py;
    vertices[idx].vertex.z = pz;
    vertices[idx].normal.x = n.x;
    vertices[idx].normal.y = n.y;
    vertices[idx].normal.z = n.z;
}

void generateTerrain(TerrainContext &ctx, const TerrainParams &p, TerrainTimings *t)
{
    const int N = ctx.N;
    dim3 block(BLOCK_DIM, BLOCK_DIM);
    dim3 grid = gridFor(N);

    cudaEvent_t ev[9];
    for (int i = 0; i < 9; ++i)
        checkCudaErrors(cudaEventCreate(&ev[i]));

    checkCudaErrors(cudaEventRecord(ev[0]));

    // Only regenerate noise when the seed changes.
    if (!ctx.noiseValid || ctx.currentSeed != p.seed)
    {
        generateWhiteNoise(ctx.rng, ctx.d_noise, N, p.seed);
        ctx.currentSeed = p.seed;
        ctx.noiseValid = true;
    }
    checkCudaErrors(cudaEventRecord(ev[1]));

    shapeSpectrumKernel<<<grid, block>>>(ctx.d_noise, ctx.d_spec, N, p.beta);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(ev[2]));

    inverseFFT(ctx.plan, ctx.d_spec);
    checkCudaErrors(cudaEventRecord(ev[3]));

    extractRealKernel<<<grid, block>>>(ctx.d_spec, ctx.d_heights, N);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(ev[4]));

    float minH, maxH;
    computeMinMax(ctx.d_heights, N * N, &minH, &maxH);
    checkCudaErrors(cudaEventRecord(ev[5]));

    normalizeKernel<<<grid, block>>>(ctx.d_heights, N, minH, maxH, p.amplitude);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(ev[6]));

    float T = tanf(p.talusAngle * 3.14159265358979323846f / 180.0f) * p.spacing;
    for (int i = 0; i < p.erosionIterations; ++i)
    {
        if (p.useSharedMemory)
            computeErosionKernelShared<<<grid, block>>>(ctx.d_heights, ctx.d_flux, N, T, p.erosionRate);
        else
            computeErosionKernel<<<grid, block>>>(ctx.d_heights, ctx.d_flux, N, T, p.erosionRate);
        applyFluxKernel<<<grid, block>>>(ctx.d_heights, ctx.d_flux, N);
    }
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(ev[7]));

    buildMeshKernel<<<grid, block>>>(ctx.d_heights, ctx.d_vertices, N, p.spacing);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(ev[8]));

    checkCudaErrors(cudaEventSynchronize(ev[8]));

    if (t)
    {
        float *fields[] = {&t->noise, &t->shape, &t->fft, &t->extract,
                           &t->minmax, &t->normalize, &t->erosion, &t->mesh};
        for (int i = 0; i < 8; ++i)
            checkCudaErrors(cudaEventElapsedTime(fields[i], ev[i], ev[i + 1]));
        checkCudaErrors(cudaEventElapsedTime(&t->total, ev[0], ev[8]));
    }

    for (int i = 0; i < 9; ++i)
        checkCudaErrors(cudaEventDestroy(ev[i]));
}
