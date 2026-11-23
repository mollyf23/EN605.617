// Implementation of the spectral-synthesis terrain pipeline.

#include "terrain.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

#include "helper_cuda.h"
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>
#include "helper_math.h"   

static const int BLOCK_DIM = 16;   // 16x16 = 256 threads per block

static dim3 gridFor(int N) {
    return dim3((N + BLOCK_DIM - 1) / BLOCK_DIM, (N + BLOCK_DIM - 1) / BLOCK_DIM);
}

// create and destroy methods for TerrainContext. Allocates GPU memory and creates cuRAND/cuFFT objects.
void createTerrainContext(TerrainContext& ctx, int N) {
    ctx.N = N;
    ctx.noiseValid = false;
    ctx.currentSeed = 0;

    checkCudaErrors(cudaMalloc((void**)&ctx.d_noise, N * N * sizeof(cufftComplex)));
    checkCudaErrors(cudaMalloc((void**)&ctx.d_spec, N * N * sizeof(cufftComplex)));
    checkCudaErrors(cudaMalloc((void**)&ctx.d_heights, N * N * sizeof(float)));
    checkCudaErrors(cudaMalloc((void**)&ctx.d_vertices, N * N * sizeof(cg::VertexAndNormal)));

    checkCudaErrors(curandCreateGenerator(&ctx.rng, CURAND_RNG_PSEUDO_DEFAULT));
    // create the cuFFT plan
    checkCudaErrors(cufftPlan2d(&ctx.plan, N, N, CUFFT_C2C));
}

void destroyTerrainContext(TerrainContext& ctx) {

    checkCudaErrors(cufftDestroy(ctx.plan));
    checkCudaErrors(curandDestroyGenerator(ctx.rng));
    checkCudaErrors(cudaFree(ctx.d_noise));
    checkCudaErrors(cudaFree(ctx.d_spec));
    checkCudaErrors(cudaFree(ctx.d_heights));
    checkCudaErrors(cudaFree(ctx.d_vertices));
}

// Step 1: Generate White noise (cuRAND).
void generateWhiteNoise(curandGenerator_t gen, cufftComplex* d_noise, int N,
                        unsigned long long seed) {
    checkCudaErrors(curandSetPseudoRandomGeneratorSeed(gen, seed));

    // Generate Gaussian noise with mean 0 and standard deviation 1
    // need 2 * N * N floats because each cufftComplex has 2 floats (real and imaginary)
    checkCudaErrors(curandGenerateNormal(gen, (float*)d_noise, 2 * N * N, 0.0f, 1.0f));
    
}

// Step 2: Spectral shaping kernel.
// uses the beta parameter to shape the spectrum of noise into a fractal terrain spectrum. The output is stored in spec.
__global__ void shapeSpectrumKernel(const cufftComplex* noise, cufftComplex* spec,
                                    int N, float beta) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N) return;

    int idx = y * N + x;

    // compute the frequency magnitude f = sqrt(kx^2 + ky^2) where kx and ky are the frequency indices

    // ffts are ordered in a way where 0 is the DC, then positive in the first half and negative in the second.
    // so here we check if y and x are in the first half or the second half
    // if they are in the second half, we need to wrap them around to negative frequencies
    int kx = (x <= N / 2) ? x : x - N;
    int ky = (y <= N / 2) ? y : y - N;
    float f = sqrtf(kx * kx + ky * ky);
    
    // set the DC component to 0 to center around 0.
    if (kx == 0 && ky == 0) {
        spec[idx].x = 0;
        spec[idx].y = 0;
    }
    else {
        float scale = 1.0f / powf(f, beta / 2.0f); 
        spec[idx].x = noise[idx].x * scale;
        spec[idx].y = noise[idx].y * scale;
    }
}

// Step 3: Inverse FFT (cuFFT)
// this will transform the frequencies into heights. The output is stored in d_spec.
void inverseFFT(cufftHandle plan, cufftComplex* d_spec) {
    checkCudaErrors(cufftExecC2C(plan, d_spec, d_spec, CUFFT_INVERSE));
}

// Step 4: Extract real part of the complex output and normalize by N*N
// the height outputs are not normalized by cuFFT, so we need to divide by N*N to get the correct heights. 
__global__ void extractRealKernel(const cufftComplex* in, float* heights, int N) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N) return;

    // we dont read the y value from the complex output bc we only need the real.
    int idx = y * N + x;
    heights[idx] = in[idx].x / (float)(N * N);
}

// Step 5: Min / max reduction
// we can use thrust to compute the min and max of the heights array. This will be used to normalize the heights to [0, amplitude].
void computeMinMax(const float* d_heights, int n, float* outMin, float* outMax) {
    auto p = thrust::device_pointer_cast(d_heights);
    auto r = thrust::minmax_element(p, p + n);
    *outMin = *r.first;  
    *outMax = *r.second;
}

// Step 6: Normalize heights to [0, amplitude]
__global__ void normalizeKernel(float* heights, int N, float minH, float maxH,
                                float amplitude) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N) return;
    int idx = y * N + x;

    if (maxH == minH) {
        heights[idx] = 0.0f; // avoid divide by zero, set all heights to 0 if min and max are the same
        return;
    }

    // normalize to [0, 1] and then scale to [0, amplitude]
    heights[idx] = (heights[idx] - minH) / (maxH - minH) * amplitude;
}

// Step 7: Build mesh: positions + normals
__global__ void buildMeshKernel(const float* heights, cg::VertexAndNormal* vertices,
                                int N, float spacing) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= N) return;

    int idx = y * N + x;

    // height in the y dimension, x and z are grid positions in the world space.
    float px = (x - N/2) * spacing;
    float py = heights[idx];
    float pz = (y - N/2) * spacing;

    // OpenGL will want the normal of the surface for lighting.
    // sample the heights of the left, right, down, and up neighbors. wrap around for edges.
    float hL = heights[y * N + (x - 1 + N) % N];
    float hR = heights[y * N + (x + 1) % N];
    float hD = heights[((y - 1 + N) % N) * N + x];
    float hU = heights[((y + 1) % N) * N + x];

    // compute the normal using the cross product of the vectors from the center point to the neighbors.
    // 2*spacing is used here to avoid having to divide by 2 later.
    float3 n = normalize( make_float3( hL - hR, 2 * spacing, hD - hU ) );

    vertices[idx].vertex.x = px;
    vertices[idx].vertex.y = py;
    vertices[idx].vertex.z = pz;
    vertices[idx].normal.x = n.x;
    vertices[idx].normal.y = n.y;
    vertices[idx].normal.z = n.z;
}

void generateTerrain(TerrainContext& ctx, const TerrainParams& p, TerrainTimings* t) {
    const int N = ctx.N;
    dim3 block(BLOCK_DIM, BLOCK_DIM);
    dim3 grid = gridFor(N);

    cudaEvent_t ev[8];
    for (int i = 0; i < 8; ++i) checkCudaErrors(cudaEventCreate(&ev[i]));

    checkCudaErrors(cudaEventRecord(ev[0]));

    // Only regenerate noise when the seed changes.
    if (!ctx.noiseValid || ctx.currentSeed != p.seed) {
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

    buildMeshKernel<<<grid, block>>>(ctx.d_heights, ctx.d_vertices, N, p.spacing);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(ev[7]));

    checkCudaErrors(cudaEventSynchronize(ev[7]));

    if (t) {
        float* fields[] = { &t->noise, &t->shape, &t->fft, &t->extract,
                            &t->minmax, &t->normalize, &t->mesh };
        for (int i = 0; i < 7; ++i)
            checkCudaErrors(cudaEventElapsedTime(fields[i], ev[i], ev[i + 1]));
        checkCudaErrors(cudaEventElapsedTime(&t->total, ev[0], ev[7]));
    }

    for (int i = 0; i < 8; ++i) checkCudaErrors(cudaEventDestroy(ev[i]));
}
