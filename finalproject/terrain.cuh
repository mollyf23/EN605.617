// terrain.cuh
// Procedural terrain generation via spectral synthesis (cuRAND + cuFFT + Thrust)
//
// Pipeline Stages:
//  1. cuRAND white noise
//  2. shape spectrum (1/f^beta) 
//  3. inverse FFT
//  4. extract real part
//  5. min/max reduction 
//  6. normalize 
//  7. build mesh
//
// Phase 1 writes a PGM image. In Phase 2 the same
// buildMeshKernel will write directly into an OpenGL VBO.

#ifndef TERRAIN_CUH
#define TERRAIN_CUH

#include <cufft.h>
#include <curand.h>

#include "geometry/types.hpp"   // cg::VertexAndNormal (from Computer Graphics)


// User-tunable parameters (later will be driven by the UI).
struct TerrainParams {
    int   N;                    // grid size per side; must be a power of 2
    float beta;                 // spectral exponent: ~1.8 rough, ~2.6 smooth
    float amplitude;            // max height after normalization
    float spacing;              // world-space distance between grid points
    unsigned long long seed;    // cuRAND seed
    int erosionIterations;      // number of erosion iterations to perform
    float talusAngle;           // angle of repose for talus slope
    float erosionRate;           // rate of erosion per iteration
    bool useSharedMemory;          // whether to use shared memory in erosion
};

// GPU resources that live across regenerations. Created once, reused every
// time parameters change, so a slider tweak does not re-allocate anything.
struct TerrainContext {
    int N;
    curandGenerator_t rng;
    cufftHandle       plan;
    cufftComplex* d_noise;      
    cufftComplex* d_spec;      
    float*        d_heights;    
    cg::VertexAndNormal* d_vertices;  
    unsigned long long currentSeed;
    bool               noiseValid;
    float4* d_flux;
};

// timings for each stage in milliseconds (measured with cudaEvents).
struct TerrainTimings {
    float noise;
    float shape;
    float fft;
    float extract;
    float minmax;
    float normalize;
    float mesh;
    float erosion;
    float total;
};

// Host API
void createTerrainContext(TerrainContext& ctx, int N);
void destroyTerrainContext(TerrainContext& ctx);

// Runs the full pipeline.
void generateTerrain(TerrainContext& ctx, const TerrainParams& p, TerrainTimings* timings);

// Individual stages 
void generateWhiteNoise(curandGenerator_t gen, cufftComplex* d_noise, int N,
                        unsigned long long seed);
void inverseFFT(cufftHandle plan, cufftComplex* d_spec);
void computeMinMax(const float* d_heights, int n, float* outMin, float* outMax);

// Kernels 
__global__ void shapeSpectrumKernel(const cufftComplex* noise, cufftComplex* spec,
                                    int N, float beta);
__global__ void extractRealKernel(const cufftComplex* in, float* heights, int N);
__global__ void normalizeKernel(float* heights, int N, float minH, float maxH,
                                float amplitude);
__global__ void buildMeshKernel(const float* heights, cg::VertexAndNormal* vertices,
                                int N, float spacing);

__global__ void computeErosionKernelShared(const float* heights, float4* flux, int N, float T, float erosionRate);
__global__ void computeErosionKernel(const float* heights, float4* flux, int N, float T, float erosionRate);
__global__ void applyFluxKernel(float *heights, const float4 *flux, int N);

#endif // TERRAIN_CUH
