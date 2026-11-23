// Final Project - Molly Fawcett
// terrain generation via spectral synthesis (cuRAND + cuFFT + Thrust)


// PHASE 1: terrain generation and print to PGM to test the pipeline.
// FINAL version will put the terrain output of into a VBO to be used 
// in the OpenGL rendering pipeline.

// for now, the PGM output is a simple way to verify that the terrain generation is working correctly.

// Usage: terrain.exe [N] [beta] [seed] [amplitude] [output]
//   N          grid size, power of 2         (default 512)
//   beta       spectral exponent             (default 2.2)
//   seed       cuRAND seed                   (default 1234)
//   amplitude  max height                    (default 50.0)
//   output     PGM path                      (default terrain.pgm)

#include "terrain.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "helper_cuda.h"

static bool isPowerOfTwo(int n) 
{
     return n > 0 && (n & (n - 1)) == 0; 
}

// Writes heights (assumed in [0, amplitude]) as pixels in an 8-bit binary PGM.
static bool writePGM(const char* path, const float* h, int N, float amplitude) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    fprintf(f, "P5\n%d %d\n255\n", N, N);
    std::vector<unsigned char> row(N);
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            float v = amplitude > 0.0f ? h[y * N + x] / amplitude : 0.0f;
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            row[x] = (unsigned char)(v * 255.0f + 0.5f);
        }
        fwrite(row.data(), 1, N, f);
    }
    fclose(f);
    return true;
}

int main(int argc, char** argv) {
    TerrainParams p;
    p.N         = (argc > 1) ? atoi(argv[1])                    : 512;
    p.beta      = (argc > 2) ? (float)atof(argv[2])             : 2.2f;
    p.seed      = (argc > 3) ? strtoull(argv[3], nullptr, 10)   : 1234ULL;
    p.amplitude = (argc > 4) ? (float)atof(argv[4])             : 50.0f;
    p.spacing   = 1.0f;
    const char* outPath = (argc > 5) ? argv[5] : "terrain.pgm";

    if (!isPowerOfTwo(p.N)) {
        fprintf(stderr, "N must be a power of 2 (got %d)\n", p.N);
        return EXIT_FAILURE;
    }

    printf("Terrain: N=%d beta=%.2f seed=%llu amplitude=%.1f\n",
           p.N, p.beta, p.seed, p.amplitude);

    TerrainContext ctx;
    createTerrainContext(ctx, p.N);

    // First run includes one-time warm-up costs (context, kernel loading).
    TerrainTimings t;
    generateTerrain(ctx, p, &t);

    // Second run with a different beta, same seed.
    // shows what a real-time slider update might cost on the UI 
    // real time slider is a proposed feature for the final project, but not implemented in this phase.
    TerrainParams p2 = p;
    p2.beta += 0.1f;
    TerrainTimings t2;
    generateTerrain(ctx, p2, &t2);
    generateTerrain(ctx, p, nullptr);   // restore original for output

    printf("\nStage timings (ms)   first run   param update\n");
    printf("  noise              %9.3f   %9.3f\n", t.noise,     t2.noise);
    printf("  shape spectrum     %9.3f   %9.3f\n", t.shape,     t2.shape);
    printf("  inverse FFT        %9.3f   %9.3f\n", t.fft,       t2.fft);
    printf("  extract real       %9.3f   %9.3f\n", t.extract,   t2.extract);
    printf("  min/max            %9.3f   %9.3f\n", t.minmax,    t2.minmax);
    printf("  normalize          %9.3f   %9.3f\n", t.normalize, t2.normalize);
    printf("  build mesh         %9.3f   %9.3f\n", t.mesh,      t2.mesh);
    printf("  TOTAL              %9.3f   %9.3f\n", t.total,     t2.total);

    std::vector<float> h((size_t)p.N * p.N);
    checkCudaErrors(cudaMemcpy(h.data(), ctx.d_heights, h.size() * sizeof(float),
                               cudaMemcpyDeviceToHost));

    if (writePGM(outPath, h.data(), p.N, p.amplitude))
        printf("\nWrote %s\n", outPath);
    else
        fprintf(stderr, "Failed to write %s\n", outPath);

    destroyTerrainContext(ctx);
    return EXIT_SUCCESS;
}
