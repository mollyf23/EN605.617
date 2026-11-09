#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string>
#include <sys/stat.h>

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <npp.h>

// image helpers reused from module8/boxFilterNPP
#include <ImagesCPU.h>
#include <ImagesNPP.h>
#include <ImageIO.h>
#include <Exceptions.h>

// checkCudaErrors() from the CUDA samples
// it works on both CUDA and NPP calls because npp.h is included first
#include <helper_cuda.h>

#define BLOCK_X 16
#define BLOCK_Y 16
#define BOX_MASK_SIZE 5

// timing helpers from module 5 

__host__ cudaEvent_t get_time(void)
{
  cudaEvent_t time;
  cudaEventCreate(&time);
  cudaEventRecord(time);
  return time;
}

// wrapper for synching the device and returning the elapsed time in milliseconds
__host__ float synch_and_end(cudaEvent_t start_time)
{
  cudaEvent_t end_time = get_time();
  cudaEventSynchronize(end_time);

  float delta = 0;
  cudaEventElapsedTime(&delta, start_time, end_time);

  cudaEventDestroy(start_time);
  cudaEventDestroy(end_time);
  return delta;
}

// cuRAND kernels 

// one random state per pixel
__global__ void initStates(unsigned int seed, curandState_t *states, int width, int height)
{
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  int idx = y * width + x;
  curand_init(seed, idx, 0, &states[idx]);
}

// Gaussian sensor noise: pixel + N(0, sigma), clamped to 0..255.
// NPP images are pitched, so rows are pitch bytes apart, not width bytes
__global__ void addGaussianNoise(curandState_t *states, const Npp8u *src, int srcPitch,
                                 Npp8u *dst, int dstPitch, int width, int height, float sigma)
{
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  int idx = y * width + x;
  curandState_t localState = states[idx];

  float value = (float)src[y * srcPitch + x] + sigma * curand_normal(&localState);
  value = fminf(fmaxf(value, 0.0f), 255.0f);
  dst[y * dstPitch + x] = (Npp8u)(value + 0.5f);

  // save the state back so the next call continues the sequence
  states[idx] = localState;
}

// salt-and-pepper noise (dead/stuck sensor pixels)
__global__ void addSaltPepperNoise(curandState_t *states, const Npp8u *src, int srcPitch,
                                   Npp8u *dst, int dstPitch, int width, int height, float fraction)
{
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  int idx = y * width + x;
  curandState_t localState = states[idx];

  float r = curand_uniform(&localState); // (0, 1]
  Npp8u value = src[y * srcPitch + x];
  if (r <= fraction * 0.5f)
    value = 0;
  else if (r <= fraction)
    value = 255;
  dst[y * dstPitch + x] = value;

  states[idx] = localState;
}

// NPP functions

// CUDA 13 NPP only has the _Ctx functions, so fill in the stream context
// ourselves (no nppGetStreamContext ).
NppStreamContext makeNppContext(void)
{
  NppStreamContext ctx = {};
  ctx.hStream = 0;
  checkCudaErrors(cudaGetDevice(&ctx.nCudaDeviceId));

  cudaDeviceProp prop;
  checkCudaErrors(cudaGetDeviceProperties(&prop, ctx.nCudaDeviceId));
  ctx.nMultiProcessorCount = prop.multiProcessorCount;
  ctx.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
  ctx.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
  ctx.nSharedMemPerBlock = prop.sharedMemPerBlock;
  ctx.nCudaDevAttrComputeCapabilityMajor = prop.major;
  ctx.nCudaDevAttrComputeCapabilityMinor = prop.minor;
  checkCudaErrors(cudaStreamGetFlags(ctx.hStream, &ctx.nStreamFlags));
  return ctx;
}

// 5x5 box (mean) filter from module8/boxFilterNPP
void boxFilter(const npp::ImageNPP_8u_C1 &src, npp::ImageNPP_8u_C1 &dst, NppStreamContext ctx)
{
  NppiSize size = {(int)src.width(), (int)src.height()};
  NppiPoint offset = {0, 0};
  NppiSize mask = {BOX_MASK_SIZE, BOX_MASK_SIZE};
  NppiPoint anchor = {mask.width / 2, mask.height / 2};
  checkCudaErrors(nppiFilterBoxBorder_8u_C1R_Ctx(src.data(), src.pitch(), size, offset,
                                           dst.data(), dst.pitch(), size, mask, anchor,
                                           NPP_BORDER_REPLICATE, ctx));
}

// 5x5 Gaussian blur: weights the centre more than the box filter
void gaussFilter(const npp::ImageNPP_8u_C1 &src, npp::ImageNPP_8u_C1 &dst, NppStreamContext ctx)
{
  NppiSize size = {(int)src.width(), (int)src.height()};
  NppiPoint offset = {0, 0};
  checkCudaErrors(nppiFilterGaussBorder_8u_C1R_Ctx(src.data(), src.pitch(), size, offset,
                                             dst.data(), dst.pitch(), size, NPP_MASK_SIZE_5_X_5,
                                             NPP_BORDER_REPLICATE, ctx));
}

// use the psnr function to measure the similarity between the reference and test images
// built using NPP's nppiPSNR_8u_C1R_Ctx function
float computePsnr(const npp::ImageNPP_8u_C1 &reference, const npp::ImageNPP_8u_C1 &test,
                  Npp8u *devicePsnrBuffer, Npp32f *devicePsnr, NppStreamContext ctx)
{
  NppiSize size = {(int)reference.width(), (int)reference.height()};
  checkCudaErrors(nppiPSNR_8u_C1R_Ctx(reference.data(), reference.pitch(), test.data(), test.pitch(),
                                size, devicePsnr, devicePsnrBuffer, ctx));
  Npp32f hostPsnr;
  checkCudaErrors(cudaMemcpy(&hostPsnr, devicePsnr, sizeof(Npp32f), cudaMemcpyDeviceToHost));
  return hostPsnr;
}

// copy device image back into a same-size host image 
void copyToHost(const npp::ImageNPP_8u_C1 &deviceImage, npp::ImageCPU_8u_C1 &hostImage)
{
  deviceImage.copyTo(hostImage.data(), hostImage.pitch());
}

enum NoiseType
{
  GAUSSIAN,
  SALT_PEPPER
};

// one full run: add noise -> 2 filters -> PSNR table

// amount is sigma for GAUSSIAN, or the fraction of pixels hit for SALT_PEPPER
// so the inputs are pretty different for one or the other noise type
void runDenoise(NoiseType noiseType, float amount, curandState_t *deviceStates,
                const npp::ImageNPP_8u_C1 &deviceClean, const std::string &outputPrefix,
                bool printResults = true)
{
  int width = deviceClean.width();
  int height = deviceClean.height();
  dim3 block(BLOCK_X, BLOCK_Y);
  dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y);

  NppStreamContext ctx = makeNppContext();

  // allocate device images for noisy and filtered results
  // one result for each filter type (box and Gaussian)
  npp::ImageNPP_8u_C1 deviceNoisy(width, height);
  npp::ImageNPP_8u_C1 deviceBox(width, height);
  npp::ImageNPP_8u_C1 deviceGauss(width, height);

  // need to set up buffer for PSNR computation
  // reuse the same one for all
  size_t psnrBufferBytes = 0;
  Npp8u *devicePsnrBuffer;
  Npp32f *devicePsnr;
  NppiSize size = {width, height};
  checkCudaErrors(nppiPSNRGetBufferHostSize_8u_C1R_Ctx(size, &psnrBufferBytes, ctx));
  checkCudaErrors(cudaMalloc((void **)&devicePsnrBuffer, psnrBufferBytes > 0 ? psnrBufferBytes : 1));
  checkCudaErrors(cudaMalloc((void **)&devicePsnr, sizeof(Npp32f)));

  // cuRAND portion: corrupt the clean image
  cudaEvent_t start_time = get_time();
  if (noiseType == GAUSSIAN)
    addGaussianNoise<<<grid, block>>>(deviceStates, deviceClean.data(), deviceClean.pitch(),
                                      deviceNoisy.data(), deviceNoisy.pitch(), width, height, amount);
  else
    addSaltPepperNoise<<<grid, block>>>(deviceStates, deviceClean.data(), deviceClean.pitch(),
                                        deviceNoisy.data(), deviceNoisy.pitch(), width, height, amount);
  checkCudaErrors(cudaGetLastError());
  float noiseMs = synch_and_end(start_time);

  // NPP portion: try to repair it two different ways
  start_time = get_time();
  boxFilter(deviceNoisy, deviceBox, ctx);
  float boxMs = synch_and_end(start_time);

  start_time = get_time();
  gaussFilter(deviceNoisy, deviceGauss, ctx);
  float gaussMs = synch_and_end(start_time);

  // now score everything against the clean original
  float noisyPsnr = computePsnr(deviceClean, deviceNoisy, devicePsnrBuffer, devicePsnr, ctx);
  float boxPsnr = computePsnr(deviceClean, deviceBox, devicePsnrBuffer, devicePsnr, ctx);
  float gaussPsnr = computePsnr(deviceClean, deviceGauss, devicePsnrBuffer, devicePsnr, ctx);

  if (printResults)
  {
    if (noiseType == GAUSSIAN)
      printf("\n Gaussian noise, sigma = %.1f grey levels\n", amount);
    else
      printf("\n Salt-and-pepper noise, %.1f%% of pixels\n", amount * 100.0f);
    printf("  %-12s %10s %10s %10s\n", "image", "PSNR (dB)", "gain (dB)", "time (ms)");
    printf("  %-12s %10.2f %10s %10.3f\n", "noisy", noisyPsnr, "-", noiseMs);
    printf("  %-12s %10.2f %+10.2f %10.3f\n", "box", boxPsnr, boxPsnr - noisyPsnr, boxMs);
    printf("  %-12s %10.2f %+10.2f %10.3f\n", "gauss", gaussPsnr, gaussPsnr - noisyPsnr, gaussMs);
    printf("  Best filter: %s\n", gaussPsnr > boxPsnr ? "gauss" : "box");

    // copy the results back to the host and save them
    npp::ImageCPU_8u_C1 hostNoisy(deviceNoisy.size());
    npp::ImageCPU_8u_C1 hostBox(deviceBox.size());
    npp::ImageCPU_8u_C1 hostGauss(deviceGauss.size());
    copyToHost(deviceNoisy, hostNoisy);
    copyToHost(deviceBox, hostBox);
    copyToHost(deviceGauss, hostGauss);

    std::string prefix = outputPrefix + (noiseType == GAUSSIAN ? "_gaussian" : "_saltpepper");
    npp::saveImage(prefix + "_noisy.pgm", hostNoisy);
    npp::saveImage(prefix + "_box.pgm", hostBox);
    npp::saveImage(prefix + "_gauss.pgm", hostGauss);
    printf("  Saved noisy and filtered images to %s_*.pgm\n", prefix.c_str());
  }

  cudaFree(devicePsnrBuffer);
  cudaFree(devicePsnr);
}

int main(int argc, char **argv)
{
  // read command line arguments
  float sigma = 20.0f;
  float fraction = 0.05f;
  std::string inputFile = "../common/data/Lena.pgm";
  unsigned int seed = (unsigned int)time(NULL);

  if (argc >= 2)
  {
    sigma = (float)atof(argv[1]);
  }
  if (argc >= 3)
  {
    fraction = (float)atof(argv[2]);
  }
  if (argc >= 4)
  {
    inputFile = argv[3];
  }
  if (argc >= 5)
  {
    seed = (unsigned int)strtoul(argv[4], NULL, 10);
  }

  // validate command line arguments
  if (sigma < 0.0f)
  {
    printf("Warning: Noise sigma can't be negative\n");
    printf("The noise sigma will be set to 0\n");
    sigma = 0.0f;
  }
  if (fraction < 0.0f || fraction > 1.0f)
  {
    fraction = fminf(fmaxf(fraction, 0.0f), 1.0f);
    printf("Warning: Salt-and-pepper fraction must be between 0 and 1\n");
    printf("The fraction will be set to %g\n", fraction);
  }

  // Printing out some cuda properties to see what device we're on
  cudaDeviceProp prop;
  checkCudaErrors(cudaSetDevice(0));
  checkCudaErrors(cudaGetDeviceProperties(&prop, 0));
  const NppLibraryVersion *nppVersion = nppGetLibVersion();
  printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
  printf("NPP version %d.%d.%d\n", nppVersion->major, nppVersion->minor, nppVersion->build);

  try
  {
    // load the image with the boxFilterNPP helpers and upload it to the GPU
    npp::ImageCPU_8u_C1 hostClean;
    npp::loadImage(inputFile, hostClean);
    npp::ImageNPP_8u_C1 deviceClean(hostClean);
    int width = deviceClean.width();
    int height = deviceClean.height();
    printf("Input: %s (%d x %d)\n", inputFile.c_str(), width, height);
    printf("Seed: %u\n", seed);

    // output file names: output/<image>_s<sigma>_p<fraction>_...
    mkdir("output", 0755);
    std::string base = inputFile.substr(inputFile.find_last_of('/') + 1);
    base = base.substr(0, base.rfind('.'));
    char settings[64];
    snprintf(settings, sizeof(settings), "_s%g_p%g", sigma, fraction);
    // output prefix for saving denoised images
    std::string outputPrefix = "output/" + base + settings;

    // cuRAND: one state per pixel
    curandState_t *deviceStates;
    checkCudaErrors(cudaMalloc((void **)&deviceStates, (size_t)width * height * sizeof(curandState_t)));
    dim3 block(BLOCK_X, BLOCK_Y);
    dim3 grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y);

    cudaEvent_t start_time = get_time();
    initStates<<<grid, block>>>(seed, deviceStates, width, height);
    checkCudaErrors(cudaGetLastError());
    float initMs = synch_and_end(start_time);
    printf("cuRAND state setup for %d pixels: %.3f ms\n", width * height, initMs);

    // WARM UP RUN without printing timings so we dont have latency from gpu lazy load
    runDenoise(GAUSSIAN, sigma, deviceStates, deviceClean, outputPrefix, false);

    runDenoise(GAUSSIAN, sigma, deviceStates, deviceClean, outputPrefix);
    runDenoise(SALT_PEPPER, fraction, deviceStates, deviceClean, outputPrefix);

    cudaFree(deviceStates);
  }
  catch (npp::Exception &e)
  {
    std::cerr << "NPP exception: " << e << std::endl;
    return EXIT_FAILURE;
  }

  // all the NPP images are freed at the end of the try block, so it's safe to reset now
  cudaDeviceReset();
  return EXIT_SUCCESS;
}
