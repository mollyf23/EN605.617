//    Kernel pipeline on sub-buffers. One main buffer is split into N sub-buffers.
//    Each sub-buffer gets its own kernel object (chosen from the kernels in subbuffer_ops.cl),
//    so different regions of the same buffer are processed by different
//    float4 operations.

// args:
// --platform n
// --useMap
// --subBuffers n (default 4)
// --elements n (default 128)
// --ops op1,op2,... : list of ops, one per sub-buffer. Valid ops are square, add, clamp, scale.
// if no ops are given it will just cycle through the four ops 

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "info.hpp"

#define DEFAULT_PLATFORM 0
#define DEFAULT_USE_MAP false
#define DEFAULT_SUB_BUFFERS 4
#define DEFAULT_ELEMENTS 128

#define KERNEL_FILE "subbuffer_ops.cl"

// Types
enum Op
{
    OP_SQUARE,
    OP_ADD,
    OP_CLAMP,
    OP_SCALE
};

struct Config
{
    int platform = DEFAULT_PLATFORM;
    bool useMap = DEFAULT_USE_MAP;
    int numSubBuffers = DEFAULT_SUB_BUFFERS;
    int elemsPerSub = DEFAULT_ELEMENTS;
    std::vector<Op> ops; // one entry per sub-buffer

    // kernel arguments for the ops that take them
    float addValue = 10.0f;
    float clampLo = 0.0f;
    float clampHi = 20.0f;
    float scaleFactor = 0.5f;
};

// Error handling (from simple.cpp)

inline void
checkErr(cl_int err, const char *name)
{
    if (err != CL_SUCCESS)
    {
        std::cerr << "ERROR: " << name << " (" << err << ")" << std::endl;
        exit(EXIT_FAILURE);
    }
}

// Command line parsing
// Turn a string like "square,add,clamp" into a list of Ops.
std::vector<Op> parseOps(const std::string &list)
{
    std::vector<Op> ops;
    for (std::size_t start = 0, end = 0; end != std::string::npos; start = end + 1)
    {
        end = list.find(',', start);
        std::string token = list.substr(start, end - start);

        if (!token.compare("square"))
        {
            ops.push_back(OP_SQUARE);
        }
        else if (!token.compare("add"))
        {
            ops.push_back(OP_ADD);
        }
        else if (!token.compare("clamp"))
        {
            ops.push_back(OP_CLAMP);
        }
        else if (!token.compare("scale"))
        {
            ops.push_back(OP_SCALE);
        }
        else
        {
            std::cerr << "Error: unknown op '" << token << "'" << std::endl;
            std::cerr << "Valid ops are: square, add, clamp, scale" << std::endl;
            ops.clear();
            break;
        }
    }
    return ops;
}

// Map an Op to the kernel function name in subbuffer_ops.cl.
const char *kernelNameForOp(Op op)
{
    switch (op)
    {
    case OP_SQUARE:
        return "square_op";
    case OP_ADD:
        return "add_scalar_op";
    case OP_CLAMP:
        return "clamp_op";
    case OP_SCALE:
        return "scale_op";
    default:
        return "";
    }
}

void printUsage()
{
    std::cout << "usage: --platform n --useMap --subBuffers n --elements n "
                 "--ops square,add,clamp,scale"
              << std::endl;
}

// Returns false if there was a problem parsing the args
// and prints usage info. Otherwise fills in cfg and returns true.
bool parseArgs(int argc, char **argv, Config &cfg)
{
    for (int i = 1; i < argc; i++)
    {
        std::string input(argv[i]);

        if (!input.compare("--platform"))
        {
            input = std::string(argv[++i]);
            std::istringstream buffer(input);
            buffer >> cfg.platform;
        }
        else if (!input.compare("--useMap"))
        {
            cfg.useMap = true;
        }
        else if (!input.compare("--subBuffers"))
        {
            input = std::string(argv[++i]);
            std::istringstream buffer(input);
            buffer >> cfg.numSubBuffers;
            if (cfg.numSubBuffers <= 0)
            {
                std::cerr << "Error: number of sub-buffers must be positive" << std::endl;
                return false;
            }
        }
        else if (!input.compare("--elements"))
        {
            input = std::string(argv[++i]);
            std::istringstream buffer(input);
            buffer >> cfg.elemsPerSub;
            if (cfg.elemsPerSub <= 0)
            {
                std::cerr << "Error: number of elements per sub-buffer must be positive" << std::endl;
                return false;
            }
            // check that the number of elements is a multiple of 4 (for float4)
            if (cfg.elemsPerSub % 4 != 0)
            {
                std::cerr << "Error: number of elements must be a multiple of 4" << std::endl;
                return false;
            }
        }
        else if (!input.compare("--ops"))
        {
            input = std::string(argv[++i]);
            cfg.ops = parseOps(input);

            // if ops gets cleared here then there was an error parsing the list
            if ((int)cfg.ops.size() == 0)
            {
                printUsage();
                return false;
            }
        }
        else
        {
            printUsage();
            return false;
        }
    }

    // if no --ops were given, pick a default op for each sub-buffer
    if ((int)cfg.ops.size() == 0)
    {
        for (int i = 0; i < cfg.numSubBuffers; i++)
        {
            // cycle through the ops for each sub-buffer
            cfg.ops.push_back(static_cast<Op>(i % 4));
        }
    }
    else if ((int)cfg.ops.size() != cfg.numSubBuffers)
    {
        // if ops were given, there must be one per sub-buffer
        std::cerr << "Error: number of ops (" << cfg.ops.size()
                  << ") does not match number of sub-buffers ("
                  << cfg.numSubBuffers << ")" << std::endl;
        return false;
    }

    return true;
}

// OpenCL setup (from simple.cpp)

cl_platform_id selectPlatform(int platform)
{
    cl_int errNum;
    cl_uint numPlatforms;
    cl_platform_id *platformIDs;

    errNum = clGetPlatformIDs(0, NULL, &numPlatforms);
    checkErr(
        (errNum != CL_SUCCESS) ? errNum : (numPlatforms <= 0 ? -1 : CL_SUCCESS),
        "clGetPlatformIDs");

    platformIDs = (cl_platform_id *)alloca(
        sizeof(cl_platform_id) * numPlatforms);

    std::cout << "Number of platforms: \t" << numPlatforms << std::endl;

    errNum = clGetPlatformIDs(numPlatforms, platformIDs, NULL);
    checkErr(
        (errNum != CL_SUCCESS) ? errNum : (numPlatforms <= 0 ? -1 : CL_SUCCESS),
        "clGetPlatformIDs");

    DisplayPlatformInfo(
        platformIDs[platform],
        CL_PLATFORM_VENDOR,
        "CL_PLATFORM_VENDOR");

    return platformIDs[platform];
}

std::vector<cl_device_id> getDevices(cl_platform_id platform)
{
    cl_int errNum;
    cl_uint numDevices;

    errNum = clGetDeviceIDs(
        platform,
        CL_DEVICE_TYPE_ALL,
        0,
        NULL,
        &numDevices);
    if (errNum != CL_SUCCESS && errNum != CL_DEVICE_NOT_FOUND)
    {
        checkErr(errNum, "clGetDeviceIDs");
    }

    std::vector<cl_device_id> deviceIDs(numDevices);
    errNum = clGetDeviceIDs(
        platform,
        CL_DEVICE_TYPE_ALL,
        numDevices,
        &deviceIDs[0],
        NULL);
    checkErr(errNum, "clGetDeviceIDs");

    return deviceIDs;
}

cl_context createContext(cl_platform_id platform,
                         const std::vector<cl_device_id> &devices)
{
    cl_int errNum;

    cl_context_properties contextProperties[] =
        {
            CL_CONTEXT_PLATFORM,
            (cl_context_properties)platform,
            0};

    cl_context context = clCreateContext(
        contextProperties,
        devices.size(),
        &devices[0],
        NULL,
        NULL,
        &errNum);
    checkErr(errNum, "clCreateContext");

    return context;
}

cl_program buildProgram(cl_context context,
                        const std::vector<cl_device_id> &devices,
                        const char *fileName)
{
    cl_int errNum;

    std::ifstream srcFile(fileName);
    checkErr(srcFile.is_open() ? CL_SUCCESS : -1, fileName);

    std::string srcProg(
        std::istreambuf_iterator<char>(srcFile),
        (std::istreambuf_iterator<char>()));

    const char *src = srcProg.c_str();
    size_t length = srcProg.length();

    // Create program from source
    cl_program program = clCreateProgramWithSource(
        context,
        1,
        &src,
        &length,
        &errNum);
    checkErr(errNum, "clCreateProgramWithSource");

    // Build program
    errNum = clBuildProgram(
        program,
        devices.size(),
        &devices[0],
        "-I.",
        NULL,
        NULL);
    if (errNum != CL_SUCCESS)
    {
        // Determine the reason for the error
        char buildLog[16384];
        clGetProgramBuildInfo(
            program,
            devices[0],
            CL_PROGRAM_BUILD_LOG,
            sizeof(buildLog),
            buildLog,
            NULL);

        std::cerr << "Error in OpenCL C source: " << std::endl;
        std::cerr << buildLog;
        checkErr(errNum, "clBuildProgram");
    }

    return program;
}

// Buffers and sub-buffers

// Create one sub-buffer per region of mainBuffer - region must be a multiple of the device's CL_DEVICE_MEM_BASE_ADDR_ALIGN
std::vector<cl_mem> createSubBuffers(cl_mem mainBuffer,
                                     const Config &cfg)
{
    std::vector<cl_mem> subBuffers;
    for (int i = 0; i < cfg.numSubBuffers; i++)
    {
        cl_buffer_region region;
        region.origin = i * cfg.elemsPerSub * sizeof(float);
        region.size = cfg.elemsPerSub * sizeof(float);
        cl_int errNum;
        cl_mem subBuffer = clCreateSubBuffer(
            mainBuffer,
            CL_MEM_READ_WRITE,
            CL_BUFFER_CREATE_TYPE_REGION,
            &region,
            &errNum);
        checkErr(errNum, "clCreateSubBuffer");

        subBuffers.push_back(subBuffer);
    }
    return subBuffers;
}

// Create the kernel for the operation and set its arguments
// arg 0 is always the sub-buffer; the rest depend on the op
cl_kernel createKernelForOp(cl_program program,
                            Op op,
                            cl_mem subBuffer,
                            const Config &cfg)
{
    cl_kernel kernel = NULL;
    const char *kernelName = kernelNameForOp(op);
    cl_int errNum;
    kernel = clCreateKernel(program, kernelName, &errNum);
    checkErr(errNum, "clCreateKernel");
    errNum = clSetKernelArg(kernel, 0, sizeof(cl_mem), &subBuffer);
    switch (op)
    {
    case OP_ADD:
        errNum |= clSetKernelArg(kernel, 1, sizeof(float), &cfg.addValue);
        break;
    case OP_CLAMP:
        errNum |= clSetKernelArg(kernel, 1, sizeof(float), &cfg.clampLo);
        errNum |= clSetKernelArg(kernel, 2, sizeof(float), &cfg.clampHi);
        break;
    case OP_SCALE:
        errNum |= clSetKernelArg(kernel, 1, sizeof(float), &cfg.scaleFactor);
        break;
    default:
        break;
    }
    checkErr(errNum, "clSetKernelArg");
    return kernel;
}

// Enqueue every kernel on the queue and wait for them to finish
void runKernels(cl_command_queue queue,
                const std::vector<cl_kernel> &kernels,
                const Config &cfg)
{
    for (int i = 0; i < cfg.numSubBuffers; i++)
    {
        cl_kernel kernel = kernels[i];
        size_t globalWorkSize = cfg.elemsPerSub / 4; // float4
        cl_int errNum = clEnqueueNDRangeKernel(
            queue,
            kernel,
            1,
            NULL,
            &globalWorkSize,
            NULL,
            0,
            NULL,
            NULL);
        checkErr(errNum, "clEnqueueNDRangeKernel");
    }
    // Wait for all kernels to finish before reading back results
    clFinish(queue);
}

// Host <-> device transfer from simple.cpp

void writeInput(cl_command_queue queue, cl_mem mainBuffer,
                const float *data, size_t count, bool useMap)
{
    cl_int errNum;

    if (useMap)
    {
        cl_float *mapPtr = (cl_float *)clEnqueueMapBuffer(
            queue,
            mainBuffer,
            CL_TRUE,
            CL_MAP_WRITE,
            0,
            sizeof(cl_float) * count,
            0,
            NULL,
            NULL,
            &errNum);
        checkErr(errNum, "clEnqueueMapBuffer(..)");

        for (unsigned int i = 0; i < count; i++)
        {
            mapPtr[i] = data[i];
        }

        errNum = clEnqueueUnmapMemObject(
            queue,
            mainBuffer,
            mapPtr,
            0,
            NULL,
            NULL);
        checkErr(errNum, "clEnqueueUnmapMemObject(..)");
    }
    else
    {
        errNum = clEnqueueWriteBuffer(
            queue,
            mainBuffer,
            CL_TRUE,
            0,
            sizeof(float) * count,
            (void *)data,
            0,
            NULL,
            NULL);
        checkErr(errNum, "clEnqueueWriteBuffer(..)");
    }
}

void readOutput(cl_command_queue queue, cl_mem mainBuffer,
                float *data, size_t count, bool useMap)
{
    cl_int errNum;

    if (useMap)
    {
        cl_float *mapPtr = (cl_float *)clEnqueueMapBuffer(
            queue,
            mainBuffer,
            CL_TRUE,
            CL_MAP_READ,
            0,
            sizeof(cl_float) * count,
            0,
            NULL,
            NULL,
            &errNum);
        checkErr(errNum, "clEnqueueMapBuffer(..)");

        for (unsigned int i = 0; i < count; i++)
        {
            data[i] = mapPtr[i];
        }

        errNum = clEnqueueUnmapMemObject(
            queue,
            mainBuffer,
            mapPtr,
            0,
            NULL,
            NULL);
        checkErr(errNum, "clEnqueueUnmapMemObject(..)");

        clFinish(queue);
    }
    else
    {
        errNum = clEnqueueReadBuffer(
            queue,
            mainBuffer,
            CL_TRUE,
            0,
            sizeof(float) * count,
            (void *)data,
            0,
            NULL,
            NULL);
        checkErr(errNum, "clEnqueueReadBuffer(..)");
    }
}

// Print one row per sub-buffer (display loop from simple.cpp)
void printResults(const float *data, const Config &cfg)
{
    for (int i = 0; i < cfg.numSubBuffers; i++)
    {
        std::cout << kernelNameForOp(cfg.ops[i]) << ":";
        for (int elems = i * cfg.elemsPerSub; elems < (i + 1) * cfg.elemsPerSub; elems++)
        {
            std::cout << " " << data[elems];
        }
        std::cout << std::endl;
    }
}

///
//  Cleanup any created OpenCL resources
//
void Cleanup(cl_context context, cl_command_queue queue, cl_program program,
             std::vector<cl_kernel> &kernels,
             std::vector<cl_mem> &subBuffers, cl_mem mainBuffer)
{
    if (queue != 0)
        clReleaseCommandQueue(queue);

    for (const auto &kernel : kernels)
    {
        if (kernel != 0)
            clReleaseKernel(kernel);
    }

    for (const auto &subBuffer : subBuffers)
    {
        if (subBuffer != 0)
            clReleaseMemObject(subBuffer);
    }

    if (mainBuffer != 0)
        clReleaseMemObject(mainBuffer);

    if (program != 0)
        clReleaseProgram(program);

    if (context != 0)
        clReleaseContext(context);
}

// Round elems up so each sub-buffer's size is a multiple of the device's CL_DEVICE_MEM_BASE_ADDR_ALIGN
int alignElements(cl_device_id device, int elems)
{
    cl_uint alignBits;
    cl_int errNum = clGetDeviceInfo(
        device,
        CL_DEVICE_MEM_BASE_ADDR_ALIGN,
        sizeof(cl_uint),
        &alignBits,
        NULL);
    checkErr(errNum, "clGetDeviceInfo(CL_DEVICE_MEM_BASE_ADDR_ALIGN)");

    // convert bits to number of floats
    int alignElems = (alignBits / 8) / sizeof(float);
    std::cout << "Device alignment: " << alignBits << " bits ("
              << alignElems << " floats)" << std::endl;

    // round up to the next multiple of alignElems
    int aligned = ((elems + alignElems - 1) / alignElems) * alignElems;
    if (aligned != elems)
    {
        std::cout << "Adjusting elements per sub-buffer from " << elems
                  << " to " << aligned << std::endl;
    }
    return aligned;
}

int main(int argc, char **argv)
{
    cl_int errNum;
    Config cfg;

    std::cout << "Sub-buffer kernel pipeline" << std::endl;

    if (!parseArgs(argc, argv, cfg))
    {
        return EXIT_FAILURE;
    }

    // OpenCL setup
    cl_platform_id platform = selectPlatform(cfg.platform);
    std::vector<cl_device_id> devices = getDevices(platform);
    cl_context context = createContext(platform, devices);
    cl_program program = buildProgram(context, devices, KERNEL_FILE);

    // Use a single device/queue
    cl_device_id device = devices[0];
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &errNum);
    checkErr(errNum, "clCreateCommandQueue");

    // see if the number of elements per sub-buffer needs to be adjusted for alignment
    cfg.elemsPerSub = alignElements(device, cfg.elemsPerSub);

    // host data
    size_t totalElems = (size_t)cfg.numSubBuffers * cfg.elemsPerSub;
    std::vector<float> input(totalElems);
    std::vector<float> output(totalElems);
    for (size_t i = 0; i < totalElems; i++)
    {
        input[i] = (float)i;
    }

    // create main buffer and sub-buffers
    cl_mem mainBuffer = NULL;
    mainBuffer = clCreateBuffer(
        context,
        CL_MEM_READ_WRITE,
        sizeof(float) * totalElems,
        NULL,
        &errNum);
    checkErr(errNum, "clCreateBuffer");

    std::vector<cl_mem> subBuffers = createSubBuffers(mainBuffer, cfg);

    // one kernel per sub-buffer
    std::vector<cl_kernel> kernels;
    for (int i = 0; i < cfg.numSubBuffers; i++)
    {
        cl_kernel kernel = createKernelForOp(program, cfg.ops[i], subBuffers[i], cfg);
        kernels.push_back(kernel);
    }

    // run the pipeline - write input, run kernels, read output
    writeInput(queue, mainBuffer, input.data(), totalElems, cfg.useMap);
    runKernels(queue, kernels, cfg);
    readOutput(queue, mainBuffer, output.data(), totalElems, cfg.useMap);

    printResults(output.data(), cfg);

    // cleanup all OpenCL objects
    Cleanup(context, queue, program, kernels, subBuffers, mainBuffer);

    std::cout << "Program completed successfully" << std::endl;
    return 0;
}
