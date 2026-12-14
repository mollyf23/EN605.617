# Host C++ (scene graph, shaders, geometry) is compiled with g++.
# CUDA (.cu) files are compiled with nvcc, and nvcc does the final link.

TARGET := terrain.exe
BUILD  := build

CXX  := g++
NVCC := nvcc

DEFINES := -DBUILD_LINUX -DGL_GLEXT_PROTOTYPES -DGL_SILENCE_DEPRECATION \
           -DSRC_ROOT=$(CURDIR)/

INCLUDES := -I. -Iinclude -Iimgui -Iimgui/backends

CUDA_HELPERS := -Xcompiler -idirafter -Xcompiler ../common/inc

CXXFLAGS  := -std=c++20 -O2 -Wall -MMD -MP $(DEFINES) $(INCLUDES)
NVCCFLAGS := -std=c++17 -O2 -arch=native -MMD -MP $(DEFINES) $(INCLUDES) $(CUDA_HELPERS)

# SDL3 ships as a prebuilt
# The rpath bakes the library location into the executable 
SDL_DIR := lib/linux/SDL3
LDFLAGS := -L$(SDL_DIR) -Xlinker -rpath -Xlinker '$$ORIGIN/$(SDL_DIR)'
LDLIBS  := -lSDL3 -lGL -lcurand -lcufft

CU_SRC  := main.cu terrain.cu
CPP_SRC := $(wildcard geometry/*.cpp scene/*.cpp shader_support/*.cpp \
                      common/*.cpp filesystem_support/*.cpp shaders/*.cpp \
                      imgui/*.cpp imgui/backends/*.cpp)

OBJS := $(addprefix $(BUILD)/,$(CPP_SRC:=.o) $(CU_SRC:=.o))
DEPS := $(OBJS:.o=.d)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) -arch=native $^ -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD)/%.cpp.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.cu.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# cleans up build artifacts and the pgm files
clean:
	rm -rf $(BUILD) $(TARGET) *.pgm

# Mark targets that are not real files as phony to avoid conflicts with files of the same name.
.PHONY: all clean

# Header dependency tracking
-include $(DEPS)
