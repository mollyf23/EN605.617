INCLUDES  := -I. -I../common/inc
LIBRARIES := -lcurand -lcufft

# Only the parts of the Computer Graphics geometry library that
# cg::VertexAndNormal depends o
GEOMETRY_SRC := geometry/types.cpp geometry/point3.cpp \
                geometry/vector3.cpp geometry/hpoint3.cpp

all: terrain.exe

terrain.exe: main.cu terrain.cu terrain.cuh $(GEOMETRY_SRC)
	nvcc -arch=native -std=c++17 $(INCLUDES) main.cu terrain.cu $(GEOMETRY_SRC) -o terrain.exe $(LIBRARIES)

clean:
	rm -f terrain.exe *.pgm
