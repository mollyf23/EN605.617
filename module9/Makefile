NPP_COMMON := ../module8/common
INCLUDES   := -I$(NPP_COMMON)/UtilNPP -I$(NPP_COMMON)/FreeImage/include -I../common/inc
LIBRARIES  := -L$(NPP_COMMON)/FreeImage/lib/linux/x86_64 -lfreeimage -lcurand -lnppif -lnppist -lnppidei -lnppisu -lnppc

all: assignment.exe

assignment.exe: assignment.cu
	nvcc -arch=native $(INCLUDES) assignment.cu -o assignment.exe $(LIBRARIES)

clean:
	rm -f assignment.exe
	rm -rf output
