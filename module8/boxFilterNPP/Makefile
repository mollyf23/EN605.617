# Simplified for CUDA 13: the original sample Makefile linked -lnppi_static and
# targeted compute_20, neither of which exist anymore. See git history for it.
INCLUDES  := -I../../common/inc -I../common/UtilNPP -I../common/FreeImage/include
LIBRARIES := -L../common/FreeImage/lib/linux/x86_64 -lfreeimage -lnppif -lnppisu -lnppc

all: boxFilterNPP

boxFilterNPP: boxFilterNPP.cpp
	nvcc -arch=native $(INCLUDES) boxFilterNPP.cpp -o boxFilterNPP $(LIBRARIES)

run: boxFilterNPP
	./boxFilterNPP -input=../../common/data/Lena.pgm -output=Lena_boxFilter.pgm

clean:
	rm -f boxFilterNPP Lena_boxFilter.pgm
