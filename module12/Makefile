all: assignment.exe subbuffer_ops

assignment.exe: assignment.c
	gcc assignment.c -o assignment.exe

subbuffer_ops: subbuffer_ops.cpp subbuffer_ops.cl info.hpp
	g++ -std=c++11 subbuffer_ops.cpp -o subbuffer_ops -lOpenCL

clean:
	rm -f assignment.exe subbuffer_ops
