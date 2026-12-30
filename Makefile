CXX ?= c++
# x86 needs this for AVX2 and FMA. 64-bit ARM always has NEON and FMA.
NATIVE := $(if $(filter x86_64,$(shell uname -m)),-march=native)
CXXFLAGS ?= -std=c++17 -O3 $(NATIVE) -Wall -Wextra -Werror

vecstore/walk.so: vecstore/walk.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $< -o $@
