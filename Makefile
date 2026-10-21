# Сборка. На Polus при необходимости: make CXX=<компилятор>
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall

all: wave_seq

wave_seq: src/wave_seq.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f wave_seq

.PHONY: all clean
