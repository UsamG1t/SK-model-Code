# Сборка. На Polus при необходимости: make CXX=<компилятор>
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall

all: wave_seq wave_vis

wave_seq: src/wave_seq.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# Копия программы со сбором данных для визуализации (этап 1В)
wave_vis: src/wave_vis.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f wave_seq wave_vis

.PHONY: all clean
