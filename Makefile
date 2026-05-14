# Build the GenPart polarisation scale-factor Python backend.
# Requires ROOT and root-config in PATH.

CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fPIC
ROOT_CFLAGS := $(shell root-config --cflags)
ROOT_LIBS := $(shell root-config --libs)

PACKAGE_DIR := genpart_polarisation_sf
SRC_DIR := $(PACKAGE_DIR)/src
INCLUDE_DIR := $(PACKAGE_DIR)/include
LIB_DIR := $(PACKAGE_DIR)/lib
TARGET := $(LIB_DIR)/libgenpart_polarisation_sf.so
SOURCES := $(SRC_DIR)/angles.cc $(SRC_DIR)/genpart_polarisation_sf.cxx

.PHONY: all clean test

all: $(TARGET)

$(TARGET): $(SOURCES) $(INCLUDE_DIR)/scale_factors.h
	mkdir -p $(LIB_DIR)
	$(CXX) $(CXXFLAGS) $(ROOT_CFLAGS) -I$(INCLUDE_DIR) -shared $(SOURCES) -o $@ $(ROOT_LIBS) -lPhysics

test: $(TARGET)
	python test_example.py

clean:
	rm -f $(TARGET)
