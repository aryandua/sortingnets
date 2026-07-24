NVCC ?= nvcc
TARGETS := gpu_search gpu_search_n13 gpu_search_n15 gpu_search_n16 \
	gpu_search_n17 gpu_search_n18 gpu_search_n19 gpu_search_n20 \
	gpu_parent_walk_n14 gpu_parent_walk_n15 \
	gpu_parent_walk_n16 gpu_parent_walk_n17

NVCCFLAGS ?= -O3 -std=c++17 -lineinfo
ARCH ?= sm_80

.PHONY: all clean test

all: $(TARGETS)

gpu_search: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@

gpu_search_n13: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=13 -DSORTINGNET_LENGTH=44 $< -o $@

gpu_search_n15: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=15 -DSORTINGNET_LENGTH=55 $< -o $@

gpu_search_n16: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=16 -DSORTINGNET_LENGTH=59 $< -o $@

gpu_search_n17: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=17 -DSORTINGNET_LENGTH=70 $< -o $@

gpu_search_n18: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=18 -DSORTINGNET_LENGTH=76 $< -o $@

gpu_search_n19: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=19 -DSORTINGNET_LENGTH=84 $< -o $@

gpu_search_n20: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=20 -DSORTINGNET_LENGTH=90 $< -o $@

gpu_parent_walk_n14: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=14 -DSORTINGNET_LENGTH=51 $< -o $@

gpu_parent_walk_n15: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=15 -DSORTINGNET_LENGTH=56 $< -o $@

gpu_parent_walk_n16: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=16 -DSORTINGNET_LENGTH=60 $< -o $@

gpu_parent_walk_n17: gpu_search.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) \
		-DSORTINGNET_INPUTS=17 -DSORTINGNET_LENGTH=71 $< -o $@

test:
	python3 -m unittest -v test_verifier.py

clean:
	rm -f $(TARGETS)
