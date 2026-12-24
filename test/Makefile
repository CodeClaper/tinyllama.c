CC      = gcc
ARCH    ?= $(shell uname -m)
UNAME_S := $(shell uname -s)
CFLAGS  = -O0 -g -Wall -pthread -Ic
ifneq (,$(filter x86_64 i386 i686,$(ARCH)))
	CFLAGS += -msse4.1
endif
ifeq ($(UNAME_S),Darwin)
	CC = clang
endif
LDFLAGS = -lpthread
SRC_DIR  = ../src

# CUDA GPU backend test (optional).  Build with: GPU=1 make
GPU_TESTS =
ifdef GPU
	NVCC ?= $(shell command -v nvcc 2>/dev/null)
	ifeq ($(NVCC),)
		$(error GPU=1 requested but nvcc was not found in PATH)
	endif
	CUDA_HOME ?= $(abspath $(NVCC)/../..)
	CUDA_LIB ?= $(if $(wildcard $(CUDA_HOME)/lib64),$(CUDA_HOME)/lib64,$(CUDA_HOME)/lib)
	NVCCFLAGS = -O3 -arch=native --std=c++17
	CFLAGS += -D GPU_BUILD -I$(CUDA_HOME)/include
	LDFLAGS += -L$(CUDA_LIB) -lcudart -lstdc++
	GPU_TESTS += test_gpu
	GPU_LINK  += gpu.o gpu_op.o
endif

# Metal backend test (optional, macOS only).  Build with: METAL=1 make
METAL_TESTS =
ifdef METAL
	ifeq ($(UNAME_S),Linux)
		$(error METAL=1 requires macOS)
	endif
	ifdef GPU
		$(error GPU=1 and METAL=1 are mutually exclusive)
	endif
	CFLAGS += -D METAL_BUILD
	LDFLAGS += -framework Metal -framework Foundation
	METAL_TESTS += test_metal
	METAL_LINK  += metal.o metal_op.o
endif

all: test_pthreads test_utils test_qwen25 test_qwen35 $(GPU_TESTS) $(METAL_TESTS)

test_pthreads: c/test_pthreads.c pthreads.o slog.o utils.o mm.o asctx.o
	$(CC) $(CFLAGS) -I$(SRC_DIR) $^ -o $@ $(LDFLAGS)

pthreads.o: $(SRC_DIR)/pthreads.c $(SRC_DIR)/pthreads.h $(SRC_DIR)/slog.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/pthreads.c -o $@

slog.o: $(SRC_DIR)/slog.c $(SRC_DIR)/slog.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/slog.c -o $@

utils.o: $(SRC_DIR)/utils.c $(SRC_DIR)/utils.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/utils.c -o $@

mm.o: $(SRC_DIR)/mm.c $(SRC_DIR)/mm.h $(SRC_DIR)/def.h $(SRC_DIR)/asctx.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/mm.c -o $@

asctx.o: $(SRC_DIR)/asctx.c $(SRC_DIR)/asctx.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/asctx.c -o $@

graph.o: $(SRC_DIR)/graph.c $(SRC_DIR)/graph.h $(SRC_DIR)/def.h $(SRC_DIR)/kvcache.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/graph.c -o $@

kvcache.o: $(SRC_DIR)/kvcache.c $(SRC_DIR)/kvcache.h $(SRC_DIR)/def.h $(SRC_DIR)/rax.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/kvcache.c -o $@

rax.o: $(SRC_DIR)/rax.c $(SRC_DIR)/rax.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/rax.c -o $@

test_utils: c/test_utils.c utils.o slog.o mm.o asctx.o
	$(CC) $(CFLAGS) -I$(SRC_DIR) $^ -o $@ $(LDFLAGS) -lm

tool.o: $(SRC_DIR)/tool.c $(SRC_DIR)/tool.h $(SRC_DIR)/def.h $(SRC_DIR)/mm.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/tool.c -o $@

qwen25.o: $(SRC_DIR)/model/qwen25.c $(SRC_DIR)/model/model.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/model/qwen25.c -o $@

qwen35.o: $(SRC_DIR)/model/qwen35.c $(SRC_DIR)/model/model.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/model/qwen35.c -o $@

qwen4exp.o: $(SRC_DIR)/model/qwen4exp.c $(SRC_DIR)/model/model.h $(SRC_DIR)/def.h $(SRC_DIR)/tool.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/model/qwen4exp.c -o $@

core.o: $(SRC_DIR)/core.c $(SRC_DIR)/core.h $(SRC_DIR)/def.h $(SRC_DIR)/model/model.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/core.c -o $@

quants.o: $(SRC_DIR)/quants.c $(SRC_DIR)/quants.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/quants.c -o $@

cpu.o: $(SRC_DIR)/backend/cpu/cpu.c $(SRC_DIR)/backend/cpu/cpu.h $(SRC_DIR)/backend/cpu/cpu_arm.c $(SRC_DIR)/backend/cpu/cpu_x86.c $(SRC_DIR)/def.h $(SRC_DIR)/quants.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/backend/cpu/cpu.c -o $@

cpu_op.o: $(SRC_DIR)/backend/cpu/cpu_op.c $(SRC_DIR)/backend/cpu/cpu_op.h $(SRC_DIR)/def.h $(SRC_DIR)/core.h $(SRC_DIR)/kvcache.h $(SRC_DIR)/mm.h $(SRC_DIR)/slog.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/backend/cpu/cpu_op.c -o $@

llama.o: $(SRC_DIR)/model/llama.c $(SRC_DIR)/model/model.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/model/llama.c -o $@

deepseek.o: $(SRC_DIR)/model/deepseek.c $(SRC_DIR)/model/model.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/model/deepseek.c -o $@

falcon.o: $(SRC_DIR)/model/falcon.c $(SRC_DIR)/model/model.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/model/falcon.c -o $@

falcon_h1.o: $(SRC_DIR)/model/falcon_h1.c $(SRC_DIR)/model/model.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/model/falcon_h1.c -o $@

gemma3.o: $(SRC_DIR)/model/gemma3.c $(SRC_DIR)/model/model.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/model/gemma3.c -o $@

inkling2.o: $(SRC_DIR)/model/inkling2.c $(SRC_DIR)/model/model.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/model/inkling2.c -o $@

tokenizer.o: $(SRC_DIR)/tokenizer.c $(SRC_DIR)/tokenizer.h $(SRC_DIR)/def.h $(SRC_DIR)/core.h
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $(SRC_DIR)/tokenizer.c -o $@

test_qwen25: c/test_qwen25.c qwen25.o qwen35.o qwen4exp.o llama.o deepseek.o falcon.o falcon_h1.o gemma3.o inkling2.o core.o quants.o cpu.o cpu_op.o pthreads.o mm.o asctx.o slog.o utils.o graph.o kvcache.o rax.o tokenizer.o tool.o $(GPU_LINK) $(METAL_LINK)
	$(CC) $(CFLAGS) -I$(SRC_DIR) $^ -o $@ $(LDFLAGS) -lm

test_qwen35: c/test_qwen35.c qwen25.o qwen35.o qwen4exp.o llama.o deepseek.o falcon.o falcon_h1.o gemma3.o inkling2.o core.o quants.o cpu.o cpu_op.o pthreads.o mm.o asctx.o slog.o utils.o graph.o kvcache.o rax.o tokenizer.o tool.o $(GPU_LINK) $(METAL_LINK)
	$(CC) $(CFLAGS) -I$(SRC_DIR) $^ -o $@ $(LDFLAGS) -lm

gpu.o: $(SRC_DIR)/backend/gpu/gpu.cu $(SRC_DIR)/backend/gpu/gpu.h $(SRC_DIR)/def.h
	$(NVCC) $(NVCCFLAGS) -c $(SRC_DIR)/backend/gpu/gpu.cu -o $@

gpu_op.o: $(SRC_DIR)/backend/gpu/gpu_op.cu $(SRC_DIR)/backend/gpu/gpu_op.h \
          $(SRC_DIR)/backend/gpu/gpu.h $(SRC_DIR)/def.h
	$(NVCC) $(NVCCFLAGS) -c $(SRC_DIR)/backend/gpu/gpu_op.cu -o $@

test_gpu: c/test_gpu.c gpu.o quants.o slog.o utils.o mm.o asctx.o
	$(CC) $(CFLAGS) -I$(SRC_DIR) $^ -o $@ $(LDFLAGS) -lm

$(SRC_DIR)/backend/metal/metal_msl.h: $(SRC_DIR)/backend/metal/metal.metal
	@echo "  GEN $@"
	@printf '/* Generated from metal.metal - do not edit. */\n#ifndef __METAL_MSL_H__\n#define __METAL_MSL_H__\nstatic const char *metal_msl =\n' > $@
	@sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/^/"/' -e 's/$$/\\n"/' $(SRC_DIR)/backend/metal/metal.metal >> $@
	@printf ';\n#endif /* __METAL_MSL_H__ */\n' >> $@

metal.o: $(SRC_DIR)/backend/metal/metal.m $(SRC_DIR)/backend/metal/metal.h $(SRC_DIR)/backend/metal/metal_internal.h $(SRC_DIR)/backend/metal/metal_msl.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -fobjc-arc -I$(SRC_DIR) -c $(SRC_DIR)/backend/metal/metal.m -o $@

metal_op.o: $(SRC_DIR)/backend/metal/metal_op.m $(SRC_DIR)/backend/metal/metal_op.h $(SRC_DIR)/backend/metal/metal.h $(SRC_DIR)/backend/metal/metal_internal.h $(SRC_DIR)/backend/metal/metal_msl.h $(SRC_DIR)/def.h
	$(CC) $(CFLAGS) -fobjc-arc -I$(SRC_DIR) -c $(SRC_DIR)/backend/metal/metal_op.m -o $@

test_metal: c/test_metal.c metal.o quants.o slog.o utils.o mm.o asctx.o
	$(CC) $(CFLAGS) -I$(SRC_DIR) $^ -o $@ $(LDFLAGS) -lm

.PHONY: all check clean

check: test_pthreads test_utils test_qwen25 test_qwen35 $(GPU_TESTS) $(METAL_TESTS)
	./test_pthreads
	./test_utils
	./test_qwen25
	./test_qwen35
ifdef GPU
	./test_gpu
endif
ifdef METAL
	./test_metal
endif

clean:
	rm -f test_pthreads test_qwen25 test_qwen35 gpu.o test_gpu metal.o test_metal *.o
