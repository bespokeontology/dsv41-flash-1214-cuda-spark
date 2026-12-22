# SPDX-License-Identifier: Apache-2.0
# Track 3: Pure-C++17 / CUDA Blackwell (sm_120 & sm_121a) Makefile for DeepSeek-V4.1-Flash-1214 WHT128-HLUT4
# Zero Python files anywhere. Dual-ISA host support: x86_64 (AVX2/SSE4.2) & aarch64 (NEON/CRC32).

SHELL         := /usr/bin/env bash
ROOT          := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
CXX           ?= g++
NVCC          ?= $(shell command -v nvcc 2>/dev/null || ls /usr/local/cuda-13.0/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null | head -n1)
CUOBJDUMP     ?= $(shell command -v cuobjdump 2>/dev/null || ls /usr/local/cuda-13.0/bin/cuobjdump /usr/local/cuda/bin/cuobjdump 2>/dev/null | head -n1)
HOST_ARCH     ?= $(shell $(CXX) -dumpmachine 2>/dev/null || uname -m)
CUDA_HOME     ?= $(shell if [ -n "$(NVCC)" ]; then dirname "$$(dirname "$(NVCC)")"; elif [ -d /usr/local/cuda-13.0 ]; then echo /usr/local/cuda-13.0; else echo /usr/local/cuda; fi)
ENABLE_CUDA   ?= $(if $(NVCC),1,0)
CUDA_ARCH     ?= sm_120

ISO_PACK_DIR  := iso-audit-pack
ISO_REC_DIR   := $(ISO_PACK_DIR)/receipts
ISO_ART_DIR   := $(ISO_PACK_DIR)/artifacts

PREFIX_MAP    := -ffile-prefix-map=$(ROOT)=. -fmacro-prefix-map=$(ROOT)=.
COMMON_FLAGS  := -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP) \
                 -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1 -pthread

ifneq ($(findstring aarch64,$(HOST_ARCH)),)
  ARCH_FLAGS := -march=armv8.2-a+crc+fp16
else ifneq ($(findstring x86_64,$(HOST_ARCH)),)
  ARCH_FLAGS := -msse4.2 -mavx2 -mfma
else
  ARCH_FLAGS :=
endif

OBJ_FLAGS     := -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP) -fPIE $(ARCH_FLAGS) -Isrc -Icuda -pthread
NVCCFLAGS     := -std=c++17 -O3 -lineinfo --ptxas-options=-v -arch=$(CUDA_ARCH) -Xcompiler "$(PREFIX_MAP) -fPIE -Wall -Wextra" -DDSV41_ENABLE_CUDA=1 -Isrc -Icuda

CUDA_TARGET_LIB := $(shell ls -d $(CUDA_HOME)/targets/*-linux/lib $(CUDA_HOME)/lib64 2>/dev/null | head -n1)
CUDA_TARGET_INC := $(shell ls -d $(CUDA_HOME)/targets/*-linux/include $(CUDA_HOME)/include 2>/dev/null | head -n1)
comma := ,

ifeq ($(ENABLE_CUDA),1)
  CUDA_CXXFLAGS := -DDSV41_ENABLE_CUDA=1 -I$(CUDA_HOME)/include $(if $(CUDA_TARGET_INC),-I$(CUDA_TARGET_INC),)
  CUDA_LDFLAGS  := -L$(CUDA_HOME)/lib64 $(if $(CUDA_TARGET_LIB),-L$(CUDA_TARGET_LIB) -Wl$(comma)-rpath$(comma)$(CUDA_TARGET_LIB),) -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart
  CUDA_OBJS     := build/dsv41_blackwell_kernels.o
else
  CUDA_CXXFLAGS := -DDSV41_ENABLE_CUDA=0
  CUDA_LDFLAGS  :=
  CUDA_OBJS     :=
endif

OFFLINE_ELFS := \
	--elf bin/dsv41_cuda_verify_gates \
	--elf bin/dsv41_sub_isa_verifier \
	--elf bin/dsv41_safetensors_param_verifier \
	--elf bin/california_statutory_verifier \
	--elf bin/iso_evidence_verifier \
	--elf bin/iso_release_gate \
	--elf bin/kolmogorov_dumitrescu_metrology_verifier \
	--elf bin/applied_ontology_kolmogorov_dumitrescu_verifier \
	--elf bin/iso_conformance_pdf \
	--elf bin/iso_svg_plates \
	--elf bin/ernie55_sanitize_session

.PHONY: all host cuda cuda-sm121a audit-ptx net-tools iso-tools california-audit iso-evidence clean

all: core net-tools iso-tools

host:
	$(MAKE) ENABLE_CUDA=0 core net-tools iso-tools

cuda:
	@test -n "$(NVCC)" || (echo "[ERR] nvcc not found; install cuda-toolkit-13-0" && exit 1)
	$(MAKE) ENABLE_CUDA=1 CUDA_ARCH=$(CUDA_ARCH) core net-tools iso-tools

cuda-sm121a:
	@test -n "$(NVCC)" || (echo "[ERR] nvcc not found" && exit 1)
	$(MAKE) ENABLE_CUDA=1 CUDA_ARCH=sm_121a build/dsv41_blackwell_kernels_sm121a.o

core: bin/dsv41_cuda_verify_gates bin_net/dsv41_cuda_fe

build/dsv41_blackwell_kernels.o: cuda/dsv41_blackwell_kernels.cu cuda/dsv41_blackwell_kernels.cuh src/dsv41_config.hpp
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/dsv41_blackwell_kernels_sm121a.o: cuda/dsv41_blackwell_kernels.cu cuda/dsv41_blackwell_kernels.cuh src/dsv41_config.hpp
	@mkdir -p build
	$(NVCC) -std=c++17 -O3 -lineinfo --ptxas-options=-v -arch=sm_121a -Xcompiler "$(PREFIX_MAP) -fPIE -Wall -Wextra" -DDSV41_ENABLE_CUDA=1 -Isrc -Icuda -c $< -o $@

build/dsv41_cuda_runtime.o: src/dsv41_cuda_runtime.cpp src/dsv41_cuda_runtime.hpp src/dsv41_config.hpp src/platform_simd.hpp cuda/dsv41_blackwell_kernels.cuh
	@mkdir -p build
	$(CXX) $(OBJ_FLAGS) $(CUDA_CXXFLAGS) -c $< -o $@

bin/dsv41_cuda_verify_gates: tools/dsv41_cuda_verify_gates.cpp build/dsv41_cuda_runtime.o $(CUDA_OBJS)
	@mkdir -p bin
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(CUDA_CXXFLAGS) -Isrc -Icuda $< build/dsv41_cuda_runtime.o $(CUDA_OBJS) $(CUDA_LDFLAGS) -o $@

bin_net/dsv41_cuda_fe: src/dsv41_cuda_fe.cpp build/dsv41_cuda_runtime.o $(CUDA_OBJS)
	@mkdir -p bin_net
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(CUDA_CXXFLAGS) -Isrc -Icuda $< build/dsv41_cuda_runtime.o $(CUDA_OBJS) $(CUDA_LDFLAGS) -o $@

net-tools: bin_net/dsv41_hf_pull

bin_net/dsv41_hf_pull: tools/net/dsv41_hf_pull.cpp src/dsv41_json.hpp
	@mkdir -p bin_net
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) -Isrc tools/net/dsv41_hf_pull.cpp -o $@

bin/california_statutory_verifier: tools/california_statutory_verifier.cpp
	@mkdir -p bin
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $< -o $@ -lz

iso-tools: bin/california_statutory_verifier
	@mkdir -p bin $(ISO_REC_DIR) $(ISO_ART_DIR)
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) -Isrc tools/dsv41_sub_isa_verifier.cpp -o bin/dsv41_sub_isa_verifier
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) -Isrc tools/dsv41_safetensors_param_verifier.cpp -o bin/dsv41_safetensors_param_verifier
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) -Isrc tools/iso_evidence_verifier.cpp -o bin/iso_evidence_verifier
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) tools/kolmogorov_dumitrescu_metrology_verifier.cpp -o bin/kolmogorov_dumitrescu_metrology_verifier
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) tools/applied_ontology_kolmogorov_dumitrescu_verifier.cpp -o bin/applied_ontology_kolmogorov_dumitrescu_verifier
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) tools/iso_conformance_pdf.cpp -o bin/iso_conformance_pdf
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) tools/iso_svg_plates.cpp -o bin/iso_svg_plates
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) tools/iso_release_gate.cpp -o bin/iso_release_gate
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) tools/ernie55_sanitize_session.cpp -o bin/ernie55_sanitize_session

audit-ptx: cuda
	@test "$$(find . -maxdepth 4 -name '*.py' | wc -l)" -eq 0
	@$(CUOBJDUMP) --dump-resource-usage bin/dsv41_cuda_verify_gates | tee build/ptx_resource_usage.txt
	@! grep -E "stack frame|spill stores|spill loads" build/ptx_resource_usage.txt | grep -v "0 bytes"
	@! $(CUOBJDUMP) -ptx bin/dsv41_cuda_verify_gates | grep -E "\b(sinf|cosf|__sinf|__cosf)\b"
	@echo "[PASS] audit-ptx: 0 .py files, 0 stack frame, 0 spills, 0 device sinf/cosf"

california-audit: bin/california_statutory_verifier
	@mkdir -p $(ISO_REC_DIR)
	./bin/california_statutory_verifier \
		--doc $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--iso-receipt $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--dhf-zip $(ISO_PACK_DIR)/dhf/dsh-session-dsv41-1214-wave11-stage-e-sanitized.zip \
		--require-dhf-zip \
		--json $(ISO_REC_DIR)/california_statutory_conformity_receipt.json

iso-evidence: core iso-tools
	@OVERLAY_ARG=""; \
	if [ -f "$(ISO_ART_DIR)/applied_ontology_overlay.safetensors" ]; then \
		OVERLAY_ARG="--overlay $(ISO_ART_DIR)/applied_ontology_overlay.safetensors"; \
	fi; \
	LOGITS_ARG=""; \
	if [ -f "$(ISO_ART_DIR)/stage_d_real_logits.bin" ]; then \
		LOGITS_ARG="--real-logits $(ISO_ART_DIR)/stage_d_real_logits.bin"; \
	fi; \
	./bin/dsv41_sub_isa_verifier --self-test-sub-isa $$OVERLAY_ARG $$LOGITS_ARG \
		--json $(ISO_REC_DIR)/sub_isa_invariant_receipt.json
	./bin/applied_ontology_kolmogorov_dumitrescu_verifier \
		--json $(ISO_REC_DIR)/applied_ontology_stage_d_receipt.json
	@if [ -f "$(ISO_ART_DIR)/stage_d_real_logits.bin" ]; then \
		./bin/kolmogorov_dumitrescu_metrology_verifier --self-test \
			--real-logits "$(ISO_ART_DIR)/stage_d_real_logits.bin" --require-real-logits \
			--sub-isa-receipt $(ISO_REC_DIR)/sub_isa_invariant_receipt.json \
			--max-kld 0.0005 --min-top1 0.995 \
			--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json; \
	else \
		./bin/kolmogorov_dumitrescu_metrology_verifier --self-test \
			--sub-isa-receipt $(ISO_REC_DIR)/sub_isa_invariant_receipt.json \
			--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json; \
	fi
	./bin/iso_conformance_pdf --self-test --pages 4 --verify-zero-pii \
		--out $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf
	./bin/iso_svg_plates --out-dir $(ISO_ART_DIR)
	@for svg in $(ISO_ART_DIR)/*.svg; do \
		[ -f "$$svg" ] || continue; \
		./bin/california_statutory_verifier \
			--stamp-sb942-svg "$$svg" \
			--system "bespoke-ontology-dsv41-blackwell-plate" \
			--version "v1.3.0-wave11-1214-blackwell-tp3-ring-224g" \
			--timestamp "2026-12-19T00:00:00Z"; \
		./bin/california_statutory_verifier --verify-sb942 "$$svg"; \
	done
	./bin/iso_evidence_verifier --self-test \
		$(OFFLINE_ELFS) \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	$(MAKE) california-audit
	@ALL_PACK_HASH=""; \
	for f in $$(find $(ISO_PACK_DIR) -type f \
		! -name "SHA512SUMS.txt" \
		! -name "SHA512SUMS.txt.slhdsa" \
		! -name "iso_technical_evidence_receipt.json" \
		! -name "cyclonedx_1_5_minimal_soup.json" | sort); do \
		ALL_PACK_HASH="$$ALL_PACK_HASH --hash-file $$f"; \
	done; \
	./bin/iso_evidence_verifier --self-test \
		$(OFFLINE_ELFS) \
		--hash-file tools/california_statutory_verifier.cpp \
		--hash-file tools/dsv41_sub_isa_verifier.cpp \
		$$ALL_PACK_HASH \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	cp -a $(ISO_REC_DIR)/SHA512SUMS.txt $(ISO_PACK_DIR)/SHA512SUMS.txt
	cp -a $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa $(ISO_PACK_DIR)/SHA512SUMS.txt.slhdsa
	@UNSIGNED=0; \
	for f in $$(find $(ISO_PACK_DIR) -type f ! -name "SHA512SUMS.txt" ! -name "SHA512SUMS.txt.slhdsa" | sort); do \
		bn="$$(basename "$$f")"; \
		if ! grep -Fq "  $$bn" $(ISO_REC_DIR)/SHA512SUMS.txt; then \
			echo "[ISO-EVIDENCE] UNSIGNED: $$f"; UNSIGNED=$$((UNSIGNED + 1)); \
		fi; \
	done; \
	echo "[ISO-EVIDENCE] iso-audit-pack UNSIGNED_COUNT=$$UNSIGNED"; \
	test "$$UNSIGNED" -eq 0

clean:
	rm -rf build bin bin_net
