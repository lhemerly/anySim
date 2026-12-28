BLOOD ?= blood
GLSLC ?= glslc
.DELETE_ON_ERROR:
COMPUTE := $(wildcard shaders/*.comp)
MODULES := $(patsubst shaders/%.comp,build/%.spv,$(COMPUTE)) build/pace.spv
SOURCES := workspace.blood package.blood main.blood $(wildcard src/*.blood src/*/*.blood)
EXAMPLE := examples/native/package.blood examples/native/main.blood
VALIDATION_PREFIX ?= $(HOME)/.cache/anysim/validation/usr
VALIDATION_DIR := $(VALIDATION_PREFIX)/share/vulkan/explicit_layer.d
ifneq (,$(wildcard $(VALIDATION_DIR)/VkLayer_khronos_validation.json))
validate: export VK_LAYER_PATH := $(VALIDATION_DIR)
validate: export LD_LIBRARY_PATH := $(VALIDATION_PREFIX)/lib:$(LD_LIBRARY_PATH)
endif

.PHONY: all shaders check test validate bench example sanitize dist comparison-dist
all: build/anysim
shaders: $(MODULES)
build:
	mkdir -p build
build/%.spv: shaders/%.comp $(wildcard shaders/*.glsl) | build
	$(GLSLC) --target-env=vulkan1.1 -Ishaders -O $< -o $@
	spirv-val --target-env vulkan1.1 $@
build/pace.spv: shaders/rigid.comp examples/pace/task.glsl $(wildcard shaders/*.glsl) | build
	$(GLSLC) --target-env=vulkan1.1 -Ishaders -Iexamples/pace -DANYSIM_ENV -O $< -o $@
	spirv-val --target-env vulkan1.1 $@
build/anysim: $(SOURCES) $(MODULES) | build
	$(BLOOD) build anysim.main --release -o $@
# Blood builds share the workspace store. Keep one store writer at
# a time even under make -j, while allowing all shaders to build in parallel.
build/controller: $(SOURCES) $(EXAMPLE) $(MODULES) | build build/anysim
	$(BLOOD) build controller.main --release -o $@
example: build/controller
	build/controller
build/stabilize.spv: shaders/rigid.comp benchmarks/blood/task.glsl $(wildcard shaders/*.glsl) | build
	$(GLSLC) --target-env=vulkan1.1 -Ishaders -Ibenchmarks/blood -DANYSIM_ENV -O $< -o $@
	spirv-val --target-env vulkan1.1 $@
build/gait.spv: shaders/rigid.comp benchmarks/blood/gait/task.glsl $(wildcard shaders/*.glsl) | build
	$(GLSLC) --target-env=vulkan1.1 -Ishaders -Ibenchmarks/blood/gait -DANYSIM_ENV -O $< -o $@
	spirv-val --target-env vulkan1.1 $@
build/matchbench: $(SOURCES) benchmarks/blood/package.blood benchmarks/blood/main.blood $(MODULES) build/stabilize.spv build/gait.spv | build build/controller
	$(BLOOD) build matchbench.main --release -o $@
test: shaders
	$(BLOOD) test --show-output --timeout 120
check: shaders
	$(BLOOD) check
	$(BLOOD) lint
validate: shaders
	VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_VALIDATE_SYNC=1 $(BLOOD) test --release --show-output --timeout 120
sanitize: shaders
	$(BLOOD) test --asan --engine native --timeout 120 --show-output
	$(BLOOD) test --ubsan --engine native --timeout 120 --show-output
bench: all
	build/anysim bench

dist: all build/controller
	tar --owner=0 --group=0 --numeric-owner -czf build/anysim-linux-x86_64.tar.gz --transform='s,^,anysim/,' \
		README.md AGENTS.md Makefile measurements.mk .gitignore .gitattributes \
		workspace.blood package.blood main.blood src shaders examples tests docs results benchmarks/blood \
		$(wildcard benchmarks/README.md benchmarks/REPORT.md benchmarks/dashboard.html benchmarks/results) \
		$(wildcard benchmarks/colab/*.md benchmarks/colab/dashboard.html benchmarks/colab/results) \
		build/anysim build/controller $(MODULES)

comparison-dist: dist build/matchbench
	python3 benchmarks/package.py

include measurements.mk
