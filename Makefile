# ---- toolchain ----
CUDA   := /usr/local/cuda-13.4
NVCC   := $(CUDA)/bin/nvcc
NVCCFLAGS := -std=c++20 -allow-unsupported-compiler -g -G

# ---- vendored GUI libraries ----
IMGUI  := libraries/imgui
IMPLOT := libraries/implot
GLFW   := libraries/glfw
INCLUDES := -Isrc -I$(IMGUI) -I$(IMGUI)/backends -I$(IMPLOT) -I$(GLFW)/include
LIBS     := build/libgui.a $(GLFW)/build/src/libglfw3.a -lGL -lrt -lm -ldl -lpthread

# ---- auto-discovery: every .cu outside libraries/ is its own program ----
# src/neural_network.cu -> src/neural_network     (binary sits next to its source)
SRCS := $(shell find . -name '*.cu' -not -path './libraries/*' -not -path './build/*' | sed 's|^\./||')
BINS := $(SRCS:.cu=)

all: $(BINS)

# Static archive, so a .cu that doesn't touch ImGui pulls none of it in.
GUI_SRC := $(IMGUI)/imgui.cpp $(IMGUI)/imgui_draw.cpp $(IMGUI)/imgui_tables.cpp \
           $(IMGUI)/imgui_widgets.cpp \
           $(IMGUI)/backends/imgui_impl_glfw.cpp $(IMGUI)/backends/imgui_impl_opengl3.cpp \
           $(IMPLOT)/implot.cpp $(IMPLOT)/implot_items.cpp
GUI_OBJ := $(patsubst %.cpp,build/%.o,$(GUI_SRC))

build/libgui.a: $(GUI_OBJ)
	ar rcs $@ $^

build/%.o: %.cpp
	@mkdir -p $(dir $@)
	g++ -std=c++17 -O2 $(INCLUDES) -c $< -o $@

# Static pattern rule: -MMD writes a .d listing every header touched, so editing
# any .cuh rebuilds whatever included it. No dependency ever listed by hand.
$(BINS): %: %.cu build/libgui.a
	@mkdir -p build/dep/$(dir $*)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -MMD -MF build/dep/$*.d $< -o $@ $(LIBS)

-include $(shell find build/dep -name '*.d' 2>/dev/null)

# ---- helpers ----
# make run T=src/neural_network
run: $(T)
	./$(T)

list:
	@printf '%s\n' $(BINS)

glfw:
	cmake -S $(GLFW) -B $(GLFW)/build -DCMAKE_BUILD_TYPE=Release \
	      -DGLFW_BUILD_EXAMPLES=OFF -DGLFW_BUILD_TESTS=OFF -DGLFW_BUILD_DOCS=OFF
	cmake --build $(GLFW)/build -j4

clean:
	rm -rf build $(BINS)

.PHONY: all run list glfw clean
