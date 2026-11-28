BUILD_DIR ?= build
CMAKE_ARGS ?=
JOBS ?= 4
RESULTS ?= results
BENCH_ARGS ?=
UV_RUN_FLAGS ?=
PORT ?= 8000

.PHONY: all build test bench plots ui test-ui
all: build
build:
	cmake -S . -B "$(BUILD_DIR)" $(CMAKE_ARGS)
	cmake --build "$(BUILD_DIR)" --parallel $(JOBS)
test: build
	ctest --test-dir "$(BUILD_DIR)" --verbose

bench: build
	uv run $(UV_RUN_FLAGS) python -m bench.run --engine "$(BUILD_DIR)/nbody" --output "$(RESULTS)" $(BENCH_ARGS)
	$(MAKE) plots
plots:
	uv run $(UV_RUN_FLAGS) python bench/plot.py "$(RESULTS)"
ui: build
	NBODY_ENGINE="$(abspath $(BUILD_DIR)/nbody)" NBODY_RESULTS="$(abspath $(RESULTS))" uv run $(UV_RUN_FLAGS) uvicorn ui.server:app --host 127.0.0.1 --port $(PORT) --ws wsproto

test-ui: build
	NBODY_ENGINE="$(abspath $(BUILD_DIR)/nbody)" uv run $(UV_RUN_FLAGS) python -m unittest discover -s tests -p test_ui.py -v
