# --- Configuration ---
PYTHON = python
SRC_DIR = src
BUILD_DIR = build

# System-specific commands
ifeq ($(OS),Windows_NT)
    RM_DIR = rmdir /s /q
    RM_FILE = del /q
else
    RM_DIR = rm -rf
    RM_FILE = rm -f
endif

.PHONY: help install build-cpp format lint type-check check populate run clean

help:
	@echo "----------------------------------------------------------------"
	@echo "PROJECT MANAGEMENT (Audio Embedding Browser - Python + C++)"
	@echo "----------------------------------------------------------------"
	@echo "Setup & Build:"
	@echo "  make build-cpp    - Compile C++ backend (CMake)"
	@echo ""
	@echo "Execution:"
	@echo "  make populate     - Run script to add samples to database"
	@echo "  make run          - Run Streamlit application"
	@echo ""
	@echo "Code Quality:"
	@echo "  make format       - Auto-format code (isort + black)"
	@echo "  make lint         - Check code style (flake8)"
	@echo "  make type-check   - Check types (mypy)"
	@echo "  make check        - Run all quality checks"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean        - Remove build artifacts and cache"
	@echo "----------------------------------------------------------------"


# --- C++ Backend ---
build-cpp:
	@echo "--> Configuring CMake..."
	cmake -S . -B $(BUILD_DIR) -DPython_EXECUTABLE=$$(which $(PYTHON)) -Dpybind11_DIR=$$(python -m pybind11 --cmakedir)
	@echo "--> Compiling C++ code..."
	cmake --build $(BUILD_DIR)


# --- Project Execution ---
populate:
	@echo "--> Populating database with sample audio..."
	$(PYTHON) src/python/scripts/populate.py

run:
	@echo "--> Starting Streamlit App..."
	streamlit run src/main.py


# --- Code Quality ---
format:
	@echo "--> Sorting imports (isort)..."
	isort $(SRC_DIR)
	@echo "--> Formatting code (black)..."
	black $(SRC_DIR)

lint:
	@echo "--> Checking style (flake8)..."
	flake8 $(SRC_DIR)

type-check:
	@echo "--> Checking types (mypy)..."
	mypy $(SRC_DIR)

check:
	-$(MAKE) format
	-$(MAKE) lint
	-$(MAKE) type-check


# --- Cleaning ---
clean:
	@echo "--> Cleaning build and temporary files..."
	-$(RM_DIR) $(BUILD_DIR)
	-$(RM_DIR) .mypy_cache
	-$(RM_DIR) src/__pycache__
	$(PYTHON) -c "import pathlib; [p.unlink() for p in pathlib.Path('.').rglob('*.pyc')]"
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__')]"
