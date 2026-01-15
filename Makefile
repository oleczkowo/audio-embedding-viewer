# --- Configuration ---
SRC_DIR = src
BUILD_DIR = build
PIP = pip
REQUIREMENTS = requirements.txt
VENV_DIR = .venv

# System-specific commands
ifeq ($(OS),Windows_NT)
    RM_DIR = rmdir /s /q
    RM_FILE = del /q
    VENV_PIP = $(VENV_DIR)/Scripts/pip
	PYTHON_SYS = python
else
    RM_DIR = rm -rf
    RM_FILE = rm -f
    VENV_PIP = $(VENV_DIR)/bin/pip
	PYTHON_SYS = python3
endif


# --- Auto-Detection of Python Environment ---
UV_CHECK := $(shell command -v uv 2> /dev/null)

# --- GLOBAL PYTHON VARIABLE ---
ifdef UV_CHECK
    PYTHON := uv run python
    STREAMLIT := uv run streamlit
else ifneq ($(wildcard $(VENV_BIN)/python),)
    PYTHON := $(VENV_BIN)/python
    STREAMLIT := $(PYTHON) -m streamlit
else
    PYTHON := $(PYTHON_SYS)
    STREAMLIT := $(PYTHON) -m streamlit
endif

.PHONY: help install build-cpp format lint type-check check populate run clean test

help:
	@echo "----------------------------------------------------------------"
	@echo "PROJECT MANAGEMENT (Audio Embedding Browser - Python + C++)"
	@echo "----------------------------------------------------------------"
	@echo "Setup & Build:"
	@echo "  make install       	- Install dependencies & download model"
	@echo "  make build-cpp			- Compile C++ backend (CMake)"
	@echo ""
	@echo "Execution:"
	@echo "  make populate			- Run script to add samples to database"
	@echo "  make download-model 	- Download the AI model"
	@echo "  make run           	- Run Streamlit application"
	@echo ""
	@echo "Code Quality:"
	@echo "  make format			- Auto-format code (isort + black)"
	@echo "  make lint          	- Check code style (flake8)"
	@echo "  make type-check    	- Check types (mypy)"
	@echo "  make check         	- Run all quality checks"
	@echo "  make test				- Run tests (pytest)"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean         	- Remove build artifacts and cache"
	@echo "----------------------------------------------------------------"


# --- Installation ---
install:
	@echo "--> Starting Installation Process..."
	@echo "--> Checking for 'uv' tool..."
ifdef UV_CHECK
	@echo "Found 'uv'. Using fast & safe installation..."
	uv sync
	$(eval PYTHON := uv run python)
else
	@echo "'uv' not found. Setting up standard virtual environment..."
	$(PYTHON_SYS) -m venv $(VENV_DIR)

	@echo "--> Upgrading pip..."
	$(VENV_PIP) install --upgrade pip

	@echo "--> Installing dependencies into $(VENV_DIR)..."
	$(VENV_PIP) install -r requirements.txt

	$(eval PYTHON := $(VENV_PYTHON))
endif
	$(MAKE) download-model PYTHON="$(PYTHON)"

	@echo "--> Building C++ Backend..."
	$(MAKE) build-cpp PYTHON="$(PYTHON)"

	@echo "--> Installation Complete!"


# --- C++ Backend ---
build-cpp:
	@echo "--> Configuring CMake..."
	cmake -S . -B $(BUILD_DIR) -DPython_EXECUTABLE=$(shell $(PYTHON) -c "import sys; print(sys.executable)") -Dpybind11_DIR=$(shell $(PYTHON) -m pybind11 --cmakedir)
	@echo "--> Compiling C++ code..."
	cmake --build $(BUILD_DIR)


# --- Project Execution ---
download-model:
	@echo "--> Downloading AI Model..."
	$(PYTHON) src/python/scripts/download_model.py

populate:
	@echo "--> Populating database with sample audio..."
	$(PYTHON) src/python/scripts/populate.py

run:
	@echo "--> Starting Streamlit App..."
ifdef UV_CHECK
	uv run streamlit run src/main.py
else
	$(VENV_PYTHON) -m streamlit run src/main.py
endif


# --- Code Quality ---
format:
	@echo "--> Sorting imports (isort)..."
	$(PYTHON) -m isort $(SRC_DIR)
	@echo "--> Formatting code (black)..."
	$(PYTHON) -m black $(SRC_DIR)

lint:
	@echo "--> Checking style (flake8)..."
	$(PYTHON) -m flake8 $(SRC_DIR)

type-check:
	@echo "--> Checking types (mypy)..."
	$(PYTHON) -m mypy $(SRC_DIR)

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
	$(PYTHON_SYS) -c "import pathlib; [p.unlink() for p in pathlib.Path('.').rglob('*.pyc')]"
	$(PYTHON_SYS) -c "import pathlib, shutil; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__')]"