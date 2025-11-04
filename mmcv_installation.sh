#!/bin/bash

# Exit on any error
set -e

echo "=== MMCV Installation Script (MIM with Python 3.12 fix) ==="

# Increase timeout for large CUDA library downloads (default is 30s)
export UV_HTTP_TIMEOUT=300  # 5 minutes

# Clean environment at the start
echo "Cleaning environment..."
uv cache clean
# Remove any conflicting packages
uv pip uninstall mmcv mmcv-full mmdet -y 2>/dev/null || true

# Check required commands
check_command() {
    if ! command -v $1 &> /dev/null; then
        echo "Error: $1 is not installed or not in PATH"
        exit 1
    fi
}

check_command uv
check_command nvcc

# Create a temporary Python 3.11 environment for mim operations
echo "Setting up compatibility environment..."
uv pip install --upgrade setuptools>=68.0.0 wheel packaging

# Install build dependencies needed for MMDetection
echo "Installing build dependencies..."
uv pip install "cython>=0.29.0" "numpy>=1.19.0"

# Try to reinstall openmim with fixed dependencies
uv pip uninstall openmim -y 2>/dev/null || true
uv pip install openmim --no-deps
uv pip install click colorama model-index packaging requests rich tabulate

# Install PyTorch and dependencies
echo "Installing PyTorch and build dependencies..."
echo "Note: This may take several minutes due to large CUDA library downloads (~2GB)"
echo "Timeout is set to ${UV_HTTP_TIMEOUT}s"

# Try to install PyTorch with increased timeout
if ! uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121; then
    echo "Warning: UV installation failed. Trying with pip as fallback..."
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
fi

uv pip install pybind11 ninja

# Uninstall existing MMCV
echo "Uninstalling existing MMCV..."
uv pip uninstall mmcv mmcv-full -y 2>/dev/null || true

# Use direct pip installation instead of mim for the actual build
echo "Installing MMCV v2.1.0 from source..."
MMCV_WITH_OPS=1 FORCE_CUDA=1 uv pip install "git+https://github.com/open-mmlab/mmcv.git@v2.1.0" --no-build-isolation -v

# Verify MMCV installation
echo "Verifying MMCV installation..."
python -c "
import mmcv
print(f'MMCV version: {mmcv.__version__}')
print('MMCV installed successfully!')

try:
    from mmcv.ops import nms
    print('CUDA operations are available!')
except ImportError as e:
    print(f'Warning: CUDA operations not available: {e}')
"

echo "=== Installation Complete ==="

# Install mmdetection in editable mode without build isolation
# (torch needs to be available during build, and it's already installed)
echo "Installing mmdetection in editable mode..."
uv pip install -e ".[all]" --no-build-isolation