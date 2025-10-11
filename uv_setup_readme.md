# UV Setup Guide for MMDetection

This guide explains how to use `uv` package manager with the MMDetection project.

## Prerequisites

Ensure you have `uv` installed. If not, install it using:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
or
```bash
pip install uv
```

## Project Structure

The project now includes:
- `pyproject.toml` - Modern Python project configuration with dependencies
- `requirements-lock.txt` - Locked dependency versions for reproducible builds
- `.venv/` - Virtual environment directory (git-ignored)

## Basic Usage

### 1. Create and Activate Virtual Environment

```bash
# Create virtual environment (already done)
uv venv

# Activate virtual environment
source .venv/bin/activate  # On Linux/macOS
# or
.venv\Scripts\activate  # On Windows
```

### 2. Install Dependencies

```bash
# Install base dependencies from locked requirements
uv pip sync requirements-lock.txt

# Install project in editable mode
uv pip install -e .

# Install with optional dependencies
uv pip install -e ".[all]"        # All optional dependencies
uv pip install -e ".[tests]"      # Testing dependencies
uv pip install -e ".[build]"      # Build dependencies
uv pip install -e ".[tracking]"   # Tracking dependencies
uv pip install -e ".[multimodal]" # Multimodal dependencies
```

### 3. Add New Dependencies

```bash
# Add a new dependency
uv pip install package_name

# Update pyproject.toml manually, then regenerate lock file
uv pip compile pyproject.toml -o requirements-lock.txt
```

### 4. Update Dependencies

```bash
# Update all dependencies to latest compatible versions
uv pip compile --upgrade pyproject.toml -o requirements-lock.txt

# Update specific package
uv pip compile --upgrade-package package_name pyproject.toml -o requirements-lock.txt

# Apply updates
uv pip sync requirements-lock.txt
```

## Development Workflow

### Running Tests
```bash
# Install test dependencies
uv pip install -e ".[tests]"

# Run tests
pytest tests/
```

### Code Quality Tools
```bash
# Install development dependencies
uv pip install -e ".[tests]"

# Run linting
flake8 mmdet/

# Format code
yapf -r -i mmdet/

# Sort imports
isort mmdet/
```

### Building Documentation
```bash
# Install documentation dependencies
uv pip install -r requirements/docs.txt

# Build docs
cd docs/
make html
```

## Working with MMEngine and MMCV

For MMDetection development, you'll need MMCV and MMEngine:

```bash
# Install MIM dependencies
uv pip install -e ".[mim]"

# Or install specific versions
uv pip install "mmcv>=2.0.0rc4,<2.2.0"
uv pip install "mmengine>=0.7.1,<1.0.0"
```

## Comparison with pip/conda

| Task | pip/conda | uv |
|------|-----------|-----|
| Create venv | `python -m venv .venv` | `uv venv` |
| Install deps | `pip install -r requirements.txt` | `uv pip sync requirements-lock.txt` |
| Install package | `pip install package` | `uv pip install package` |
| Install editable | `pip install -e .` | `uv pip install -e .` |
| Freeze deps | `pip freeze > requirements.txt` | `uv pip compile pyproject.toml -o requirements-lock.txt` |

## Benefits of Using UV

1. **Speed**: UV is significantly faster than pip for dependency resolution and installation
2. **Reproducibility**: Lock files ensure consistent environments across machines
3. **Modern Standards**: Uses `pyproject.toml` following PEP 517/518
4. **Better Dependency Resolution**: More robust conflict resolution
5. **Compatibility**: Works alongside existing `setup.py` for backward compatibility

## Troubleshooting

### Virtual Environment Not Activated
```bash
# Check if in virtual environment
which python
# Should show: /path/to/mmdetection/.venv/bin/python

# If not, activate it
source .venv/bin/activate
```

### Dependency Conflicts
```bash
# Clear cache and reinstall
uv cache clean
uv pip sync requirements-lock.txt
```

### CUDA/PyTorch Issues
```bash
# Install PyTorch with CUDA support (adjust CUDA version as needed)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Maintaining Both setup.py and pyproject.toml

The project maintains both files for compatibility:
- `setup.py` - Legacy installations and tools that don't support `pyproject.toml`
- `pyproject.toml` - Modern tooling with `uv`, `pip-tools`, and PEP 517 builders

When adding dependencies:
1. Update both `pyproject.toml` dependencies section and relevant `requirements/*.txt` files
2. Regenerate lock file: `uv pip compile pyproject.toml -o requirements-lock.txt`
3. Test installation works with both methods

## Additional Resources

- [UV Documentation](https://github.com/astral-sh/uv)
- [MMDetection Documentation](https://mmdetection.readthedocs.io/)
- [Python Packaging Guide](https://packaging.python.org/)