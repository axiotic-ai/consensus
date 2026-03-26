#!/bin/bash
# Setup script for consensus project using miniconda

set -e  # Exit on error

echo "=== Setting up Consensus Project Environment ==="

# Check if conda is already available
if command -v conda &> /dev/null; then
    echo "✓ Conda is already installed"
else
    echo "Installing Miniconda..."
    
    # Detect OS
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        if [[ $(uname -m) == "arm64" ]]; then
            # Apple Silicon
            MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh"
        else
            # Intel Mac
            MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh"
        fi
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    else
        echo "Unsupported OS: $OSTYPE"
        exit 1
    fi
    
    # Download and install
    curl -o /tmp/miniconda.sh "$MINICONDA_URL"
    bash /tmp/miniconda.sh -b -p $HOME/miniconda3
    rm /tmp/miniconda.sh
    
    # Initialize conda
    $HOME/miniconda3/bin/conda init "$(basename "${SHELL}")"
    
    echo "✓ Miniconda installed"
    echo "  Please run: source ~/.zshrc  (or ~/.bashrc)"
    echo "  Then run this script again."
    exit 0
fi

# Create conda environment
echo "Creating conda environment 'consensus' with Python 3.11..."
conda create -n consensus python=3.11 -y

# Activate environment
echo "Activating environment..."
eval "$(conda shell.bash hook)"
conda activate consensus

# Install dependencies
echo "Installing Python dependencies..."
pip install -e ".[dev,test]"

# Verify installation
echo ""
echo "=== Verifying Installation ==="
python --version
pip list | grep -E "(pyyaml|chevron|pytest|mypy|ruff)"

echo ""
echo "=== Setup Complete! ==="
echo ""
echo "To activate the environment in the future, run:"
echo "  conda activate consensus"
echo ""
echo "Environment variables needed:"
echo "  export OPENROUTER_API_KEY='your-key-here'"
echo "  export CONSENSUS_MODEL='google/gemini-3-flash-preview'"
echo ""
echo "Then you can generate experts:"
echo "  cd /Users/samj/axiotic/consensus"
echo "  PYTHONPATH=src python -m scripts.generate_experts.run --num-experts 12"


