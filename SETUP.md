# Environment Setup Guide

## Option 1: Automated Setup with Miniconda (Recommended)

Run the setup script:

```bash
cd /Users/samj/axiotic/consensus
./setup_env.sh
```

If conda wasn't installed, the script will install it and ask you to reload your shell:

```bash
source ~/.zshrc  # or ~/.bashrc for bash
./setup_env.sh  # Run again after reloading
```

Then activate the environment:

```bash
conda activate consensus
```

## Option 2: Manual Conda Setup

```bash
# Create environment
conda create -n consensus python=3.11 -y
conda activate consensus

# Install dependencies
cd /Users/samj/axiotic/consensus
pip install -e ".[dev,test]"
```

## Option 3: Using venv (without conda)

```bash
cd /Users/samj/axiotic/consensus

# Create virtual environment
python3.11 -m venv venv

# Activate it
source venv/bin/activate  # On macOS/Linux
# or: venv\Scripts\activate  # On Windows

# Install the package with dev and test dependencies
pip install -e ".[dev,test]"
```

## Verify Installation

```bash
python --version  # Should show Python 3.11+
pip list | grep -E "(pyyaml|chevron|pytest)"
```

## Environment Variables

Add to your `~/.zshrc` or `~/.bashrc`:

```bash
export OPENROUTER_API_KEY="sk-or-v1-your-key-here"
export CONSENSUS_MODEL="anthropic/claude-sonnet-4"
```

Or set them in your current session:

```bash
export OPENROUTER_API_KEY="sk-or-v1-your-key-here"
export CONSENSUS_MODEL="anthropic/claude-sonnet-4"
```

## Test the Setup

```bash
# Run tests
PYTHONPATH=src pytest tests/

# Test the expert generator (without API call)
PYTHONPATH=src python -c "from scripts.generate_experts.tarot import draw_three; print(draw_three())"
```

## Generate Experts

```bash
cd /Users/samj/axiotic/consensus

# Generate 12 experts with reproducible seed
PYTHONPATH=src python -m scripts.generate_experts.run \
    --num-experts 12 \
    --seed 42 \
    --output tests/fixtures/experts/ai_education_q1
```

## Daily Usage

Each time you open a new terminal:

**With conda:**
```bash
conda activate consensus
cd /Users/samj/axiotic/consensus
```

**With venv:**
```bash
cd /Users/samj/axiotic/consensus
source venv/bin/activate
```


