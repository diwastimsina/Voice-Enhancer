#!/bin/bash
# Voice Enhancer - Setup script for Intel Mac
# Run this once to install everything you need.

set -e

echo "Voice Enhancer Setup"
echo "===================="
echo ""

# Check for Python 3.10 or 3.11 (DeepFilterNet has issues with 3.12+)
PYTHON_CMD=""
for cmd in python3.11 python3.10 python3; do
    if command -v $cmd &> /dev/null; then
        VERSION=$($cmd --version 2>&1 | grep -oE '[0-9]+\.[0-9]+')
        MAJOR=$(echo $VERSION | cut -d. -f1)
        MINOR=$(echo $VERSION | cut -d. -f2)
        if [ "$MAJOR" -eq 3 ] && [ "$MINOR" -ge 10 ] && [ "$MINOR" -le 11 ]; then
            PYTHON_CMD=$cmd
            break
        fi
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    echo "ERROR: Python 3.10 or 3.11 is required."
    echo ""
    echo "Install via Homebrew:"
    echo "  brew install python@3.11"
    echo ""
    echo "If you don't have Homebrew, install it first from https://brew.sh"
    exit 1
fi

echo "Using $($PYTHON_CMD --version) at $(which $PYTHON_CMD)"
echo ""

# Verify Tkinter is available (should be by default on Homebrew Python)
if ! $PYTHON_CMD -c "import tkinter" 2>/dev/null; then
    echo "ERROR: Tkinter is not available in this Python installation."
    echo ""
    echo "If you installed Python via Homebrew, install python-tk:"
    echo "  brew install python-tk@3.11"
    echo ""
    echo "If you installed Python from python.org, Tkinter should be included."
    exit 1
fi

# Check for ffmpeg (needed for mp3/m4a support in soundfile)
if ! command -v ffmpeg &> /dev/null; then
    echo "ffmpeg not found. Installing via Homebrew..."
    if ! command -v brew &> /dev/null; then
        echo "Homebrew not found. Install it from https://brew.sh first, then re-run this script."
        exit 1
    fi
    brew install ffmpeg
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    $PYTHON_CMD -m venv venv
fi

# Activate and install
echo "Activating virtual environment..."
source venv/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing dependencies (this will take a few minutes)..."
pip install -r requirements.txt

echo ""
echo "Setup complete!"
echo ""
echo "To run the app:"
echo "  ./run.sh"
echo ""
echo "Or manually:"
echo "  source venv/bin/activate"
echo "  python voice_enhancer.py"
