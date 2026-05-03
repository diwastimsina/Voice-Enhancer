# Voice Enhancer

Studio-quality voice processing for podcast and YouTube recordings. Runs entirely on your Mac. No cloud services, no API keys, no subscriptions.

Takes a raw voice recording and outputs a polished, broadcast-ready file using a chain of professional audio processing stages — background noise removal, EQ shaping for clarity, dynamics compression, and loudness normalization to the YouTube and podcast standard.

## What it does

The processing pipeline runs five stages on every file:

1. Background noise removal using DeepFilterNet (HVAC, room hum, keyboard clicks, traffic, fans)
2. High-pass filter to remove low-frequency rumble
3. Voice EQ with presence and clarity boost tuned for spoken word
4. Compression to even out volume between quiet and loud passages
5. Loudness normalization to -16 LUFS with a -1 dBFS peak ceiling

The result is the kind of voice processing you'd hear on a polished podcast or YouTube video, generated locally on your machine.

## Why local

Online voice enhancement tools work well, but they have tradeoffs. You upload your audio to someone else's servers. You hit usage limits on free tiers. You pay subscriptions for high volume. You depend on the service staying online.

This tool runs entirely on your own hardware. Once you've completed setup, you can disconnect from the internet and it keeps working. Your audio never leaves your machine.

## Requirements

- Intel Mac (any model from roughly the last six years)
- macOS 11 or newer
- Python 3.10 or 3.11
- Homebrew (used to install ffmpeg and Python if needed)

Tested on Intel Mac. Other platforms are not currently supported, though the underlying libraries do work on Windows and Linux with adjustments.

## Setup

Open Terminal in the project folder and run:

```bash
./setup.sh
```

The setup script verifies your Python version, installs ffmpeg if needed, creates a virtual environment, and installs all dependencies. The first run downloads the noise suppression model weights, roughly 70MB. After that, the app runs fully offline.

Setup typically takes 3-5 minutes.

## Usage

Launch the app:

```bash
./run.sh
```

A desktop window opens. Click "Choose file..." to pick your audio, click "Enhance audio" to process, and "Show output file" reveals the result in Finder when it's done.

## Supported formats

Input: WAV, MP3, M4A, FLAC, OGG, AIFF, WMA

Output: WAV (16-bit PCM, 48kHz). Convert to MP3 or other formats afterward using ffmpeg or Audacity if needed for upload.

## Performance

On a typical Intel Mac, processing runs at roughly 2-3x real-time. A 10-minute recording takes about 3-5 minutes to process.

## Tips for best results

The processing pipeline can do a lot, but it can't fix everything. Better source recordings produce better results.

Recording side:
- Record in the quietest room you can find
- Stay 6-8 inches from the microphone
- Record at 48kHz / 24-bit if your microphone supports it
- Aim for input peaks around -12 to -6 dB

The pipeline assumes the input is mostly speech rather than music or mixed content, and is tuned for a podcast or YouTube voice sound rather than a music vocal sound.

## Customization

The processing chain is defined in `voice_enhancer.py` inside the `process_audio` function. The `Pedalboard([...])` block contains every EQ, compressor, and limiter setting and is easy to adjust if you want a different sound.

If you want a more natural, less processed result, reduce the EQ gain values and raise the compressor threshold. If you want a tighter, more aggressive sound, do the opposite.

## How it works

Under the hood, the app uses:

- DeepFilterNet for neural network noise suppression
- Pedalboard for professional-grade EQ, compression, and limiting (Spotify's audio processing library)
- pyloudnorm for ITU-R BS.1770 compliant loudness measurement and normalization
- soundfile for audio I/O
- Tkinter for the desktop interface

All processing happens locally on the CPU. No GPU required, no network calls during operation.

## Troubleshooting

**Setup fails with "Python 3.10 or 3.11 is required"**

Install via Homebrew:
```bash
brew install python@3.11 python-tk@3.11
```

**Setup fails on the pip install step**

Make sure Xcode Command Line Tools are installed:
```bash
xcode-select --install
```

**App opens but processing fails on first run**

The DeepFilterNet model weights are downloading. Check your internet connection and retry. After the first successful run, no internet is needed.

**Output sounds over-processed for my voice**

The EQ and compression values are tuned as defaults that work for most voices. If your voice already has natural presence and clarity, the boosts can stack and sound harsh. Try reducing the `PeakFilter` and `HighShelfFilter` gain values in the script, or raise the compressor threshold from -18 dB to -22 dB.

## Project structure

```
voice-enhancer/
├── voice_enhancer.py     # Main application with GUI and processing pipeline
├── test_pipeline.py      # Diagnostic script for testing the audio chain
├── requirements.txt      # Python dependencies
├── setup.sh              # One-time setup script
├── run.sh                # Launcher script
└── README.md             # This file
```

## License

This project does not currently have a license. All rights are reserved by the author. A license may be added in the future.
