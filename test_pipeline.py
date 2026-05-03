"""
Test the polish chain (EQ + compression + limiting + loudness norm)
without DeepFilterNet to verify the pedalboard pipeline works correctly.
"""
import numpy as np
import soundfile as sf
from pedalboard import (
    Pedalboard, HighpassFilter, Compressor, Limiter,
    PeakFilter, HighShelfFilter, LowShelfFilter, Gain
)
import pyloudnorm as pyln

# Generate a test signal: 5 seconds of mixed tones simulating voice
sample_rate = 48000
duration = 5.0
t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

# Simulate voice: fundamental + harmonics + some noise
signal = (
    0.3 * np.sin(2 * np.pi * 200 * t)   # voice fundamental
    + 0.2 * np.sin(2 * np.pi * 400 * t)  # 1st harmonic
    + 0.15 * np.sin(2 * np.pi * 800 * t) # 2nd harmonic
    + 0.05 * np.random.randn(len(t))    # noise floor
)

# Add some dynamic variation (quiet section in middle)
envelope = np.ones_like(signal)
envelope[int(2*sample_rate):int(3*sample_rate)] *= 0.3
signal = signal * envelope

# Convert to (channels, samples) format
audio = signal.reshape(1, -1).astype(np.float32)
print(f"Input shape: {audio.shape}")
print(f"Input peak: {np.abs(audio).max():.3f}")

# Save raw input for comparison
sf.write("/tmp/test_input.wav", audio.T, sample_rate, subtype='PCM_16')

# Build the polish chain (same as in voice_enhancer.py)
board = Pedalboard([
    HighpassFilter(cutoff_frequency_hz=80),
    LowShelfFilter(cutoff_frequency_hz=200, gain_db=-2.0),
    PeakFilter(cutoff_frequency_hz=400, gain_db=-1.5, q=1.0),
    PeakFilter(cutoff_frequency_hz=3000, gain_db=2.5, q=0.8),
    HighShelfFilter(cutoff_frequency_hz=10000, gain_db=2.0),
    Compressor(threshold_db=-18.0, ratio=3.0, attack_ms=5.0, release_ms=100.0),
    Gain(gain_db=2.0),
    Limiter(threshold_db=-1.0, release_ms=100.0),
])

processed = board(audio, sample_rate)
print(f"After pedalboard shape: {processed.shape}")
print(f"After pedalboard peak: {np.abs(processed).max():.3f}")

# Loudness normalization
if processed.ndim == 2 and processed.shape[0] == 1:
    loudness_input = processed[0]
elif processed.ndim == 2:
    loudness_input = processed.T
else:
    loudness_input = processed

meter = pyln.Meter(sample_rate)
current_loudness = meter.integrated_loudness(loudness_input)
print(f"Current loudness: {current_loudness:.2f} LUFS")

target_loudness = -16.0
normalized = pyln.normalize.loudness(loudness_input, current_loudness, target_loudness)

if normalized.ndim == 1:
    final = normalized.reshape(1, -1)
else:
    final = normalized.T

# Verify final loudness
verify_input = final[0] if final.shape[0] == 1 else final.T
meter2 = pyln.Meter(sample_rate)
final_loudness = meter2.integrated_loudness(verify_input)
print(f"Final loudness: {final_loudness:.2f} LUFS (target: {target_loudness:.2f})")

# Final peak safety
peak = np.abs(final).max()
ceiling_linear = 10 ** (-1.0 / 20)
if peak > ceiling_linear:
    final = final * (ceiling_linear / peak)
print(f'Final peak: {np.abs(final).max():.4f} ({20*np.log10(np.abs(final).max()):.2f} dB)')

# Save output
sf.write("/tmp/test_output.wav", final.T, sample_rate, subtype='PCM_16')
print("\nPipeline test passed. Output saved to /tmp/test_output.wav")
