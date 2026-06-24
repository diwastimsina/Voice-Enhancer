"""
Voice Enhancer - Local audio enhancement for podcast/YouTube quality
Runs entirely on your machine. No cloud, no API keys.

Pipeline:
1.  Load audio (any format via ffmpeg)
2.  [optional] Demucs vocal isolation — strips background music/ambient sound
3.  DeepFilterNet noise suppression
4.  Noise gate — silence residual room tone during pauses
5.  High-pass filter at 100 Hz (remove rumble)
6.  Low-mid mud cut, boxy-range cut
7.  Presence boost (2.8 kHz) + air shelf (12 kHz)
8.  Two-stage compression: transparent catch + glue
9.  Dynamic de-esser — split-band, envelope-follower driven
10. Tape-style soft saturation — tanh harmonic warmth
11. Limiter at -1 dBFS
12. Loudness normalization to target LUFS
13. Encode to M4A or MP3 via ffmpeg
14. [optional] Whisper transcription → .txt alongside output
"""

import os
import sys
import threading
import tempfile
import subprocess
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
import numpy as np


# ── Palette ──────────────────────────────────────────────────────────────────
BG       = "#1c1c1e"
CARD     = "#2c2c2e"
BORDER   = "#48484a"
ACCENT   = "#5e5ce6"
ACCENT_H = "#7b79f5"
TEXT     = "#f2f2f7"
MUTED    = "#8e8e93"
SUCCESS  = "#30d158"
ERRCLR   = "#ff453a"
TRACK    = "#3a3a3c"
WARN     = "#ff9f0a"

FORMAT_QUALITIES = {
    "M4A": ["256 kbps", "128 kbps", "96 kbps"],
    "MP3": ["320 kbps", "192 kbps", "128 kbps"],
}
BITRATES = {
    "M4A": {"256 kbps": "256k", "128 kbps": "128k", "96 kbps": "96k"},
    "MP3": {"320 kbps": "320k", "192 kbps": "192k", "128 kbps": "128k"},
}
WHISPER_MODELS = ["base", "small", "medium", "tiny", "large"]
LUFS_TARGETS   = ["-14 LUFS (Streaming)", "-16 LUFS (YouTube/Podcast)", "-18 LUFS (Broadcast)", "-23 LUFS (EBU R128)"]
LUFS_VALUES    = {
    "-14 LUFS (Streaming)":      -14.0,
    "-16 LUFS (YouTube/Podcast)": -16.0,
    "-18 LUFS (Broadcast)":       -18.0,
    "-23 LUFS (EBU R128)":        -23.0,
}


# ── Audio helpers ─────────────────────────────────────────────────────────────

def _to_wav(input_path: str) -> tuple[str, bool]:
    """Convert any format to 48 kHz mono WAV via ffmpeg."""
    suffix = Path(input_path).suffix.lower()
    if suffix in ('.wav', '.flac'):
        return input_path, False
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    tmp.close()
    r = subprocess.run(
        ['ffmpeg', '-y', '-i', input_path, '-ar', '48000', '-ac', '1', tmp.name],
        capture_output=True
    )
    if r.returncode != 0:
        os.unlink(tmp.name)
        raise RuntimeError(f"ffmpeg conversion failed:\n{r.stderr.decode()}")
    return tmp.name, True


def _demucs_isolate(input_path: str, progress_callback=None) -> str:
    """
    Run Demucs htdemucs model to separate vocals from the mix.
    Returns path to a temp WAV containing only the vocal stem.
    """
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    import torchaudio

    if progress_callback:
        progress_callback("Loading Demucs model... (first run downloads ~80 MB)", 8)

    model = get_model("htdemucs")
    model.eval()

    wav_path, created = _to_wav(input_path)
    try:
        waveform, sr = torchaudio.load(wav_path)
    finally:
        if created:
            os.unlink(wav_path)

    # Demucs wants (batch, channels, samples) at model sample rate
    if sr != model.samplerate:
        waveform = torchaudio.functional.resample(waveform, sr, model.samplerate)

    # Ensure stereo
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)

    waveform = waveform.unsqueeze(0)  # add batch dim

    if progress_callback:
        progress_callback("Isolating vocals (Demucs)... (~5-10 min on CPU)", 18)

    with torch.no_grad():
        sources = apply_model(model, waveform, device='cpu', progress=False)

    # sources shape: (batch, stems, channels, samples)
    # htdemucs stems: drums, bass, other, vocals
    stem_names = model.sources
    vocal_idx  = stem_names.index("vocals")
    vocals     = sources[0, vocal_idx]  # (channels, samples)

    # Mix to mono
    vocals_mono = vocals.mean(dim=0, keepdim=True)

    # Resample to 48 kHz for the rest of the pipeline
    if model.samplerate != 48000:
        vocals_mono = torchaudio.functional.resample(vocals_mono, model.samplerate, 48000)

    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    tmp.close()
    torchaudio.save(tmp.name, vocals_mono, 48000)
    return tmp.name


def _dynamic_deesser(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Split-band dynamic de-esser.
    Detects sibilance (6–9 kHz) via an envelope follower and reduces
    only the high band (>5 kHz) when it exceeds threshold — untouched elsewhere.
    """
    from scipy.signal import butter, sosfiltfilt

    sos_lp  = butter(4, 5000,          btype='low',  fs=sr, output='sos')
    sos_hp  = butter(4, 5000,          btype='high', fs=sr, output='sos')
    sos_det = butter(2, [6000, 9000],  btype='band', fs=sr, output='sos')

    a_attack  = np.exp(-1.0 / (sr * 0.002))
    a_release = np.exp(-1.0 / (sr * 0.040))
    threshold = 10 ** (-22.0 / 20.0)
    ratio     = 4.0

    result = np.empty_like(audio)
    for ch in range(audio.shape[0]):
        sig       = audio[ch].astype(np.float64)
        low_band  = sosfiltfilt(sos_lp,  sig)
        high_band = sosfiltfilt(sos_hp,  sig)
        det_sig   = np.abs(sosfiltfilt(sos_det, sig))

        env = np.zeros(len(det_sig))
        for i in range(1, len(det_sig)):
            c = a_attack if det_sig[i] > env[i - 1] else a_release
            env[i] = c * env[i - 1] + (1.0 - c) * det_sig[i]

        db_above  = np.where(env > threshold,
                             20.0 * np.log10(np.maximum(env / threshold, 1.0)), 0.0)
        gain      = 10 ** (-(db_above * (1.0 - 1.0 / ratio)) / 20.0)
        result[ch] = (low_band + high_band * gain).astype(np.float32)

    return result


def _soft_saturate(audio: np.ndarray, drive: float = 2.5, wet: float = 0.25) -> np.ndarray:
    """Tape-style tanh soft saturation for harmonic warmth."""
    saturated = np.tanh(drive * audio) / drive
    return ((1.0 - wet) * audio + wet * saturated).astype(np.float32)


def _encode(wav_path: str, output_path: str, fmt: str, quality: str):
    """Encode WAV to MP3 or M4A via ffmpeg."""
    bitrate = BITRATES[fmt][quality]
    if fmt == "MP3":
        cmd = ['ffmpeg', '-y', '-i', wav_path, '-codec:a', 'libmp3lame', '-b:a', bitrate, output_path]
    else:
        cmd = ['ffmpeg', '-y', '-i', wav_path, '-codec:a', 'aac',        '-b:a', bitrate, output_path]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"Encoding failed:\n{r.stderr.decode()}")


def _transcribe(audio_path: str, model_name: str, progress_callback=None) -> str:
    """Run Whisper transcription, return the transcript text."""
    import whisper
    if progress_callback:
        progress_callback(f"Transcribing ({model_name})...", 96)
    model  = whisper.load_model(model_name)
    result = model.transcribe(audio_path, fp16=False)
    return result["text"].strip()


def process_audio(
    input_path:       str,
    output_path:      str,
    fmt:              str,
    quality:          str,
    lufs_target:      float,
    use_demucs:       bool,
    use_whisper:      bool,
    whisper_model:    str,
    # EQ knobs
    hpf_hz:           float,
    low_shelf_db:     float,
    boxy_db:          float,
    presence_db:      float,
    air_db:           float,
    # Compression knobs
    comp1_threshold:  float,
    comp1_ratio:      float,
    comp2_threshold:  float,
    comp2_ratio:      float,
    # Saturation
    sat_drive:        float,
    sat_wet:          float,
    progress_callback=None,
) -> dict:
    """Run the full enhancement pipeline and encode to the requested format."""
    import soundfile as sf
    from df.enhance import enhance, init_df, load_audio
    from pedalboard import (
        Pedalboard, HighpassFilter, Compressor, Limiter,
        NoiseGate, PeakFilter, HighShelfFilter, LowShelfFilter, Gain
    )
    import pyloudnorm as pyln

    def update(msg, pct):
        if progress_callback:
            progress_callback(msg, pct)

    # ── Vocal isolation (Demucs) ──────────────────────────────────────────────
    if use_demucs:
        demucs_wav = _demucs_isolate(input_path, progress_callback)
        df_input   = demucs_wav
    else:
        df_input, df_created = _to_wav(input_path)
        demucs_wav = None

    # ── DeepFilterNet noise suppression ──────────────────────────────────────
    try:
        update("Loading AI model...", 25 if use_demucs else 5)
        model, df_state, _ = init_df()

        update("Removing background noise...", 35 if use_demucs else 15)
        audio, _ = load_audio(df_input, sr=df_state.sr())
    finally:
        # Clean up whichever temp file was used as input to DeepFilterNet
        if use_demucs and demucs_wav and os.path.exists(demucs_wav):
            os.unlink(demucs_wav)
        elif not use_demucs and df_created and os.path.exists(df_input):
            os.unlink(df_input)

    update("Removing background noise...", 38)
    enhanced = enhance(model, df_state, audio)

    enhanced_np = enhanced.cpu().numpy()
    if enhanced_np.ndim == 1:
        enhanced_np = enhanced_np.reshape(1, -1)
    sr = df_state.sr()

    # ── Pedalboard chain ──────────────────────────────────────────────────────
    update("EQ and compression...", 52)
    board = Pedalboard([
        NoiseGate(threshold_db=-40.0, ratio=10.0, attack_ms=10.0, release_ms=200.0),
        HighpassFilter(cutoff_frequency_hz=hpf_hz),
        LowShelfFilter(cutoff_frequency_hz=200,  gain_db=low_shelf_db),
        PeakFilter(cutoff_frequency_hz=400,      gain_db=boxy_db,     q=1.2),
        PeakFilter(cutoff_frequency_hz=2800,     gain_db=presence_db, q=0.7),
        HighShelfFilter(cutoff_frequency_hz=12000, gain_db=air_db),
        Compressor(threshold_db=comp1_threshold, ratio=comp1_ratio, attack_ms=3.0,  release_ms=80.0),
        Gain(gain_db=3.0),
        Compressor(threshold_db=comp2_threshold, ratio=comp2_ratio, attack_ms=8.0,  release_ms=150.0),
    ])
    processed = board(enhanced_np.astype(np.float32), sr)

    # ── Dynamic de-esser ──────────────────────────────────────────────────────
    update("Dynamic de-essing...", 65)
    processed = _dynamic_deesser(processed, sr)

    # ── Soft saturation ───────────────────────────────────────────────────────
    update("Harmonic saturation...", 73)
    processed = _soft_saturate(processed, drive=sat_drive, wet=sat_wet)

    # ── Final limiter ─────────────────────────────────────────────────────────
    limiter = Pedalboard([Limiter(threshold_db=-1.0, release_ms=80.0)])
    processed = limiter(processed.astype(np.float32), sr)

    # ── Loudness normalization ────────────────────────────────────────────────
    update("Normalizing loudness...", 82)

    if processed.ndim == 2 and processed.shape[0] == 1:
        loudness_input = processed[0]
    elif processed.ndim == 2:
        loudness_input = processed.T
    else:
        loudness_input = processed

    meter           = pyln.Meter(sr)
    current_loudness = meter.integrated_loudness(loudness_input)
    normalized       = pyln.normalize.loudness(loudness_input, current_loudness, lufs_target)

    final = normalized.reshape(1, -1) if normalized.ndim == 1 else normalized.T

    peak    = np.abs(final).max()
    ceiling = 10 ** (-1.0 / 20)
    if peak > ceiling:
        final = final * (ceiling / peak)

    # ── Encode ────────────────────────────────────────────────────────────────
    update(f"Encoding to {fmt}...", 90)
    tmp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    tmp_wav.close()
    try:
        sf.write(tmp_wav.name, final.T, sr, subtype='PCM_16')
        _encode(tmp_wav.name, output_path, fmt, quality)
    finally:
        os.unlink(tmp_wav.name)

    # ── Whisper transcription ─────────────────────────────────────────────────
    transcript = None
    if use_whisper:
        transcript = _transcribe(output_path, whisper_model, progress_callback)
        txt_path   = str(Path(output_path).with_suffix('.txt'))
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(transcript)

    update("Done", 100)
    return {
        'input_loudness':  float(current_loudness),
        'output_loudness': lufs_target,
        'sample_rate':     sr,
        'transcript':      transcript,
    }


# ── UI components ─────────────────────────────────────────────────────────────

class ProgressBar(tk.Canvas):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, height=8, bg=parent['bg'],
                         highlightthickness=0, bd=0, **kwargs)
        self._pct = 0
        self.bind('<Configure>', lambda e: self._draw())

    def set(self, pct: float):
        self._pct = max(0.0, min(100.0, pct))
        self._draw()

    def _draw(self):
        self.delete('all')
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4:
            return
        self._rrect(0, 0, w, h, 4, TRACK)
        fw = int(w * self._pct / 100)
        if fw >= 4:
            self._rrect(0, 0, fw, h, 4, SUCCESS if self._pct >= 100 else ACCENT)

    def _rrect(self, x1, y1, x2, y2, r, color):
        r  = min(r, (x2 - x1) // 2, (y2 - y1) // 2)
        kw = dict(fill=color, outline='')
        self.create_arc(x1,     y1,     x1+2*r, y1+2*r, start=90,  extent=90, style='pieslice', **kw)
        self.create_arc(x2-2*r, y1,     x2,     y1+2*r, start=0,   extent=90, style='pieslice', **kw)
        self.create_arc(x1,     y2-2*r, x1+2*r, y2,     start=180, extent=90, style='pieslice', **kw)
        self.create_arc(x2-2*r, y2-2*r, x2,     y2,     start=270, extent=90, style='pieslice', **kw)
        self.create_rectangle(x1+r, y1,   x2-r, y2,   **kw)
        self.create_rectangle(x1,   y1+r, x2,   y2-r, **kw)


class SegmentedControl(tk.Frame):
    def __init__(self, parent, options, variable, on_change=None, **kw):
        super().__init__(parent, bg=TRACK, padx=3, pady=3, **kw)
        self.variable  = variable
        self.on_change = on_change
        self.btns      = {}
        for opt in options:
            btn = tk.Label(self, text=opt, font=('Helvetica', 12, 'bold'),
                           padx=20, pady=6, cursor='hand2')
            btn.pack(side=tk.LEFT)
            btn.bind('<Button-1>', lambda e, o=opt: self._select(o))
            self.btns[opt] = btn
        self._refresh()

    def _select(self, opt):
        self.variable.set(opt)
        self._refresh()
        if self.on_change:
            self.on_change(opt)

    def _refresh(self):
        cur = self.variable.get()
        for opt, btn in self.btns.items():
            btn.config(bg=ACCENT if opt == cur else TRACK,
                       fg=TEXT   if opt == cur else MUTED)


class Knob(tk.Frame):
    """
    Labeled slider with a live value readout and reset button.
    Calls on_change(value) whenever the slider moves.
    """
    def __init__(self, parent, label, variable, from_, to, resolution,
                 unit='', on_change=None, **kw):
        super().__init__(parent, bg=CARD, **kw)
        self._default   = variable.get()
        self._unit      = unit
        self._on_change = on_change

        header = tk.Frame(self, bg=CARD)
        header.pack(fill=tk.X)

        tk.Label(header, text=label, font=('Helvetica', 10),
                 bg=CARD, fg=MUTED).pack(side=tk.LEFT)

        self._val_lbl = tk.Label(header, text=self._fmt(variable.get()),
                                 font=('Helvetica', 10, 'bold'), bg=CARD, fg=TEXT)
        self._val_lbl.pack(side=tk.RIGHT, padx=(4, 0))

        reset = tk.Label(header, text="↺", font=('Helvetica', 11),
                         bg=CARD, fg=MUTED, cursor='hand2')
        reset.pack(side=tk.RIGHT)
        reset.bind('<Button-1>', lambda e: self._reset(variable))
        reset.bind('<Enter>',    lambda e: reset.config(fg=TEXT))
        reset.bind('<Leave>',    lambda e: reset.config(fg=MUTED))

        self._slider = tk.Scale(
            self, variable=variable, from_=from_, to=to,
            resolution=resolution, orient=tk.HORIZONTAL,
            showvalue=False, bg=CARD, fg=TEXT,
            troughcolor=TRACK, activebackground=ACCENT_H,
            highlightthickness=0, bd=0, sliderrelief='flat',
            command=lambda v: self._changed(variable),
        )
        self._slider.pack(fill=tk.X, pady=(2, 0))

    def _fmt(self, v):
        try:
            f = float(v)
            return f"{f:+.1f}{self._unit}" if self._unit in ('dB', '') and '.' in str(f) else f"{f:.0f}{self._unit}"
        except Exception:
            return f"{v}{self._unit}"

    def _changed(self, variable):
        self._val_lbl.config(text=self._fmt(variable.get()))
        if self._on_change:
            self._on_change(variable.get())

    def _reset(self, variable):
        variable.set(self._default)
        self._val_lbl.config(text=self._fmt(self._default))
        if self._on_change:
            self._on_change(self._default)

    def set_enabled(self, enabled: bool):
        state = tk.NORMAL if enabled else tk.DISABLED
        self._slider.config(state=state)


class CollapsibleSection(tk.Frame):
    """A card section that can be toggled open/closed."""
    def __init__(self, parent, title, **kw):
        super().__init__(parent, bg=BORDER, **kw)
        inner = tk.Frame(self, bg=CARD, padx=1, pady=1)
        inner.pack(fill=tk.BOTH, padx=1, pady=1)

        self._open   = True
        self._title  = title
        self._body   = tk.Frame(inner, bg=CARD, padx=18, pady=10)

        header = tk.Frame(inner, bg=CARD, padx=18, pady=10)
        header.pack(fill=tk.X)

        self._arrow = tk.Label(header, text="▾", font=('Helvetica', 12),
                               bg=CARD, fg=MUTED, cursor='hand2')
        self._arrow.pack(side=tk.LEFT)

        tk.Label(header, text=title, font=('Helvetica', 11, 'bold'),
                 bg=CARD, fg=TEXT).pack(side=tk.LEFT, padx=(6, 0))

        header.bind('<Button-1>', lambda e: self._toggle())
        self._arrow.bind('<Button-1>', lambda e: self._toggle())
        self._body.pack(fill=tk.X)

    @property
    def body(self):
        return self._body

    def _toggle(self):
        if self._open:
            self._body.pack_forget()
            self._arrow.config(text="▸")
        else:
            self._body.pack(fill=tk.X)
            self._arrow.config(text="▾")
        self._open = not self._open


# ── Main app ──────────────────────────────────────────────────────────────────

class VoiceEnhancerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Voice Enhancer")
        self.root.geometry("780x920")
        self.root.minsize(700, 800)
        self.root.configure(bg=BG)

        self.root.option_add('*TCombobox*Listbox.background',       CARD)
        self.root.option_add('*TCombobox*Listbox.foreground',       TEXT)
        self.root.option_add('*TCombobox*Listbox.selectBackground', ACCENT)
        self.root.option_add('*TCombobox*Listbox.selectForeground', TEXT)

        # ── State ─────────────────────────────────────────────────────────────
        self.input_file  = None
        self.output_file = None
        self.processing  = False

        # Format / quality
        self.fmt_var     = tk.StringVar(value="M4A")
        self.quality_var = tk.StringVar(value="256 kbps")
        self.lufs_var    = tk.StringVar(value="-16 LUFS (YouTube/Podcast)")

        # Feature toggles
        self.use_demucs  = tk.BooleanVar(value=False)
        self.use_whisper = tk.BooleanVar(value=True)
        self.whisper_var = tk.StringVar(value="base")

        # EQ
        self.hpf_hz        = tk.DoubleVar(value=100.0)
        self.low_shelf_db  = tk.DoubleVar(value=-2.5)
        self.boxy_db       = tk.DoubleVar(value=-2.0)
        self.presence_db   = tk.DoubleVar(value=3.0)
        self.air_db        = tk.DoubleVar(value=2.5)

        # Compression
        self.comp1_threshold = tk.DoubleVar(value=-24.0)
        self.comp1_ratio     = tk.DoubleVar(value=2.0)
        self.comp2_threshold = tk.DoubleVar(value=-14.0)
        self.comp2_ratio     = tk.DoubleVar(value=4.0)

        # Saturation
        self.sat_drive = tk.DoubleVar(value=2.5)
        self.sat_wet   = tk.DoubleVar(value=0.25)

        self._configure_styles()
        self._build_ui()

    def _configure_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Dark.TCombobox',
                        fieldbackground=TRACK, background=TRACK,
                        foreground=TEXT, selectbackground=ACCENT,
                        selectforeground=TEXT, bordercolor=BORDER,
                        arrowcolor=TEXT, relief='flat', padding=5)
        style.map('Dark.TCombobox',
                  fieldbackground=[('readonly', TRACK)],
                  foreground=[('readonly', TEXT)],
                  background=[('active', TRACK)])

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _lbl(self, parent, text, size=12, weight='normal', color=TEXT, **kw):
        return tk.Label(parent, text=text, font=('Helvetica', size, weight),
                        bg=parent['bg'], fg=color, **kw)

    def _combo(self, parent, variable, values, width=16, on_change=None):
        cb = ttk.Combobox(parent, textvariable=variable, values=values,
                          state='readonly', width=width, style='Dark.TCombobox')
        if on_change:
            cb.bind('<<ComboboxSelected>>', lambda e: on_change(variable.get()))
        return cb

    def _toggle_row(self, parent, text, variable, subtitle=None):
        """Checkbox row with label."""
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill=tk.X, pady=(0, 6))

        cb = tk.Checkbutton(row, variable=variable, bg=CARD,
                            activebackground=CARD, fg=TEXT,
                            selectcolor=ACCENT, cursor='hand2')
        cb.pack(side=tk.LEFT)
        lbl = tk.Label(row, text=text, font=('Helvetica', 12, 'bold'),
                       bg=CARD, fg=TEXT, cursor='hand2')
        lbl.pack(side=tk.LEFT, padx=(4, 0))
        lbl.bind('<Button-1>', lambda e: variable.set(not variable.get()))

        if subtitle:
            tk.Label(row, text=subtitle, font=('Helvetica', 10),
                     bg=CARD, fg=MUTED).pack(side=tk.LEFT, padx=(10, 0))
        return row

    def _section_label(self, parent, text):
        tk.Label(parent, text=text, font=('Helvetica', 9, 'bold'),
                 bg=parent['bg'], fg=MUTED).pack(anchor=tk.W, pady=(0, 6))

    def _inline_btn(self, parent, text, command, primary=False):
        bg = ACCENT if primary else CARD
        fg = TEXT   if primary else MUTED
        hv = ACCENT_H if primary else BORDER
        btn = tk.Label(parent, text=text,
                       font=('Helvetica', 11, 'bold' if primary else 'normal'),
                       bg=bg, fg=fg, padx=14, pady=7, cursor='hand2')
        btn.bind('<Button-1>', lambda e: command())
        btn.bind('<Enter>',    lambda e: btn.config(bg=hv))
        btn.bind('<Leave>',    lambda e: btn.config(bg=bg))
        return btn

    def _knob_grid(self, parent, knobs_data):
        """Lay out Knob widgets in a 2-column grid."""
        grid = tk.Frame(parent, bg=CARD)
        grid.pack(fill=tk.X, pady=(4, 0))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        for i, (label, var, frm, to, res, unit) in enumerate(knobs_data):
            k = Knob(grid, label, var, frm, to, res, unit=unit)
            k.grid(row=i // 2, column=i % 2, sticky='ew', padx=(0, 8 if i % 2 == 0 else 0), pady=4)
        return grid

    # ── Build UI ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Scrollable canvas so all controls fit on smaller screens
        canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.root, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._wrap = tk.Frame(canvas, bg=BG)
        win_id = canvas.create_window((0, 0), window=self._wrap, anchor='nw')

        def _on_frame_configure(e):
            canvas.configure(scrollregion=canvas.bbox('all'))

        def _on_canvas_configure(e):
            canvas.itemconfig(win_id, width=e.width)

        self._wrap.bind('<Configure>', _on_frame_configure)
        canvas.bind('<Configure>', _on_canvas_configure)

        # Mouse-wheel scrolling
        def _on_mousewheel(e):
            canvas.yview_scroll(int(-1 * (e.delta / 120)), 'units')

        canvas.bind_all('<MouseWheel>', _on_mousewheel)

        wrap = tk.Frame(self._wrap, bg=BG, padx=28, pady=22)
        wrap.pack(fill=tk.BOTH, expand=True)

        # ── Header ────────────────────────────────────────────────────────────
        self._lbl(wrap, "Voice Enhancer", 24, 'bold').pack(anchor=tk.W)
        self._lbl(wrap, "Studio-quality processing  ·  fully local  ·  no cloud",
                  11, color=MUTED).pack(anchor=tk.W, pady=(3, 18))

        # ── Input / Output ────────────────────────────────────────────────────
        io_card = tk.Frame(wrap, bg=BORDER)
        io_card.pack(fill=tk.X, pady=(0, 10))
        io_inner = tk.Frame(io_card, bg=CARD, padx=18, pady=14)
        io_inner.pack(fill=tk.X, padx=1, pady=1)

        self._section_label(io_inner, "INPUT FILE")
        in_row = tk.Frame(io_inner, bg=CARD)
        in_row.pack(fill=tk.X, pady=(0, 10))
        self.input_label = self._lbl(in_row, "No file selected", color=MUTED)
        self.input_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.browse_btn = self._inline_btn(in_row, "Choose file", self.choose_input, primary=True)
        self.browse_btn.pack(side=tk.RIGHT)

        self._section_label(io_inner, "OUTPUT LOCATION")
        out_row = tk.Frame(io_inner, bg=CARD)
        out_row.pack(fill=tk.X)
        self.output_label = self._lbl(out_row, "Auto: same folder, _enhanced suffix", color=MUTED)
        self.output_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.output_btn = self._inline_btn(out_row, "Change", self.choose_output)
        self.output_btn.pack(side=tk.RIGHT)

        # ── Format / Quality / LUFS ───────────────────────────────────────────
        fq_sec = CollapsibleSection(wrap, "Output Format & Loudness")
        fq_sec.pack(fill=tk.X, pady=(0, 10))
        fq = fq_sec.body

        row1 = tk.Frame(fq, bg=CARD)
        row1.pack(fill=tk.X, pady=(0, 10))

        fmt_col = tk.Frame(row1, bg=CARD)
        fmt_col.pack(side=tk.LEFT)
        self._section_label(fmt_col, "FORMAT")
        SegmentedControl(fmt_col, ["M4A", "MP3"], self.fmt_var,
                         on_change=self._on_format_change).pack(anchor=tk.W)

        tk.Frame(row1, bg=CARD, width=24).pack(side=tk.LEFT)

        q_col = tk.Frame(row1, bg=CARD)
        q_col.pack(side=tk.LEFT)
        self._section_label(q_col, "QUALITY")
        self.quality_combo = self._combo(q_col, self.quality_var,
                                         FORMAT_QUALITIES["M4A"], width=13)
        self.quality_combo.pack(anchor=tk.W)

        tk.Frame(row1, bg=CARD, width=24).pack(side=tk.LEFT)

        lufs_col = tk.Frame(row1, bg=CARD)
        lufs_col.pack(side=tk.LEFT)
        self._section_label(lufs_col, "LOUDNESS TARGET")
        self._combo(lufs_col, self.lufs_var, LUFS_TARGETS, width=24).pack(anchor=tk.W)

        # ── AI Features ───────────────────────────────────────────────────────
        ai_sec = CollapsibleSection(wrap, "AI Features")
        ai_sec.pack(fill=tk.X, pady=(0, 10))
        ai = ai_sec.body

        self._toggle_row(ai, "Vocal Isolation (Demucs)",
                         self.use_demucs,
                         subtitle="Strips background music before processing  ·  ~5-10 min on CPU")

        whisper_row = tk.Frame(ai, bg=CARD)
        whisper_row.pack(fill=tk.X)

        self._toggle_row(whisper_row, "Transcription (Whisper)",
                         self.use_whisper,
                         subtitle="Saves .txt alongside output")

        tk.Frame(whisper_row, bg=CARD, width=12).pack(side=tk.LEFT)
        self._section_label(whisper_row, "MODEL")
        self._combo(whisper_row, self.whisper_var, WHISPER_MODELS, width=8).pack(
            side=tk.LEFT, padx=(4, 0))

        # ── EQ ────────────────────────────────────────────────────────────────
        eq_sec = CollapsibleSection(wrap, "EQ")
        eq_sec.pack(fill=tk.X, pady=(0, 10))

        self._knob_grid(eq_sec.body, [
            ("High-pass filter",  self.hpf_hz,       60,  300,  5,  " Hz"),
            ("Low-shelf cut",     self.low_shelf_db, -8,    0,  0.5, " dB"),
            ("Boxy cut (400 Hz)", self.boxy_db,      -8,    0,  0.5, " dB"),
            ("Presence (2.8 kHz)", self.presence_db,  0,    8,  0.5, " dB"),
            ("Air shelf (12 kHz)", self.air_db,       0,    8,  0.5, " dB"),
        ])

        # ── Compression ───────────────────────────────────────────────────────
        comp_sec = CollapsibleSection(wrap, "Compression")
        comp_sec.pack(fill=tk.X, pady=(0, 10))

        self._knob_grid(comp_sec.body, [
            ("Stage 1 threshold", self.comp1_threshold, -40, -6, 1, " dB"),
            ("Stage 1 ratio",     self.comp1_ratio,       1,  8, 0.5, ":1"),
            ("Stage 2 threshold", self.comp2_threshold,  -30, -6, 1, " dB"),
            ("Stage 2 ratio",     self.comp2_ratio,        1, 10, 0.5, ":1"),
        ])

        # ── Saturation ────────────────────────────────────────────────────────
        sat_sec = CollapsibleSection(wrap, "Saturation")
        sat_sec.pack(fill=tk.X, pady=(0, 10))

        self._knob_grid(sat_sec.body, [
            ("Drive",   self.sat_drive, 1.0,  6.0, 0.1, ""),
            ("Wet mix", self.sat_wet,   0.0,  1.0, 0.05, ""),
        ])

        # ── Progress ──────────────────────────────────────────────────────────
        prog_frame = tk.Frame(wrap, bg=BG)
        prog_frame.pack(fill=tk.X, pady=(4, 0))

        status_row = tk.Frame(prog_frame, bg=BG)
        status_row.pack(fill=tk.X, pady=(0, 7))
        self.status_label = self._lbl(status_row, "Ready", 11, color=MUTED)
        self.status_label.pack(side=tk.LEFT)
        self.pct_label = self._lbl(status_row, "", 11, color=MUTED)
        self.pct_label.pack(side=tk.RIGHT)

        self.progress_bar = ProgressBar(prog_frame)
        self.progress_bar.pack(fill=tk.X, pady=(0, 18))

        # ── Action buttons ────────────────────────────────────────────────────
        btn_row = tk.Frame(wrap, bg=BG)
        btn_row.pack(fill=tk.X, pady=(0, 24))

        self.process_btn = tk.Label(
            btn_row, text="Enhance Audio",
            font=('Helvetica', 14, 'bold'),
            bg=BORDER, fg=MUTED, padx=28, pady=12, cursor='arrow',
        )
        self.process_btn.pack(side=tk.LEFT)

        self.open_btn = tk.Label(
            btn_row, text="Show in Finder",
            font=('Helvetica', 12),
            bg=CARD, fg=MUTED, padx=16, pady=12, cursor='arrow',
        )
        self.open_btn.pack(side=tk.LEFT, padx=(14, 0))

    # ── Format helpers ────────────────────────────────────────────────────────

    def _on_format_change(self, fmt):
        self.quality_combo['values'] = FORMAT_QUALITIES[fmt]
        self.quality_var.set(FORMAT_QUALITIES[fmt][0])
        if self.output_file:
            p = Path(self.output_file)
            self.output_file = str(p.with_suffix(f'.{fmt.lower()}'))
            self.output_label.config(text=Path(self.output_file).name, fg=TEXT)

    def _auto_output(self, input_path):
        p   = Path(input_path)
        ext = self.fmt_var.get().lower()
        self.output_file = str(p.parent / f"{p.stem}_enhanced.{ext}")
        self.output_label.config(text=Path(self.output_file).name, fg=TEXT)

    # ── File pickers ──────────────────────────────────────────────────────────

    def choose_input(self):
        path = filedialog.askopenfilename(
            title="Select audio file",
            filetypes=[("Audio files", "*.wav *.mp3 *.m4a *.flac *.ogg *.aiff *.wma"),
                       ("All files", "*.*")]
        )
        if path:
            self.input_file = path
            self.input_label.config(text=Path(path).name, fg=TEXT)
            self._auto_output(path)
            self._set_process_enabled(True)

    def choose_output(self):
        fmt  = self.fmt_var.get()
        path = filedialog.asksaveasfilename(
            title="Save enhanced audio as...",
            defaultextension=f".{fmt.lower()}",
            filetypes=[(f"{fmt} file", f"*.{fmt.lower()}"), ("All files", "*.*")]
        )
        if path:
            self.output_file = path
            self.output_label.config(text=Path(path).name, fg=TEXT)

    # ── Button state ──────────────────────────────────────────────────────────

    def _set_process_enabled(self, enabled: bool):
        if enabled:
            self.process_btn.config(bg=ACCENT, fg=TEXT, cursor='hand2')
            self.process_btn.bind('<Button-1>', lambda e: self.start_processing())
            self.process_btn.bind('<Enter>',    lambda e: self.process_btn.config(bg=ACCENT_H))
            self.process_btn.bind('<Leave>',    lambda e: self.process_btn.config(bg=ACCENT))
        else:
            self.process_btn.config(bg=BORDER, fg=MUTED, cursor='arrow')
            self.process_btn.unbind('<Button-1>')
            self.process_btn.unbind('<Enter>')
            self.process_btn.unbind('<Leave>')

    def _set_open_enabled(self, enabled: bool):
        if enabled:
            self.open_btn.config(fg=TEXT, cursor='hand2')
            self.open_btn.bind('<Button-1>', lambda e: self.show_output())
            self.open_btn.bind('<Enter>',    lambda e: self.open_btn.config(fg=ACCENT_H))
            self.open_btn.bind('<Leave>',    lambda e: self.open_btn.config(fg=TEXT))
        else:
            self.open_btn.config(fg=MUTED, cursor='arrow')
            self.open_btn.unbind('<Button-1>')
            self.open_btn.unbind('<Enter>')
            self.open_btn.unbind('<Leave>')

    def _set_browse_enabled(self, enabled: bool):
        if enabled:
            self.browse_btn.config(bg=ACCENT, fg=TEXT, cursor='hand2')
            self.browse_btn.bind('<Button-1>', lambda e: self.choose_input())
            self.browse_btn.bind('<Enter>',    lambda e: self.browse_btn.config(bg=ACCENT_H))
            self.browse_btn.bind('<Leave>',    lambda e: self.browse_btn.config(bg=ACCENT))
        else:
            self.browse_btn.config(bg=BORDER, fg=MUTED, cursor='arrow')
            self.browse_btn.unbind('<Button-1>')
            self.browse_btn.unbind('<Enter>')
            self.browse_btn.unbind('<Leave>')

    # ── Processing ────────────────────────────────────────────────────────────

    def start_processing(self):
        if self.processing:
            return
        if not self.input_file or not self.output_file:
            messagebox.showwarning("Missing file", "Please select an input file first.")
            return
        self.processing = True
        self._set_process_enabled(False)
        self._set_browse_enabled(False)
        self._set_open_enabled(False)
        self.output_btn.config(cursor='arrow')
        threading.Thread(target=self._process_thread, daemon=True).start()

    def _process_thread(self):
        try:
            result = process_audio(
                input_path       = self.input_file,
                output_path      = self.output_file,
                fmt              = self.fmt_var.get(),
                quality          = self.quality_var.get(),
                lufs_target      = LUFS_VALUES[self.lufs_var.get()],
                use_demucs       = self.use_demucs.get(),
                use_whisper      = self.use_whisper.get(),
                whisper_model    = self.whisper_var.get(),
                hpf_hz           = self.hpf_hz.get(),
                low_shelf_db     = self.low_shelf_db.get(),
                boxy_db          = self.boxy_db.get(),
                presence_db      = self.presence_db.get(),
                air_db           = self.air_db.get(),
                comp1_threshold  = self.comp1_threshold.get(),
                comp1_ratio      = self.comp1_ratio.get(),
                comp2_threshold  = self.comp2_threshold.get(),
                comp2_ratio      = self.comp2_ratio.get(),
                sat_drive        = self.sat_drive.get(),
                sat_wet          = self.sat_wet.get(),
                progress_callback= self._update_progress,
            )
            self.root.after(0, self._on_complete, result)
        except Exception as e:
            tb = traceback.format_exc()
            self.root.after(0, self._on_error, str(e), tb)

    def _update_progress(self, message, percent):
        self.root.after(0, lambda m=message, p=percent: self._set_progress(m, p))

    def _set_progress(self, message, percent):
        self.status_label.config(text=message, fg=TEXT)
        self.pct_label.config(text=f"{int(percent)}%", fg=MUTED)
        self.progress_bar.set(percent)

    def _restore_ui(self):
        self.processing = False
        self._set_process_enabled(True)
        self._set_browse_enabled(True)
        self._set_open_enabled(True)
        self.output_btn.config(cursor='hand2')

    def _on_complete(self, result):
        self._restore_ui()
        self.status_label.config(text="Enhancement complete", fg=SUCCESS)
        self.pct_label.config(text="100%", fg=SUCCESS)

        lines = [
            "Enhancement complete!\n",
            f"Format:  {self.fmt_var.get()}  ·  {self.quality_var.get()}",
            f"Input:   {result['input_loudness']:.1f} LUFS",
            f"Output:  {result['output_loudness']:.1f} LUFS",
            f"Rate:    {result['sample_rate']} Hz",
            f"\nSaved to:\n{self.output_file}",
        ]
        if result.get('transcript'):
            lines.append(f"\nTranscript saved alongside output.")

        messagebox.showinfo("Done", "\n".join(lines))

    def _on_error(self, error_msg, tb):
        self._restore_ui()
        self.status_label.config(text="Error", fg=ERRCLR)
        self.pct_label.config(text="", fg=MUTED)
        self.progress_bar.set(0)
        messagebox.showerror(
            "Processing failed",
            f"Something went wrong:\n\n{error_msg}\n\nCheck the terminal for details."
        )
        print("\n--- ERROR ---", file=sys.stderr)
        print(tb, file=sys.stderr)

    def show_output(self):
        if self.output_file and os.path.exists(self.output_file):
            subprocess.run(["open", "-R", self.output_file], check=False)


def main():
    root = tk.Tk()
    VoiceEnhancerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
