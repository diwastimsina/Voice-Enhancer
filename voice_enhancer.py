"""
Voice Enhancer - Local audio enhancement for podcast/YouTube quality
Runs entirely on your machine. No cloud, no API keys.

Pipeline:
1. Load audio (any format via ffmpeg)
2. Noise suppression (DeepFilterNet)
3. Noise gate — silence residual room tone during pauses
4. High-pass filter at 100 Hz (remove rumble)
5. Low-mid mud cut, boxy-range cut
6. Presence boost (2.8 kHz) + air shelf (12 kHz)
7. Two-stage compression: transparent catch + glue
8. Dynamic de-esser — split-band, envelope-follower driven
9. Tape-style soft saturation — tanh harmonic warmth
10. Limiter at -1 dBFS
11. Loudness normalization to -16 LUFS
12. Encode to M4A or MP3 via ffmpeg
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

FORMAT_QUALITIES = {
    "M4A": ["256 kbps", "128 kbps", "96 kbps"],
    "MP3": ["320 kbps", "192 kbps", "128 kbps"],
}
BITRATES = {
    "M4A": {"256 kbps": "256k", "128 kbps": "128k", "96 kbps": "96k"},
    "MP3": {"320 kbps": "320k", "192 kbps": "192k", "128 kbps": "128k"},
}


# ── Audio helpers ─────────────────────────────────────────────────────────────

def _to_wav(input_path: str) -> tuple[str, bool]:
    """Convert non-WAV/FLAC to 48 kHz mono WAV via ffmpeg. Returns (path, needs_cleanup)."""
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


def _dynamic_deesser(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Split-band dynamic de-esser.
    Isolates the 5-10 kHz sibilance band, detects energy with a
    smoothed envelope follower, and applies gain reduction only to
    that band when it crosses the threshold — leaving everything else
    completely untouched.
    """
    from scipy.signal import butter, sosfiltfilt

    sos_lp = butter(4, 5000,          btype='low',  fs=sr, output='sos')
    sos_hp = butter(4, 5000,          btype='high', fs=sr, output='sos')
    sos_det = butter(2, [6000, 9000], btype='band', fs=sr, output='sos')

    a_attack  = np.exp(-1.0 / (sr * 0.002))   # 2 ms attack
    a_release = np.exp(-1.0 / (sr * 0.040))   # 40 ms release
    threshold = 10 ** (-22.0 / 20.0)
    ratio     = 4.0

    result = np.empty_like(audio)
    for ch in range(audio.shape[0]):
        sig       = audio[ch].astype(np.float64)
        low_band  = sosfiltfilt(sos_lp,  sig)
        high_band = sosfiltfilt(sos_hp,  sig)
        det_sig   = np.abs(sosfiltfilt(sos_det, sig))

        # Envelope follower
        env = np.zeros(len(det_sig))
        for i in range(1, len(det_sig)):
            c = a_attack if det_sig[i] > env[i - 1] else a_release
            env[i] = c * env[i - 1] + (1.0 - c) * det_sig[i]

        # Gain reduction on the high band only
        db_above  = np.where(env > threshold,
                             20.0 * np.log10(np.maximum(env / threshold, 1.0)), 0.0)
        gain      = 10 ** (-(db_above * (1.0 - 1.0 / ratio)) / 20.0)
        result[ch] = (low_band + high_band * gain).astype(np.float32)

    return result


def _soft_saturate(audio: np.ndarray, drive: float = 2.5, wet: float = 0.25) -> np.ndarray:
    """
    Tape-style soft saturation via tanh clipping.
    Adds even-order harmonics for warmth without making things harsh.
    drive controls how far into saturation; wet is the dry/wet mix.
    """
    saturated = np.tanh(drive * audio) / drive
    return ((1.0 - wet) * audio + wet * saturated).astype(np.float32)


def _encode(wav_path: str, output_path: str, fmt: str, quality: str):
    """Encode a WAV to MP3 or M4A (AAC) using ffmpeg."""
    bitrate = BITRATES[fmt][quality]
    if fmt == "MP3":
        cmd = ['ffmpeg', '-y', '-i', wav_path, '-codec:a', 'libmp3lame',
               '-b:a', bitrate, output_path]
    else:
        cmd = ['ffmpeg', '-y', '-i', wav_path, '-codec:a', 'aac',
               '-b:a', bitrate, output_path]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"Encoding failed:\n{r.stderr.decode()}")


def process_audio(input_path: str, output_path: str, fmt: str, quality: str,
                  progress_callback=None):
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

    update("Loading AI model...", 5)
    model, df_state, _ = init_df()

    update("Loading audio...", 15)
    load_path, tmp_created = _to_wav(input_path)
    try:
        audio, _ = load_audio(load_path, sr=df_state.sr())
    finally:
        if tmp_created:
            os.unlink(load_path)

    update("Removing background noise...", 32)
    enhanced = enhance(model, df_state, audio)

    enhanced_np = enhanced.cpu().numpy()
    if enhanced_np.ndim == 1:
        enhanced_np = enhanced_np.reshape(1, -1)
    sr = df_state.sr()

    update("EQ and compression...", 50)
    board = Pedalboard([
        # Kill residual noise and room tone during pauses
        NoiseGate(threshold_db=-40.0, ratio=10.0, attack_ms=10.0, release_ms=200.0),

        # Remove rumble and handling noise
        HighpassFilter(cutoff_frequency_hz=100),

        # Tame muddy low-mids
        LowShelfFilter(cutoff_frequency_hz=200, gain_db=-2.5),

        # Cut boxy resonance
        PeakFilter(cutoff_frequency_hz=400, gain_db=-2.0, q=1.2),

        # Presence boost: voice intelligibility and cut-through
        PeakFilter(cutoff_frequency_hz=2800, gain_db=3.0, q=0.7),

        # Air shelf: openness and brightness
        HighShelfFilter(cutoff_frequency_hz=12000, gain_db=2.5),

        # Stage 1: gentle transparent compression to catch peaks
        Compressor(threshold_db=-24.0, ratio=2.0, attack_ms=3.0, release_ms=80.0),

        # Make-up gain
        Gain(gain_db=3.0),

        # Stage 2: glue compression to even out dynamics
        Compressor(threshold_db=-14.0, ratio=4.0, attack_ms=8.0, release_ms=150.0),
    ])

    processed = board(enhanced_np.astype(np.float32), sr)

    update("Dynamic de-essing...", 65)
    processed = _dynamic_deesser(processed, sr)

    update("Harmonic saturation...", 73)
    processed = _soft_saturate(processed)

    # Final limiter after the numpy passes so any saturation peaks are caught
    limiter = Pedalboard([Limiter(threshold_db=-1.0, release_ms=80.0)])
    processed = limiter(processed.astype(np.float32), sr)

    update("Normalizing loudness...", 82)

    if processed.ndim == 2 and processed.shape[0] == 1:
        loudness_input = processed[0]
    elif processed.ndim == 2:
        loudness_input = processed.T
    else:
        loudness_input = processed

    meter = pyln.Meter(sr)
    current_loudness = meter.integrated_loudness(loudness_input)
    normalized = pyln.normalize.loudness(loudness_input, current_loudness, -16.0)

    final = normalized.reshape(1, -1) if normalized.ndim == 1 else normalized.T

    peak = np.abs(final).max()
    ceiling = 10 ** (-1.0 / 20)
    if peak > ceiling:
        final = final * (ceiling / peak)

    update(f"Encoding to {fmt}...", 94)

    tmp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    tmp_wav.close()
    try:
        sf.write(tmp_wav.name, final.T, sr, subtype='PCM_16')
        _encode(tmp_wav.name, output_path, fmt, quality)
    finally:
        os.unlink(tmp_wav.name)

    update("Done", 100)
    return {
        'input_loudness': float(current_loudness),
        'output_loudness': -16.0,
        'sample_rate': sr,
    }


# ── UI components ─────────────────────────────────────────────────────────────

class ProgressBar(tk.Canvas):
    """Thin custom progress bar with rounded ends."""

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
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 4:
            return
        self._rrect(0, 0, w, h, 4, TRACK)
        fill_w = int(w * self._pct / 100)
        if fill_w >= 4:
            color = SUCCESS if self._pct >= 100 else ACCENT
            self._rrect(0, 0, fill_w, h, 4, color)

    def _rrect(self, x1, y1, x2, y2, r, color):
        r = min(r, (x2 - x1) // 2, (y2 - y1) // 2)
        kw = dict(fill=color, outline='')
        self.create_arc(x1,      y1,      x1+2*r, y1+2*r, start=90,  extent=90, style='pieslice', **kw)
        self.create_arc(x2-2*r,  y1,      x2,     y1+2*r, start=0,   extent=90, style='pieslice', **kw)
        self.create_arc(x1,      y2-2*r,  x1+2*r, y2,     start=180, extent=90, style='pieslice', **kw)
        self.create_arc(x2-2*r,  y2-2*r,  x2,     y2,     start=270, extent=90, style='pieslice', **kw)
        self.create_rectangle(x1+r, y1,   x2-r,   y2,   **kw)
        self.create_rectangle(x1,   y1+r, x2,     y2-r, **kw)


class SegmentedControl(tk.Frame):
    """Pill-style toggle between two or more options."""

    def __init__(self, parent, options, variable, on_change=None, **kw):
        super().__init__(parent, bg=TRACK, padx=3, pady=3, **kw)
        self.variable = variable
        self.on_change = on_change
        self.btns = {}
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
            btn.config(
                bg=ACCENT if opt == cur else TRACK,
                fg=TEXT   if opt == cur else MUTED,
            )


# ── Main app ──────────────────────────────────────────────────────────────────

class VoiceEnhancerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Voice Enhancer")
        self.root.geometry("700x600")
        self.root.minsize(600, 540)
        self.root.configure(bg=BG)

        # Style the combobox popup list
        self.root.option_add('*TCombobox*Listbox.background',       CARD)
        self.root.option_add('*TCombobox*Listbox.foreground',       TEXT)
        self.root.option_add('*TCombobox*Listbox.selectBackground', ACCENT)
        self.root.option_add('*TCombobox*Listbox.selectForeground', TEXT)

        self.input_file  = None
        self.output_file = None
        self.processing  = False
        self.fmt_var     = tk.StringVar(value="M4A")
        self.quality_var = tk.StringVar(value="256 kbps")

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

    # ── Layout helpers ────────────────────────────────────────────────────────

    def _card(self, parent, pady=(0, 10)):
        """Return an inner frame styled as a dark card."""
        outer = tk.Frame(parent, bg=BORDER)
        outer.pack(fill=tk.X, pady=pady)
        inner = tk.Frame(outer, bg=CARD, padx=18, pady=14)
        inner.pack(fill=tk.X, padx=1, pady=1)
        return inner

    def _lbl(self, parent, text, size=12, weight='normal', color=TEXT, **kw):
        return tk.Label(parent, text=text, font=('Helvetica', size, weight),
                        bg=parent['bg'], fg=color, **kw)

    def _inline_btn(self, parent, text, command, primary=False):
        """Small label-button with hover."""
        bg = ACCENT if primary else CARD
        fg = TEXT   if primary else MUTED
        hv = ACCENT_H if primary else TEXT
        btn = tk.Label(parent, text=text, font=('Helvetica', 11, 'bold' if primary else 'normal'),
                       bg=bg, fg=fg, padx=14, pady=6, cursor='hand2')
        btn.bind('<Button-1>', lambda e: command())
        btn.bind('<Enter>',    lambda e: btn.config(fg=TEXT if not primary else TEXT, bg=hv if primary else BORDER))
        btn.bind('<Leave>',    lambda e: btn.config(fg=fg, bg=bg))
        return btn

    # ── Build UI ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        wrap = tk.Frame(self.root, bg=BG, padx=28, pady=22)
        wrap.pack(fill=tk.BOTH, expand=True)

        # Header
        self._lbl(wrap, "Voice Enhancer", 24, 'bold').pack(anchor=tk.W)
        self._lbl(wrap, "Studio-quality processing  ·  fully local  ·  no cloud",
                  11, color=MUTED).pack(anchor=tk.W, pady=(3, 20))

        # ── Input card ────────────────────────────────────────────────────────
        ic = self._card(wrap)
        self._lbl(ic, "INPUT FILE", 9, color=MUTED).pack(anchor=tk.W, pady=(0, 6))

        file_row = tk.Frame(ic, bg=CARD)
        file_row.pack(fill=tk.X)

        self.input_label = self._lbl(file_row, "No file selected", color=MUTED)
        self.input_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.browse_btn = self._inline_btn(file_row, "Choose file", self.choose_input, primary=True)
        self.browse_btn.pack(side=tk.RIGHT)

        # ── Output card ───────────────────────────────────────────────────────
        oc = self._card(wrap)
        self._lbl(oc, "OUTPUT LOCATION", 9, color=MUTED).pack(anchor=tk.W, pady=(0, 6))

        out_row = tk.Frame(oc, bg=CARD)
        out_row.pack(fill=tk.X)

        self.output_label = self._lbl(out_row, "Auto: same folder, _enhanced suffix", color=MUTED)
        self.output_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.output_btn = self._inline_btn(out_row, "Change", self.choose_output)
        self.output_btn.pack(side=tk.RIGHT)

        # ── Format + Quality card ─────────────────────────────────────────────
        fq = self._card(wrap)
        row = tk.Frame(fq, bg=CARD)
        row.pack(fill=tk.X)

        fmt_col = tk.Frame(row, bg=CARD)
        fmt_col.pack(side=tk.LEFT)
        self._lbl(fmt_col, "FORMAT", 9, color=MUTED).pack(anchor=tk.W, pady=(0, 6))
        SegmentedControl(fmt_col, ["M4A", "MP3"], self.fmt_var,
                         on_change=self._on_format_change).pack(anchor=tk.W)

        tk.Frame(row, bg=CARD, width=28).pack(side=tk.LEFT)

        q_col = tk.Frame(row, bg=CARD)
        q_col.pack(side=tk.LEFT)
        self._lbl(q_col, "QUALITY", 9, color=MUTED).pack(anchor=tk.W, pady=(0, 6))
        self.quality_combo = ttk.Combobox(
            q_col, textvariable=self.quality_var,
            values=FORMAT_QUALITIES["M4A"],
            state='readonly', width=13, style='Dark.TCombobox',
        )
        self.quality_combo.pack(anchor=tk.W)

        # ── Progress area ─────────────────────────────────────────────────────
        prog = tk.Frame(wrap, bg=BG)
        prog.pack(fill=tk.X, pady=(6, 0))

        status_row = tk.Frame(prog, bg=BG)
        status_row.pack(fill=tk.X, pady=(0, 7))
        self.status_label = self._lbl(status_row, "Ready", 11, color=MUTED)
        self.status_label.pack(side=tk.LEFT)
        self.pct_label = self._lbl(status_row, "", 11, color=MUTED)
        self.pct_label.pack(side=tk.RIGHT)

        self.progress_bar = ProgressBar(prog)
        self.progress_bar.pack(fill=tk.X, pady=(0, 20))

        # ── Action buttons ────────────────────────────────────────────────────
        btn_row = tk.Frame(wrap, bg=BG)
        btn_row.pack(fill=tk.X)

        self.process_btn = tk.Label(
            btn_row, text="Enhance Audio",
            font=('Helvetica', 14, 'bold'),
            bg=BORDER, fg=MUTED, padx=28, pady=11, cursor='arrow',
        )
        self.process_btn.pack(side=tk.LEFT)

        self.open_btn = tk.Label(
            btn_row, text="Show in Finder",
            font=('Helvetica', 12),
            bg=CARD, fg=MUTED, padx=16, pady=11, cursor='arrow',
        )
        self.open_btn.pack(side=tk.LEFT, padx=(14, 0))

    # ── Format / output path ──────────────────────────────────────────────────

    def _on_format_change(self, fmt):
        self.quality_combo['values'] = FORMAT_QUALITIES[fmt]
        self.quality_var.set(FORMAT_QUALITIES[fmt][0])
        if self.output_file:
            p = Path(self.output_file)
            self.output_file = str(p.with_suffix(f'.{fmt.lower()}'))
            self.output_label.config(text=Path(self.output_file).name, fg=TEXT)

    def _auto_output(self, input_path):
        p = Path(input_path)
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
        fmt = self.fmt_var.get()
        path = filedialog.asksaveasfilename(
            title="Save enhanced audio as...",
            defaultextension=f".{fmt.lower()}",
            filetypes=[(f"{fmt} file", f"*.{fmt.lower()}"), ("All files", "*.*")]
        )
        if path:
            self.output_file = path
            self.output_label.config(text=Path(path).name, fg=TEXT)

    # ── Button state management ───────────────────────────────────────────────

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
        self.output_btn.config(fg=MUTED, cursor='arrow')
        self.output_btn.unbind('<Button-1>')
        threading.Thread(target=self._process_thread, daemon=True).start()

    def _process_thread(self):
        try:
            result = process_audio(
                self.input_file, self.output_file,
                self.fmt_var.get(), self.quality_var.get(),
                progress_callback=self._update_progress,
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
        self.output_btn.config(fg=MUTED, cursor='hand2')
        self.output_btn.bind('<Button-1>', lambda e: self.choose_output())
        self.output_btn.bind('<Enter>',    lambda e: self.output_btn.config(fg=TEXT))
        self.output_btn.bind('<Leave>',    lambda e: self.output_btn.config(fg=MUTED))

    def _on_complete(self, result):
        self._restore_ui()
        self.status_label.config(text="Enhancement complete", fg=SUCCESS)
        self.pct_label.config(text="100%", fg=SUCCESS)
        fmt = self.fmt_var.get()
        q   = self.quality_var.get()
        messagebox.showinfo("Done", (
            f"Enhancement complete!\n\n"
            f"Format: {fmt}  ·  {q}\n"
            f"Input loudness:   {result['input_loudness']:.1f} LUFS\n"
            f"Output loudness:  {result['output_loudness']:.1f} LUFS\n"
            f"Sample rate:      {result['sample_rate']} Hz\n\n"
            f"Saved to:\n{self.output_file}"
        ))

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
