
# generates the README figures in docs/ from the real encoder/decoder code
#   python make_figures.py

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

from encoding_table import CHAR_FREQ_TABLE, LOW_FREQS, MID_FREQS, HIGH_FREQS, CASE_FREQS, FS, N_SAMPLES
from encoder import encode_string
from decoder import _FILTER_BANK, fft_decode, filter_bank_decode

OUT = "docs"
WORD = "Hello DSP"

GROUP_COLORS = {"case": "#8e6bbf", "low": "#2f7fd8", "mid": "#1fa37a", "high": "#e8803a"}
GROUP_OF = {**{f: "case" for f in CASE_FREQS}, **{f: "low" for f in LOW_FREQS},
            **{f: "mid" for f in MID_FREQS}, **{f: "high" for f in HIGH_FREQS}}
INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def char_tones(ch):
    low, mid, high = CHAR_FREQ_TABLE[ch.lower()]
    case = 200 if ch.isupper() else 100
    return {"case": case, "low": low, "mid": mid, "high": high}


def awgn(x, snr_db, rng):
    p = np.mean(x ** 2) / (10 ** (snr_db / 10))
    return x + rng.normal(0, np.sqrt(p), x.shape)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


# 1. hero: waveform + spectrogram of a whole word
def fig_hero():
    x = encode_string(WORD)
    t = np.arange(len(x)) / FS * 1000
    seg_ms = N_SAMPLES / FS * 1000

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 2], "hspace": 0.08})
    for i, ch in enumerate(WORD):
        if i % 2 == 0:
            ax1.axvspan(i * seg_ms, (i + 1) * seg_ms, color="#f3f4f6", lw=0)
        ax1.text((i + 0.5) * seg_ms, 1.12, "␣" if ch == " " else ch, ha="center", va="bottom",
                 fontsize=15, fontweight="bold", color=INK)
    ax1.plot(t, x, color="#2f7fd8", lw=0.6)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_ylabel("amplitude")
    ax1.set_title(f'"{WORD}" encoded as audio: one 40 ms burst of four tones per character', pad=34)

    # 16 ms window: short enough for sharp 40 ms boundaries, long enough to separate tones
    f, tt, S = signal.spectrogram(x, fs=FS, nperseg=128, noverlap=124, nfft=2048, window="hann",
                                  mode="magnitude")
    S_db = 20 * np.log10(S + 1e-10)
    half = 64 / FS * 1000
    ax2.imshow(S_db, origin="lower", aspect="auto", cmap="magma",
               extent=[tt[0] * 1000 - half, tt[-1] * 1000 + half, 0, FS / 2],
               vmin=S_db.max() - 40, vmax=S_db.max())
    ax2.set_xlim(0, len(x) / FS * 1000)
    ax2.set_ylim(0, 4000)
    ax2.set_yticks([100, 400, 800, 1200, 1600, 2000, 2400, 4000])
    ax2.set_ylabel("frequency (Hz)")
    ax2.set_xlabel("time (ms)")
    ax2.grid(False)
    for i in range(1, len(WORD)):
        ax2.axvline(i * seg_ms, color="white", lw=0.6, alpha=0.35)
        ax1.axvline(i * seg_ms, color=GRID, lw=0.6)
    save(fig, "hero_waveform_spectrogram.png")


# 2. anatomy of one character: four cosines -> sum -> spectrum
def fig_anatomy(ch="H"):
    tones = char_tones(ch)
    n = np.arange(N_SAMPLES)
    t = n / FS * 1000
    show = t <= 20  # first 20 ms is enough to see the shapes

    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(5, 2, width_ratios=[1.15, 1], hspace=0.25, wspace=0.18)
    total = np.zeros(N_SAMPLES)
    for row, (g, f0) in enumerate(tones.items()):
        y = np.cos(2 * np.pi * f0 * n / FS)
        total += y / 4
        ax = fig.add_subplot(gs[row, 0])
        ax.plot(t[show], y[show], color=GROUP_COLORS[g], lw=1.4)
        ax.set_ylim(-1.3, 1.3)
        ax.set_yticks([])
        ax.set_xticklabels([])
        ax.text(0.995, 0.92, f"{g}  {f0} Hz", transform=ax.transAxes, ha="right", va="top",
                fontsize=9.5, fontweight="bold", color=GROUP_COLORS[g],
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        if row == 0:
            ax.set_title(f"Anatomy of '{ch}': four cosines...", loc="left")
    ax = fig.add_subplot(gs[4, 0])
    ax.plot(t[show], total[show], color=INK, lw=1.4)
    ax.set_yticks([])
    ax.set_xlabel("time (ms)")
    ax.text(0.995, 0.92, "sum / 4", transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, fontweight="bold", color=INK,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))

    ax = fig.add_subplot(gs[:, 1])
    spec = np.abs(np.fft.rfft(total)) / (N_SAMPLES / 2)
    freqs = np.fft.rfftfreq(N_SAMPLES, 1 / FS)
    ax.plot(freqs, spec, color=MUTED, lw=0.8)
    for i, (g, f0) in enumerate(tones.items()):
        k = int(round(f0 / (FS / N_SAMPLES)))
        ax.vlines(f0, 0, spec[k], color=GROUP_COLORS[g], lw=3)
        ax.plot(f0, spec[k], "o", color=GROUP_COLORS[g], ms=7)
        ax.annotate(f"{g}\n{f0} Hz", (f0, spec[k]), textcoords="offset points",
                    xytext=(0, 10 + 30 * (i % 2)), ha="center", fontsize=9,
                    color=GROUP_COLORS[g], fontweight="bold")
    ax.set_xlim(0, 4100)
    ax.set_ylim(0, 0.42)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("|X(f)|")
    ax.set_title("...one clean peak per tone (320-pt FFT, 25 Hz bins)", loc="left")
    save(fig, "character_anatomy.png")


# 3. the resonator filter bank's frequency response
def fig_filter_bank():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for f0, (b, a) in sorted(_FILTER_BANK.items()):
        w, h = signal.freqz(b, a, worN=4096, fs=FS)
        ax.plot(w, 20 * np.log10(np.abs(h) + 1e-12), color=GROUP_COLORS[GROUP_OF[f0]], lw=1.6)
        ax.text(f0, 1.2, str(f0), ha="center", fontsize=8.5, color=GROUP_COLORS[GROUP_OF[f0]],
                fontweight="bold", rotation=90 if f0 < 300 else 0)
    for g in ["case", "low", "mid", "high"]:
        ax.plot([], [], color=GROUP_COLORS[g], lw=3, label=g)
    ax.legend(ncol=4, loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.32))
    ax.set_xlim(0, 4050)
    ax.set_ylim(-40, 5)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("gain (dB)")
    ax.set_title("Decoder 2: eleven pole-zero resonators (r = 0.985), one per tone", loc="left", pad=16)
    save(fig, "filter_bank_response.png")


# 4. the same character as noise rises
def fig_noise(ch="e"):
    rng = np.random.default_rng(7)
    clean = encode_string(ch)
    tones = char_tones(ch)
    n = np.arange(N_SAMPLES)
    freqs = np.fft.rfftfreq(N_SAMPLES, 1 / FS)
    levels = [("clean", None), ("0 dB SNR", 0), ("-10 dB SNR", -10)]

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2), gridspec_kw={"hspace": 0.45, "wspace": 0.12})
    for col, (label, snr) in enumerate(levels):
        x = clean if snr is None else awgn(clean, snr, rng)
        word = encode_string("hello world")
        wx = word if snr is None else awgn(word, snr, rng)
        decoded = fft_decode(wx)
        ax = axes[0, col]
        ax.plot(n / FS * 1000, x, color="#2f7fd8", lw=0.7)
        ax.set_ylim(-4, 4)
        ax.set_title(label, loc="left")
        ax.set_xlabel("time (ms)")
        if col:
            ax.set_yticklabels([])
        ax = axes[1, col]
        spec = np.abs(np.fft.rfft(x)) / (N_SAMPLES / 2)
        ax.plot(freqs, spec, color=MUTED, lw=0.8)
        for g, f0 in tones.items():
            k = int(round(f0 / (FS / N_SAMPLES)))
            ax.plot(f0, spec[k], "o", color=GROUP_COLORS[g], ms=6)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(0, 4100)
        ax.set_xlabel("frequency (Hz)")
        if col:
            ax.set_yticklabels([])
        ok = decoded == "hello world"
        ax.text(0.98, 0.95, f'decodes "hello world" as\n"{decoded}"', transform=ax.transAxes,
                ha="right", va="top", fontsize=9, family="DejaVu Sans Mono",
                color="#1fa37a" if ok else "#d64545",
                bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.35"))
    axes[0, 0].set_ylabel("amplitude")
    axes[1, 0].set_ylabel("|X(f)|")
    fig.suptitle(f"Letter '{ch}' under growing noise: the tone peaks (dots) sink into the floor",
                 x=0.125, ha="left", fontweight="bold", fontsize=12, color=INK, y=0.99)
    save(fig, "noise_effect.png")


# 5. the code book as a grid
def fig_codebook():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.grid(False)
    ax.set_axis_off()
    for i, low in enumerate(LOW_FREQS):
        for j, mid in enumerate(MID_FREQS):
            for k, high in enumerate(HIGH_FREQS):
                ch = {v: c for c, v in CHAR_FREQ_TABLE.items()}[(low, mid, high)]
                x = i * 3.6 + k
                y = 2 - j
                ax.add_patch(plt.Rectangle((x + 0.05, y + 0.05), 0.9, 0.9, fc="#f3f4f6",
                                           ec=GROUP_COLORS["high"] if high == 4000 else GRID, lw=1.2))
                ax.text(x + 0.5, y + 0.5, "␣" if ch == " " else ch, ha="center", va="center",
                        fontsize=16, fontweight="bold", color=INK)
        ax.text(i * 3.6 + 1.5, 3.25, f"low {low} Hz", ha="center", fontsize=10.5,
                fontweight="bold", color=GROUP_COLORS["low"])
        for k, high in enumerate(HIGH_FREQS):
            ax.text(i * 3.6 + k + 0.5, -0.25, f"{high}", ha="center", fontsize=8.5,
                    color=GROUP_COLORS["high"])
    for j, mid in enumerate(MID_FREQS):
        ax.text(-0.15, 2 - j + 0.5, f"mid {mid}", ha="right", va="center", fontsize=9.5,
                fontweight="bold", color=GROUP_COLORS["mid"])
    ax.text(5.3, -0.7, "high (Hz) along each row  ·  outlined: 4000 Hz tone at Nyquist, cosine required",
            ha="center", fontsize=9, color=MUTED)
    ax.set_xlim(-1.6, 10.9)
    ax.set_ylim(-0.9, 3.6)
    ax.set_title("The code book: 3 × 3 × 3 tone triples for a–z and space (+100/200 Hz case tone)",
                 loc="left", fontweight="bold", fontsize=12, color=INK)
    save(fig, "codebook.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_hero()
    fig_anatomy()
    fig_filter_bank()
    fig_noise()
    fig_codebook()
