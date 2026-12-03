
# competition WAV decoder -- decodes at native rate, no resampling needed
# frequency groups reverse-engineered from the competition WAV files (differs from encoding_table.py):
#   low  : 400, 600, 800 Hz
#   mid  : 1000, 1200, 1500 Hz
#   high : 2000, 3000, 4000 Hz
# same alphabetical mapping as encoding_table.py, just different frequencies. all chars treated as lowercase.

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
import sys
import os
import glob

LOW_FREQS = [400, 600, 800]
MID_FREQS = [1000, 1200, 1500]
HIGH_FREQS = [2000, 3000, 4000]

LETTERS = 'abcdefghijklmnopqrstuvwxyz '
CHAR_FREQ_TABLE = {
    ch: (f1, f2, f3)
    for ch, (f1, f2, f3) in zip(
        LETTERS,
        [(f1, f2, f3) for f1 in LOW_FREQS for f2 in MID_FREQS for f3 in HIGH_FREQS]
    )
}
FREQ_TO_CHAR = {v: k for k, v in CHAR_FREQ_TABLE.items()}
ALL_FREQS = sorted(set(LOW_FREQS + MID_FREQS + HIGH_FREQS))


def load_wav(filepath: str):
    rate, data = wavfile.read(filepath)
    if data.dtype == np.int16:
        data = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float64) / 2147483648.0
    else:
        data = data.astype(np.float64)
    if data.ndim == 2:
        data = data[:, 0]  # take left channel if stereo
    return rate, data


# tone duration varies per file (40 ms or 20 ms); the correct duration gives
# active segments spaced every 6 windows (tone + 5 silence gaps)
def detect_tone_ms(data: np.ndarray, rate: int) -> int:
    for ms in [40, 20]:
        seg_len = int(rate * ms / 1000)
        if seg_len == 0:
            continue
        n = len(data) // seg_len
        energies = [np.sum(data[i*seg_len:(i+1)*seg_len] ** 2) for i in range(n)]
        max_e = max(energies) if energies else 0
        if max_e == 0:
            continue
        thresh = 0.10 * max_e
        active_idx = [i for i, e in enumerate(energies) if e > thresh]
        if len(active_idx) < 2:
            continue
        gaps = [active_idx[i+1] - active_idx[i] for i in range(len(active_idx) - 1)]
        modal_gap = max(set(gaps), key=gaps.count)
        if modal_gap == 6:
            return ms
    return 40  # fallback


def pick_char(scores: dict) -> str:
    best_low = max(LOW_FREQS, key=lambda f: scores[f])
    best_mid = max(MID_FREQS, key=lambda f: scores[f])
    best_high = max(HIGH_FREQS, key=lambda f: scores[f])
    return FREQ_TO_CHAR.get((best_low, best_mid, best_high), '?')


def fft_scores(segment: np.ndarray, rate: int) -> dict:
    N = len(segment)
    spec = np.abs(np.fft.rfft(segment, n=N))
    freqs = np.fft.rfftfreq(N, d=1.0/rate)

    def mag_at(f: float) -> float:
        idx = np.argmin(np.abs(freqs - f))
        return float(spec[idx])

    return {f: mag_at(f) for f in ALL_FREQS}


def fft_decode_segment(segment: np.ndarray, rate: int) -> str:
    return pick_char(fft_scores(segment, rate))


# pole-zero resonator; needs the 1st-order variant at Nyquist since the
# standard zeros would cancel the pole
def design_resonator(target_f: float, fs: int, r: float = 0.985):
    if target_f >= fs / 2:
        b = np.array([1.0, -1.0])
        a = np.array([1.0, r])
        z0 = np.exp(1j * np.pi)
        H_at_w0 = (b[0] + b[1] * z0**(-1)) / (a[0] + a[1] * z0**(-1))
        K = 1.0 / abs(H_at_w0)
        return b * K, a

    w0 = 2 * np.pi * target_f / fs
    a = np.array([1.0, -2 * r * np.cos(w0), r ** 2])
    b = np.array([1.0, 0.0, -1.0])
    z0 = np.exp(1j * w0)
    H_at_w0 = np.polyval(b[::-1], z0) / np.polyval(a[::-1], z0)
    K = 1.0 / abs(H_at_w0)
    return b * K, a


def filter_bank_scores(segment: np.ndarray, bank: dict) -> dict:
    energies = {}
    for f, (b, a) in bank.items():
        out = signal.lfilter(b, a, segment)
        energies[f] = float(np.sum(out ** 2))
    return energies


def filter_bank_decode_segment(segment: np.ndarray, bank: dict) -> str:
    return pick_char(filter_bank_scores(segment, bank))


# with only two methods a vote can't break a disagreement, so fuse their
# normalised scores instead (same approach as combined_decode in decoder.py)
def combined_scores(fft_s: dict, fb_s: dict) -> dict:
    fft_max = max(fft_s.values()) or 1.0
    fb_max = max(fb_s.values()) or 1.0
    return {f: 0.5 * fft_s[f] / fft_max + 0.5 * fb_s[f] / fb_max for f in ALL_FREQS}


def decode_file(wav_path: str) -> dict:
    rate, data = load_wav(wav_path)
    tone_ms = detect_tone_ms(data, rate)
    seg_len = int(rate * tone_ms / 1000)
    n_segs = len(data) // seg_len

    energies = [np.sum(data[i*seg_len:(i+1)*seg_len] ** 2) for i in range(n_segs)]
    max_e = max(energies)
    thresh = 0.10 * max_e
    active_idx = [i for i, e in enumerate(energies) if e > thresh]

    # build the filter bank once at native rate; scale r so each resonator keeps
    # the same bandwidth in Hz as r = 0.985 gives at 8 kHz (otherwise ~5x wider at 44 kHz)
    r = 1 - (1 - 0.985) * 8000 / rate
    bank = {f: design_resonator(float(f), rate, r) for f in ALL_FREQS}

    fft_chars, fb_chars, combined_chars = [], [], []
    for idx in active_idx:
        seg = data[idx*seg_len:(idx+1)*seg_len]
        fft_s = fft_scores(seg, rate)
        fb_s = filter_bank_scores(seg, bank)
        fft_chars.append(pick_char(fft_s))
        fb_chars.append(pick_char(fb_s))
        combined_chars.append(pick_char(combined_scores(fft_s, fb_s)))

    fft_str = ''.join(fft_chars)
    fb_str = ''.join(fb_chars)
    combined_str = ''.join(combined_chars)

    return {
        "file": wav_path,
        "rate": rate,
        "tone_ms": tone_ms,
        "n_chars": len(active_idx),
        "fft": fft_str,
        "filter": fb_str,
        "combined": combined_str,
    }


def main():
    print("=" * 55)
    print("  Competition WAV Decoder (44 kHz)  |  Birzeit University 2026")
    print("=" * 55)

    # accept a directory or individual files on the command line
    args = sys.argv[1:]
    if args:
        files = []
        for a in args:
            if os.path.isdir(a):
                files += sorted(glob.glob(os.path.join(a, "*.wav")))
            else:
                files.append(a)
    else:
        # default: look next to this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        files = sorted(glob.glob(os.path.join(
            script_dir, "competition_wavs", "compressed-attachments", "*.wav"
        )))

    if not files:
        print("No WAV files found. Pass a directory or file path as argument.")
        sys.exit(1)

    print(f"\nFound {len(files)} WAV file(s)")
    print("\nFrequency table used:")
    print(f"  LOW  : {LOW_FREQS} Hz")
    print(f"  MID  : {MID_FREQS} Hz")
    print(f"  HIGH : {HIGH_FREQS} Hz")

    for fp in files:
        r = decode_file(fp)
        print(f"\nFile    : {os.path.basename(fp)}")
        print(f"Rate    : {r['rate']} Hz  |  Tone: {r['tone_ms']} ms  |  Chars: {r['n_chars']}")
        print(f"FFT     : {r['fft']}")
        print(f"Filter  : {r['filter']}")
        print(f"Result  : {r['combined']}")

    print("\nDone!")


if __name__ == "__main__":
    main()
