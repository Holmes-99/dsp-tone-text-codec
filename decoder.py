
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
import sys
import os
import glob
import csv

from encoding_table import (
    CHAR_FREQ_TABLE, FREQ_TO_CHAR,
    LOW_FREQS, MID_FREQS, HIGH_FREQS, CASE_FREQS, ALL_FREQS,
    FS, DURATION_MS, N_SAMPLES,
)


def fft_decode_segment(segment: np.ndarray) -> tuple[str, bool]:
    # bin width is 25 Hz; every candidate frequency is an exact multiple, so no leakage
    spec = np.abs(np.fft.rfft(segment, n=N_SAMPLES))
    freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0/FS)

    def mag_at(f: float) -> float:
        idx = np.argmin(np.abs(freqs - f))
        return float(spec[idx])

    scores = {f: mag_at(f) for f in ALL_FREQS}

    is_upper = scores[200] > scores[100]
    best_low = max(LOW_FREQS, key=lambda f: scores[f])
    best_mid = max(MID_FREQS, key=lambda f: scores[f])
    best_high = max(HIGH_FREQS, key=lambda f: scores[f])

    char = FREQ_TO_CHAR.get((best_low, best_mid, best_high), '?')
    return char, is_upper


def fft_decode(waveform: np.ndarray) -> str:
    result = []
    for i in range(len(waveform) // N_SAMPLES):
        seg = waveform[i*N_SAMPLES:(i+1)*N_SAMPLES]
        char, is_upper = fft_decode_segment(seg)
        if char == '?':
            result.append('?')
        elif char == ' ':
            result.append(' ')
        elif is_upper:
            result.append(char.upper())
        else:
            result.append(char)
    return ''.join(result)


def design_resonator(target_f: float, r: float = 0.985):
    # pole-zero resonator; 4000 Hz (Nyquist) needs the 1st-order variant below
    #  since the standard zeros would cancel the pole
    if target_f >= FS / 2:
        # Nyquist case
        b = np.array([1.0, -1.0])
        a = np.array([1.0, r])
        z0 = np.exp(1j * np.pi)
        H_at_w0 = (b[0] + b[1] * z0**(-1)) / (a[0] + a[1] * z0**(-1))
        K = 1.0 / abs(H_at_w0)
        return b * K, a

    w0 = 2 * np.pi * target_f / FS
    a = np.array([1.0, -2 * r * np.cos(w0), r ** 2])
    b = np.array([1.0, 0.0, -1.0])
    z0 = np.exp(1j * w0)
    H_at_w0 = np.polyval(b[::-1], z0) / np.polyval(a[::-1], z0)
    K = 1.0 / abs(H_at_w0)
    return b * K, a


# build the filter bank once at import time
_FILTER_BANK: dict[int, tuple] = {
    f: design_resonator(float(f), r=0.985) for f in ALL_FREQS
}


def filter_bank_decode_segment(segment: np.ndarray) -> tuple[str, bool]:
    energies = {}
    for f, (b, a) in _FILTER_BANK.items():
        out = signal.lfilter(b, a, segment)
        energies[f] = float(np.sum(out ** 2))

    is_upper = energies[200] > energies[100]
    best_low = max(LOW_FREQS, key=lambda f: energies[f])
    best_mid = max(MID_FREQS, key=lambda f: energies[f])
    best_high = max(HIGH_FREQS, key=lambda f: energies[f])

    char = FREQ_TO_CHAR.get((best_low, best_mid, best_high), '?')
    return char, is_upper


def filter_bank_decode(waveform: np.ndarray) -> str:
    result = []
    for i in range(len(waveform) // N_SAMPLES):
        seg = waveform[i*N_SAMPLES:(i+1)*N_SAMPLES]
        char, is_upper = filter_bank_decode_segment(seg)
        if char == '?':
            result.append('?')
        elif char == ' ':
            result.append(' ')
        elif is_upper:
            result.append(char.upper())
        else:
            result.append(char)
    return ''.join(result)


# fuses fft and filter-bank scores since the noise sweep shows the two methods make different mistakes at low SNR
def combined_decode_segment(segment: np.ndarray) -> tuple[str, bool]:
    spec = np.abs(np.fft.rfft(segment, n=N_SAMPLES))
    freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS)

    def mag_at(f: float) -> float:
        idx = np.argmin(np.abs(freqs - f))
        return float(spec[idx])

    fft_scores = {f: mag_at(f) for f in ALL_FREQS}

    fb_scores = {}
    for f, (b, a) in _FILTER_BANK.items():
        out = signal.lfilter(b, a, segment)
        fb_scores[f] = float(np.sum(out ** 2))

    fft_max = max(fft_scores.values()) or 1.0
    fb_max = max(fb_scores.values()) or 1.0
    combined = {
        f: 0.5 * (fft_scores[f] / fft_max) + 0.5 * (fb_scores[f] / fb_max)
        for f in ALL_FREQS
    }

    is_upper = combined[200] > combined[100]
    best_low = max(LOW_FREQS, key=lambda f: combined[f])
    best_mid = max(MID_FREQS, key=lambda f: combined[f])
    best_high = max(HIGH_FREQS, key=lambda f: combined[f])

    char = FREQ_TO_CHAR.get((best_low, best_mid, best_high), '?')
    return char, is_upper


def combined_decode(waveform: np.ndarray) -> str:
    result = []
    for i in range(len(waveform) // N_SAMPLES):
        seg = waveform[i*N_SAMPLES:(i+1)*N_SAMPLES]
        char, is_upper = combined_decode_segment(seg)
        if char == '?':
            result.append('?')
        elif char == ' ':
            result.append(' ')
        elif is_upper:
            result.append(char.upper())
        else:
            result.append(char)
    return ''.join(result)


def compute_accuracy(decoded: str, reference: str) -> float:
    if not reference:
        return 0.0
    correct = sum(d == r for d, r in zip(decoded, reference))
    return correct / len(reference)


def load_wav(filepath: str) -> np.ndarray:
    rate, data = wavfile.read(filepath)
    if rate != FS:
        print(f"  Warning: file Fs={rate} Hz (expected {FS} Hz)")
    if data.dtype == np.int16:
        data = data.astype(np.float64) / 32767.0
    elif data.dtype == np.int32:
        data = data.astype(np.float64) / 2147483647.0
    else:
        data = data.astype(np.float64)
    if data.ndim == 2:
        data = data[:, 0]  # take left channel if stereo
    return data


def decode_file(filepath: str) -> dict:
    waveform = load_wav(filepath)
    n_segments = len(waveform) // N_SAMPLES
    if n_segments == 0:
        raise ValueError(f"WAV too short (< 40ms): {filepath}")

    return {
        "file": filepath,
        "n_segments": n_segments,
        "fft": fft_decode(waveform),
        "filter_bank": filter_bank_decode(waveform),
    }


def batch_decode(filepaths: list, out_csv: str = "batch_results.csv"):
    rows = []
    for fp in filepaths:
        print(f"\nDecoding: {fp}")
        try:
            res = decode_file(fp)
        except ValueError as e:
            print(f"  Skipped: {e}")
            continue
        print(f'  FFT    : "{res["fft"]}"')
        print(f'  Filter : "{res["filter_bank"]}"')
        rows.append(res)

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "fft_result", "filter_bank_result"])
        for r in rows:
            w.writerow([r["file"], r["fft"], r["filter_bank"]])
    print(f"\nSaved batch results: {os.path.abspath(out_csv)}")
    return rows


def main():
    print("=" * 55)
    print("  DSP string decoder  |  Birzeit University 2026")
    print("=" * 55)

    args = sys.argv[1:]

    # batch mode: a directory, or more than one file, on the command line
    if args and (len(args) > 1 or os.path.isdir(args[0])):
        if len(args) == 1 and os.path.isdir(args[0]):
            filepaths = sorted(glob.glob(os.path.join(args[0], "*.wav")))
        else:
            filepaths = args

        if not filepaths:
            print("Error: no .wav files found.")
            sys.exit(1)

        print(f"\nBatch mode: {len(filepaths)} file(s)")
        batch_decode(filepaths)
        print("\nDone!")
        return

    if args:
        filepath = args[0]
    else:
        filepath = input("\nEnter path to .wav file: ").strip().strip('"')

    if not os.path.isfile(filepath):
        print(f"Error: File not found: {filepath}")
        sys.exit(1)

    print(f"\nLoading: {filepath}")
    try:
        res = decode_file(filepath)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"  Segments (40ms): {res['n_segments']}")

    print("\n=== Method 1: FFT frequency analysis ===")
    decoded_fft = res["fft"]
    print(f'  Result: "{decoded_fft}"')

    print("\n=== Method 2: narrow bandpass filter bank ===")
    decoded_fb = res["filter_bank"]
    print(f'  Result: "{decoded_fb}"')

    print()
    ref = input("Enter reference string for accuracy check (Enter to skip): ").strip()
    if ref:
        acc_fft = compute_accuracy(decoded_fft, ref)
        acc_fb = compute_accuracy(decoded_fb, ref)
        print(f'\n  Reference  : "{ref}"')
        print(f"  FFT accuracy : {acc_fft*100:.1f}%({int(acc_fft*len(ref))}/{len(ref)})")
        print(f"  FB  accuracy : {acc_fb*100:.1f}%({int(acc_fb*len(ref))}/{len(ref)})")

        for method_name, decoded in [("FFT", decoded_fft), ("Filter", decoded_fb)]:
            mismatches = [(i+1, d, r) for i,(d,r) in enumerate(zip(decoded, ref)) if d!=r]
            if mismatches:
                print(f"\n  {method_name} mismatches:")
                for pos, got, exp in mismatches:
                    print(f"pos {pos}: got '{got}', expected '{exp}'")

    print("\nDone!")


if __name__ == "__main__":
    main()
