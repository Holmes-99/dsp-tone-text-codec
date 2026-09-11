"""
DSP Project - Summer 2026
Noise-Robustness Experiment
----------------------------
Part 2 of the spec asks for "objective, quantitative, discriminatory"
evaluation criteria (see "Evaluation Criteria" in the report guidelines),
and for the "Results and Analysis" section to reveal the system's
principal shortfalls. Decoding clean, noiseless .wav files (as in
test_system.py) makes both methods score 100% every time, which proves
nothing about their relative strengths.

This script re-runs the same round-trip (encode -> add AWGN -> decode)
across a sweep of SNR levels, so you get an accuracy-vs-SNR curve for
both the FFT method and the filter-bank method. That curve, and where
the two methods diverge, is exactly the material the report wants for
"Results and Analysis" (what breaks down, and why) and "Development"
(what you could do to fix it, e.g. narrower/wider resonator bandwidth,
majority voting across sub-segments, etc.).

Run: python noise_robustness_test.py
Output: prints a results table and saves accuracy_vs_snr.png + .csv
"""

import numpy as np
import csv

from encoder import encode_string
from decoder import fft_decode, filter_bank_decode, combined_decode, compute_accuracy

RNG = np.random.default_rng(seed=42)

TEST_STRINGS = [
    "hello",
    "HELLO",
    "Signal Processing",
    "abcdefghijklmnopqrstuvwxyz",
    "DSP Course Project",
]

# dB. None = clean / no noise added (infinite SNR).
SNR_LEVELS = [None, 10, 5, 0, -5, -10, -15, -20, -25, -30]


def add_awgn(waveform: np.ndarray, snr_db: float) -> np.ndarray:
    """Add white Gaussian noise at the given SNR (dB) relative to the
    waveform's average power."""
    signal_power = np.mean(waveform ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = RNG.normal(0.0, np.sqrt(noise_power), size=waveform.shape)
    return waveform + noise


def run_sweep():
    rows = []  # (snr_label, fft_acc, fb_acc, combined_acc)

    for snr in SNR_LEVELS:
        fft_accs, fb_accs, comb_accs = [], [], []
        for s in TEST_STRINGS:
            clean = encode_string(s)
            noisy = clean if snr is None else add_awgn(clean, snr)

            d_fft  = fft_decode(noisy)
            d_fb   = filter_bank_decode(noisy)
            d_comb = combined_decode(noisy)

            fft_accs.append(compute_accuracy(d_fft, s))
            fb_accs.append(compute_accuracy(d_fb, s))
            comb_accs.append(compute_accuracy(d_comb, s))

        label = "clean" if snr is None else f"{snr} dB"
        rows.append((
            label,
            float(np.mean(fft_accs)),
            float(np.mean(fb_accs)),
            float(np.mean(comb_accs)),
        ))

    return rows


def main():
    print("=" * 60)
    print("DSP Project - Noise Robustness Sweep (AWGN)")
    print("=" * 60)
    print(f"Test strings ({len(TEST_STRINGS)}): {TEST_STRINGS}")
    print()

    rows = run_sweep()

    print(f"  {'SNR':>8} {'FFT acc':>10} {'Filter acc':>12} {'Combined acc':>14}")
    print(f"  {'-'*48}")
    for label, fft_acc, fb_acc, comb_acc in rows:
        print(f"  {label:>8} {fft_acc*100:>9.1f}% {fb_acc*100:>11.1f}% {comb_acc*100:>13.1f}%")

    with open("noise_robustness_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr", "fft_accuracy", "filter_bank_accuracy", "combined_accuracy"])
        w.writerows(rows)
    print("\n  Saved: noise_robustness_results.csv")

    try:
        import matplotlib.pyplot as plt

        x_labels = [r[0] for r in rows]
        x = np.arange(len(rows))
        fft_y  = [r[1] * 100 for r in rows]
        fb_y   = [r[2] * 100 for r in rows]
        comb_y = [r[3] * 100 for r in rows]

        plt.figure(figsize=(7, 4.5))
        plt.plot(x, fft_y, marker='o', label='FFT method')
        plt.plot(x, fb_y, marker='s', label='Filter bank method')
        plt.plot(x, comb_y, marker='^', label='Combined (development)')
        plt.xticks(x, x_labels)
        plt.xlabel("SNR")
        plt.ylabel("Decoding accuracy (%)")
        plt.title("Decoding accuracy vs. noise level")
        plt.ylim(-5, 105)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("accuracy_vs_snr.png", dpi=150)
        print("  Saved: accuracy_vs_snr.png")
    except Exception as e:
        print(f"  (Plot skipped: {e})")

    print("\nDone.")


if __name__ == "__main__":
    main()
