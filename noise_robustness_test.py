
import numpy as np

from encoder import encode_string
from decoder import fft_decode, filter_bank_decode, combined_decode, compute_accuracy

TEXT = "abcdefghijklmnopqrstuvwxyz"

SNR_DB_LEVELS = [10, 5, 0, -5, -10, -15, -20, -25, -30]


def add_awgn(waveform, snr_db):
    #scale gaussian noise so the signal has the requested snr
    signal_power = np.mean(waveform ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), waveform.shape)
    return waveform + noise


def run_snr_level(clean_waveform, snr_db):
    if snr_db is None:
        noisy = clean_waveform
    else:
        noisy = add_awgn(clean_waveform, snr_db)

    decoded_fft = fft_decode(noisy)
    decoded_fb = filter_bank_decode(noisy)
    decoded_combined = combined_decode(noisy)

    acc_fft = compute_accuracy(decoded_fft, TEXT)
    acc_fb = compute_accuracy(decoded_fb, TEXT)
    acc_combined = compute_accuracy(decoded_combined, TEXT)

    return acc_fft, acc_fb, acc_combined


def main():
    print("=" * 60)
    print("Noise Robustness Test | BZU Summer 2026")
    print("=" * 60)

    clean_waveform = encode_string(TEXT)

    print(f'\nPayload: "{TEXT}"')
    print(f"\n  {'SNR':>8} {'FFT':>10} {'Filter Bank':>14} {'Combined':>12}")
    print(f"  {'-' * 47}")

    acc_fft, acc_fb, acc_combined = run_snr_level(clean_waveform, None)
    print(f"  {'Clean':>8} {acc_fft * 100:>9.1f}% {acc_fb * 100:>13.1f}% {acc_combined * 100:>11.1f}%")

    for snr_db in SNR_DB_LEVELS:
        acc_fft, acc_fb, acc_combined = run_snr_level(clean_waveform, snr_db)
        label = f"{snr_db:+d} dB"
        print(f"  {label:>8} {acc_fft * 100:>9.1f}% {acc_fb * 100:>13.1f}% {acc_combined * 100:>11.1f}%")

    print("\nDone.")


if __name__ == "__main__":
    main()
