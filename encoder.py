"""
DSP Project - Summer 2026
Birzeit University - Electrical and Computer Engineering

Part 1: String Encoder
----------------------
Takes a string from the user, encodes each character as a 40ms
multi-frequency signal (4 cosine waves), concatenates all segments,
plays the result, and saves it as a .wav file.

Why cosine and not sine?
  At Fs = 8 kHz, sin(2*pi*4000*n/8000) = sin(pi*n) = 0 for all integer n.
  Cosine avoids this aliasing issue at the Nyquist frequency (4000 Hz).
"""

import numpy as np
import scipy.io.wavfile as wavfile
import sys
import os

try:
    import sounddevice as sd
    PLAYBACK_AVAILABLE = True
except Exception:
    PLAYBACK_AVAILABLE = False

from encoding_table import CHAR_FREQ_TABLE, FS, DURATION_MS, N_SAMPLES


def encode_character(char: str) -> np.ndarray:
    """
    Encode a single character into a 40ms signal of 4 cosine components.
    Returns float64 array of N_SAMPLES samples in [-1, 1].
    """
    char_lower = char.lower()
    if char_lower not in CHAR_FREQ_TABLE:
        return np.zeros(N_SAMPLES)

    low_f, mid_f, high_f = CHAR_FREQ_TABLE[char_lower]

    # Case component: 200 Hz for uppercase letter, 100 Hz for lowercase or space
    case_f = 200 if (char.isupper() and char != ' ') else 100

    t = np.arange(N_SAMPLES) / FS

    signal = (
        np.cos(2 * np.pi * case_f * t) +
        np.cos(2 * np.pi * low_f  * t) +
        np.cos(2 * np.pi * mid_f  * t) +
        np.cos(2 * np.pi * high_f * t)
    ) / 4.0  # Normalise to [-1, 1]

    return signal


def encode_string(text: str) -> np.ndarray:
    """Encode a full string into a concatenated waveform."""
    segments = [encode_character(ch) for ch in text]
    return np.concatenate(segments) if segments else np.array([], dtype=np.float64)


def save_wav(waveform: np.ndarray, filename: str) -> None:
    """Save float64 waveform as 16-bit PCM WAV."""
    wavfile.write(filename, FS, np.int16(waveform * 32767))
    print(f"  Saved: {os.path.abspath(filename)}")


def play_waveform(waveform: np.ndarray) -> None:
    """Play waveform through speakers (requires sounddevice)."""
    if not PLAYBACK_AVAILABLE:
        print("  (Playback unavailable in this environment)")
        return
    try:
        print(f"  Playing {len(waveform)/FS:.2f} s of audio...")
        sd.play(waveform, samplerate=FS)
        sd.wait()
        print("  Done.")
    except Exception as e:
        print(f"  Playback error: {e}")


def main():
    print("=" * 55)
    print("  DSP String Encoder  |  Birzeit University 2026")
    print("=" * 55)

    text = input("\nEnter a string to encode: ")
    if not text:
        print("Empty input. Exiting.")
        sys.exit(0)

    unsupported = [c for c in text if c.lower() not in 'abcdefghijklmnopqrstuvwxyz ']
    if unsupported:
        print(f"  Warning: these characters will be silence: {set(unsupported)}")

    print(f'\nEncoding: "{text}"')
    print(f"  Characters   : {len(text)}")
    print(f"  Total duration: {len(text) * DURATION_MS} ms")
    print(f"  Sample rate  : {FS} Hz  |  Samples/char: {N_SAMPLES}")

    print(f"\n  {'Char':<6} {'Case':>7} {'Low':>7} {'Mid':>7} {'High':>7}")
    print(f"  {'-'*38}")
    for ch in text:
        ch_l = ch.lower()
        if ch_l in CHAR_FREQ_TABLE:
            low_f, mid_f, high_f = CHAR_FREQ_TABLE[ch_l]
            case_f = 200 if (ch.isupper() and ch != ' ') else 100
            print(f"  {repr(ch):<6} {case_f:>7} {low_f:>7} {mid_f:>7} {high_f:>7}")

    waveform = encode_string(text)

    safe = "".join(c if c.isalnum() else "_" for c in text[:20]).strip("_")
    outfile = f"encoded_{safe}.wav"

    print(f"\nSaving WAV...")
    save_wav(waveform, outfile)

    print("Playing...")
    play_waveform(waveform)

    print("\nDone!")
    return outfile


if __name__ == "__main__":
    main()
