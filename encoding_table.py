"""
DSP Project - Summer 2026
Birzeit University - Electrical and Computer Engineering

Shared encoding table for the string encoder/decoder system.
Each character maps to (low_freq, mid_freq, high_freq).
Case is encoded separately: 100 Hz = lowercase, 200 Hz = uppercase.

IMPORTANT: All sinusoids use COSINE (cos), not sine, because
sin(2*pi*4000*n/8000) = sin(pi*n) = 0 at all integer sample points.
Cosine correctly represents all 11 frequency components at Fs = 8 kHz.
"""

# (low_freq, mid_freq, high_freq) for each lowercase letter / space
CHAR_FREQ_TABLE = {
    'a': (400,  800,  1600),
    'b': (400,  800,  2400),
    'c': (400,  800,  4000),
    'd': (400,  1200, 1600),
    'e': (400,  1200, 2400),
    'f': (400,  1200, 4000),
    'g': (400,  2000, 1600),
    'h': (400,  2000, 2400),
    'i': (400,  2000, 4000),
    'j': (600,  800,  1600),
    'k': (600,  800,  2400),
    'l': (600,  800,  4000),
    'm': (600,  1200, 1600),
    'n': (600,  1200, 2400),
    'o': (600,  1200, 4000),
    'p': (600,  2000, 1600),
    'q': (600,  2000, 2400),
    'r': (600,  2000, 4000),
    's': (1000, 800,  1600),
    't': (1000, 800,  2400),
    'u': (1000, 800,  4000),
    'v': (1000, 1200, 1600),
    'w': (1000, 1200, 2400),
    'x': (1000, 1200, 4000),
    'y': (1000, 2000, 1600),
    'z': (1000, 2000, 2400),
    ' ': (1000, 2000, 4000),  # space: case freq don't care (use 100 by convention)
}

# Reverse lookup: (low, mid, high) -> lowercase char
FREQ_TO_CHAR = {v: k for k, v in CHAR_FREQ_TABLE.items()}

# Candidate frequencies per group
LOW_FREQS  = [400, 600, 1000]
MID_FREQS  = [800, 1200, 2000]
HIGH_FREQS = [1600, 2400, 4000]
CASE_FREQS = [100, 200]
ALL_FREQS  = sorted(set(LOW_FREQS + MID_FREQS + HIGH_FREQS + CASE_FREQS))

# System constants
FS          = 8000                           # Sampling frequency (Hz)
DURATION_MS = 40                             # Segment duration (ms)
N_SAMPLES   = int(FS * DURATION_MS / 1000)  # = 320 samples per character
