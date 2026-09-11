"""
DSP Project - Summer 2026
Test Script: automated roundtrip accuracy for both decoder methods.
Run this before submission to verify everything works.
"""

import numpy as np, os
from encoding_table import N_SAMPLES
from encoder import encode_string, save_wav
from decoder import fft_decode, filter_bank_decode, compute_accuracy, load_wav

TMP = "_test_temp.wav"

def run_test(label, s):
    waveform = encode_string(s)
    save_wav(waveform, TMP)
    wav = load_wav(TMP)
    d_fft = fft_decode(wav)
    d_fb  = filter_bank_decode(wav)
    acc_fft = compute_accuracy(d_fft, s)
    acc_fb  = compute_accuracy(d_fb,  s)
    ok_fft = "PASS" if d_fft == s else f'got "{d_fft}"'
    ok_fb  = "PASS" if d_fb  == s else f'got "{d_fb}"'
    print(f'  [{label}]')
    print(f'    Input  : "{s}"')
    print(f'    FFT    : {acc_fft*100:5.1f}%  {ok_fft}')
    print(f'    Filter : {acc_fb*100:5.1f}%  {ok_fb}')
    os.remove(TMP)
    return acc_fft, acc_fb

tests = [
    ("lowercase short",      "hello"),
    ("uppercase short",      "HELLO"),
    ("mixed case",           "HeLLo"),
    ("with space",           "hi mom"),
    ("mixed+space",          "Hello World"),
    ("full alphabet lower",  "abcdefghijklmnopqrstuvwxyz"),
    ("full alphabet upper",  "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    ("competition short",    "DSP"),
    ("competition long",     "Signal Processing"),
    ("all chars with 4kHz",  "cfilorux"),   # chars whose high_f = 4000 Hz
]

print("=" * 60)
print("DSP Project - Automated Test Suite  |  BZU Summer 2026")
print("=" * 60)
res = [run_test(l, s) for l, s in tests]
print()
print(f"  {'Label':<25} {'FFT':>8} {'Filter':>8}")
print(f"  {'-'*45}")
for i, (l, _) in enumerate(tests):
    print(f"  {l:<25} {res[i][0]*100:>7.1f}% {res[i][1]*100:>7.1f}%")
print(f"  {'-'*45}")
print(f"  {'AVERAGE':<25} {np.mean([r[0] for r in res])*100:>7.1f}% {np.mean([r[1] for r in res])*100:>7.1f}%")
print("\nAll tests done.")
