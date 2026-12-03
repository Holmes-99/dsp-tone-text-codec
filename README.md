# dsp-tone-text-codec

Encode English text as multi-tone audio and decode it back, using two
independent DSP methods: an FFT spectrum detector and a bank of IIR
resonator filters.

![Waveform and spectrogram of "Hello DSP"](docs/hero_waveform_spectrogram.png)

Course project for Digital Signal Processing, Birzeit University, Summer 2026,
by Shatha Abualrob and Lara Daifallah.

## How it works

Every character is sent as a **40 ms tone burst** sampled at **8 kHz**
(320 samples). Each burst is the sum of four cosines:

| Component | Frequencies (Hz) | Carries |
|-----------|------------------|---------|
| Low       | 400, 600, 1000   | letter (1 of 3) |
| Mid       | 800, 1200, 2000  | letter (1 of 3) |
| High      | 1600, 2400, 4000 | letter (1 of 3) |
| Case      | 100 / 200        | lowercase / uppercase |

3 × 3 × 3 = 27 combinations cover `a`–`z` plus space. The full map is in
[`encoding_table.py`](encoding_table.py):

![Code book: tone triple for each character](docs/codebook.png)

Cosines are used rather than sines because 4000 Hz is exactly the Nyquist
frequency at 8 kHz: `sin(π·n)` is zero at every sample, while `cos(π·n)`
alternates ±1 and survives sampling.

Here is a single character built up from its four tones, and the spectrum
the decoder sees:

![Anatomy of the letter H](docs/character_anatomy.png)

### Decoders

1. **FFT**: a 320-point FFT gives 25 Hz bins. Every tone in the table sits
   exactly on a bin, so there is no spectral leakage. The decoder picks the
   strongest frequency in each group.
2. **Resonator filter bank**: one second-order pole-zero resonator
   (`r = 0.985`) per frequency, normalised to unit gain at its centre. The
   4000 Hz filter uses a first-order form, because the usual zeros at
   z = ±1 would cancel a pole at Nyquist. The decoder picks the filter with
   the most output energy in each group.
3. **Combined**: averages the normalised scores of both methods, since
   they make different mistakes at low SNR.

![Frequency response of the resonator filter bank](docs/filter_bank_response.png)

## Results

Both decoders reach 100% on clean round-trip tests (`test_system.py`).
Under additive white Gaussian noise all three methods stay error-free down
to about −5 dB SNR. Below that the tone peaks sink into the noise floor:

![One character at increasing noise levels](docs/noise_effect.png)

![Decoding accuracy vs. SNR](docs/accuracy_vs_snr.png)

Raw numbers: [`docs/noise_robustness_results.csv`](docs/noise_robustness_results.csv).
The full write-up is in [`DSP_Report_v2.pdf`](DSP_Report_v2.pdf).

## Usage

```bash
pip install -r requirements.txt

python encoder.py                 # type a string, get encoded_<text>.wav
python decoder.py encoded_hi.wav  # decode one file with FFT and filter bank
python decoder.py my_wavs/        # batch-decode every .wav in a folder -> batch_results.csv
python test_system.py             # round-trip accuracy tests
python noise_robustness_test.py   # accuracy vs. SNR sweep
python make_figures.py            # regenerate the figures in docs/
```

`sounddevice` is optional; without it the encoder only writes the WAV file.
`matplotlib` is only needed for `make_figures.py`.

### Competition decoder

[`decoder_44000.py`](decoder_44000.py) decodes the competition recordings,
which use a different frequency set (low 400/600/800, mid 1000/1200/1500,
high 2000/3000/4000 Hz) at their native 44 kHz rate, without resampling. It detects whether
tones are 20 ms or 40 ms long and skips the silent gaps between characters. Each tone is
decoded with FFT and with a resonator bank (pole radius scaled to the
sample rate), and the final result fuses both methods' scores.

```bash
python decoder_44000.py test3.wav    # -> "you pass the challenge"
```

## Files

| File | Purpose |
|------|---------|
| `encoding_table.py` | Character ↔ frequency map and signal constants |
| `encoder.py` | Text → WAV encoder |
| `decoder.py` | FFT, filter-bank and combined decoders; single and batch mode |
| `decoder_44000.py` | Decoder for the 44 kHz competition files |
| `test_system.py` | Round-trip test suite |
| `noise_robustness_test.py` | AWGN accuracy sweep |
| `make_figures.py` | Generates the README figures from the encoder and decoder code |
| `test3.wav` | Sample competition recording (44 kHz, 20 ms tones) |

## Authors

- **Shatha Abualrob**: [@Holmes-99](https://github.com/Holmes-99)
- **Lara Daifallah**: [@LaraDaifallah](https://github.com/LaraDaifallah)

## License

- **Code**: [MIT License](LICENSE)
- **Report and figures** (`DSP_Report_v2.pdf`, `docs/`): [CC BY 4.0](docs/LICENSE)
