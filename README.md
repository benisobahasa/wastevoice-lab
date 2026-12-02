# wastevoice-lab

Open toolkit for one question: **does acoustic treatment of a recording space (e.g. absorbers made from local agricultural waste such as coconut fiber or bagasse) actually change ASR accuracy, and does the effect differ across Indonesian, Javanese and Sundanese?**

Material studies usually stop at absorption coefficients. ASR robustness benchmarks use simulated reverberation, mostly in English. This project connects the two with measured, physical recordings.

> Status: **v0.2, early prototype.** It measures room decay and compares ASR error rates across conditions. It does not predict material performance and makes no claim yet that treatment improves WER; that is what the experiments are for.

## Install

```bash
git clone https://github.com/benisobahasa/wastevoice-lab.git
cd wastevoice-lab
pip install -e ".[asr,dev]"   # drop ",asr" if you only need the acoustics tools
pytest
```

## 1. Measure a space (RT60 / DRR)

Record a hand clap or balloon pop with a phone, then:

```bash
wastevoice rt60 clap_baseline.wav --bands
```

Reports RT60 (T20 and T30), direct-to-reverberant ratio and the usable decay range. Compare conditions recorded with the **same** phone, position and setup. These are rough estimates, not ISO-standard absorption measurements.

## 2. Compare ASR accuracy across conditions

Prepare two CSV files (templates in `examples/`):

- `conditions.csv`: `condition, material, thickness_cm, rir_path`
- `utterances.csv`: `audio_path, condition, language, speaker, reference`

```bash
wastevoice run --conditions conditions.csv --utterances utterances.csv --model small --out results
```

Outputs in `results/`: `acoustics.csv`, `utterances_results.csv`, `summary.csv` (WER, CER, and delta WER versus the `baseline` condition, joined with RT60/DRR) and `comparisons.csv` (paired bootstrap confidence intervals, see below).

## 3. Is the difference real? (paired bootstrap)

`comparisons.csv` gives, for each condition and language, the change in WER versus the baseline with a 95% confidence interval. Utterances are paired by speaker + sentence, so each treated recording is compared with the same sentence said in the untreated booth. Negative delta means the treatment helped; if the interval contains 0, do not claim an effect. Pairs below 20 are flagged as anecdotal.

You can also re-run the statistics on existing results without running ASR again:

```bash
wastevoice compare --utterances results/utterances_results.csv --baseline baseline --out comparisons.csv
```

Whisper language codes: Indonesian `id`, Javanese `jw`, Sundanese `su`. Zero-shot Whisper is weak on Javanese and Sundanese, so expect a high baseline WER; use the same model and normalization in every condition. Any ASR can be plugged in as a function `(audio_path, language) -> text` (see `src/wastevoice/asr.py`).

How to record the data: [docs/recording-protocol.md](docs/recording-protocol.md).

## Roadmap

- [x] v0.1: RT60/DRR from impulse responses, WER/CER per condition, baseline deltas, CSV outputs
- [x] v0.2: paired bootstrap confidence intervals for delta WER (`comparisons.csv`, `wastevoice compare`)
- [ ] Per-phoneme / per-consonant error analysis for Indonesian, Javanese, Sundanese
- [ ] Plots: WER vs RT60, WER vs thickness
- [ ] Software baselines for fairness: close-mic, dereverberation, noise-aware fine-tuned models
- [ ] More ASR backends (wav2vec2, fine-tuned Javanese/Sundanese models)
- [ ] Synthetic-vs-real reverb comparison
- [ ] Material database (published absorption coefficients) and formulation tools
- [ ] Public dataset release with metadata and datasheet

## Limitations

Phone-and-clap acoustics are approximate; small speaker counts limit generalization; WER differences need statistical testing before any claim. Lab validation (impedance tube, ISO 10534-2) is needed for real material characterization.

## License

MIT. Contributions welcome.
