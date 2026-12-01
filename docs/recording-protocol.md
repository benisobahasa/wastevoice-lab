# Recording protocol (draft v0.1)

Goal: only the acoustic treatment changes between conditions. Everything else stays fixed.

## Setup
- One small booth/box of fixed size, same location for every condition.
- Same phone or microphone, same position and distance from the mouth, same gain settings (no auto gain if possible).
- Record 16 kHz or higher, mono WAV (or lossless). Do not apply noise suppression.
- Conditions (examples): `baseline` (untreated), `cloth`, `egg_carton`, `coir_3cm`, `bagasse_3cm`, `coir_bagasse_3cm`.

## Per condition
1. **Impulse:** 3 hand claps or balloon pops, at the speaker position. Name `clap_<condition>_1.wav`, etc.
2. **Room noise:** 30 s of silence, to document the noise floor.
3. **Speech:** the same sentence list, in the same order or a randomized order shared across conditions. At least 20 sentences per language per condition for a pilot.

## Speakers
- Start with one speaker, then add 3-5. Record `speaker` in the manifest.
- Get informed consent for sharing recordings before any public release.

## Languages
Indonesian first. For Javanese and Sundanese, sentences must be written and checked by native speakers.

## Reporting
State: text normalization, ASR model and version, microphone, booth dimensions, material preparation (density, thickness), and the number of speakers and sentences.
