# Fresh TTS test set (F5-TTS, CosyVoice 2)

A test set built after the Nov 23 feedback. It checks the detectors on recent TTS systems that are not in ASVspoof 5 or DFADD. Every fake clip has a real counterpart: the same speaker saying the same sentence.

## Design

- **Real speech:** LibriTTS test-clean (OpenSLR 60). There are 20 speakers (10 female, 10 male) with 15 sentences each, giving 300 real clips.
- **Prompts:** one LibriTTS clip per speaker, never one of their 15 test sentences. That speaker's prompt and its transcript are the reference for both generators.
- **Fakes:** each generator synthesises the same 300 sentences in each speaker's voice. That gives 300 F5-TTS clips and 300 CosyVoice 2 clips.
- **Seeds:** each clip uses seed 258000 + i. The exact values are in `generation_settings.json`.
- **Format:** all audio is resampled to 16 kHz mono before scoring.

| | F5-TTS | CosyVoice 2 |
|---|---|---|
| Model | F5TTS_v1_Base, `f5-tts==1.1.22` | CosyVoice2-0.5B |
| Version | HF snapshot `84e5a410d9cead4de2f847e7c9369a6440bdfaca` | code `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`, model `eec1ae6c79877dbd9379285cf8789c9e0879293d` |
| Settings | NFE 32, CFG 2 | zero-shot mode, defaults |
| Weights licence | CC-BY-NC | Apache-2.0 |

**Text normaliser.** CosyVoice's own text normaliser (`wetext`) could not be downloaded in Colab (HTTP 403), so it was skipped. The input sentences were the already-normalised LibriTTS transcripts, so the text was normalised either way. F5-TTS uses its own text handling. CosyVoice 2 also ran in a separate Python 3.10 environment with CPU `onnxruntime==1.18.0`. Both points are recorded in `generation_settings.json`.

## Files

| File | Contents |
|---|---|
| `shriya_258_fresh_tts_generation.ipynb` | LibriTTS selection, real clips and prompts, F5-TTS generation, protocol |
| `shriya_258_fresh_tts_cosyvoice.ipynb` | CosyVoice 2 environment setup and generation |
| `fresh_tts_protocol.tsv` | One row per clip (900): file, system, speaker, label |
| `fresh_tts_selection.tsv` | The chosen LibriTTS speakers, prompts and sentences |
| `generation_settings.json` | Versions, parameters, seeds and environment notes for both generators |

AASIST scores are in `results/258_aasist_fresh_tts.tsv`, produced by the last cell of `baselines/shriya_258_aasist_scoring.ipynb`.

## Audio

Audio is not in this repo because the F5-TTS weights are non-commercial. It lives on the team Drive under `CMPE258_Deepfake/shriya_aasist/fresh_tts/` in these folders:

- `real_libritts_16k/`
- `f5tts_16k/`
- `cosyvoice2_16k/`
- `prompts/`

You can also regenerate it by running the two notebooks in order.
