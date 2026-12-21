"""OmniVoice (k2-fsa; code Apache-2.0, model CC-BY-NC-4.0) as a v2 base: data preparation from
real Manipuri recordings, fine-tuning with OmniVoice's own trainer, and generation for the
scorecard. Runs in its own environment (torch 2.11 + torchaudio, `pip install omnivoice`).

Token extraction on a CPU: run `omnivoice.scripts.extract_audio_tokens` with OMP_NUM_THREADS=1
(and MKL_NUM_THREADS=1). Each worker otherwise starts one thread per core, and on 4 cores three
workers ran 30 times slower (2.6 clips a minute instead of 30).
"""
