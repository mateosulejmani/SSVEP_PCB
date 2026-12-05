# Host

```
pip install -e .[test]
python -m ssvep_host                              # control window
python -m ssvep_host.stim --windowed              # stimulus on its own
python -m ssvep_host.analysis sessions/<time>     # analyse a session
python -m ssvep_host.bench selftest               # ADC check over USB (needs .[bench])
python -m ssvep_host.scope                        # live 30 s view + spectrum, unfiltered
python -m ssvep_host.scope --ble --flicker 15     # + flashing target, SNR at its frequency
python -m ssvep_host.session survey             # timed session: can each frequency be spotted?
python -m ssvep_host.session train              # decoder training run (repeat; pooled by the report)
python -m ssvep_host.analysis.report sessions/train-*   # SNR, accuracy vs window, confusion
python -m ssvep_host.live                       # live decoder: 4 targets, the one you look at turns green
python -m ssvep_host.live --test                # cued test: online accuracy, time per selection, ITR
python -m ssvep_host.live --sim --windowed      # no hardware: the mouse pointer stands in for your gaze
python -m ssvep_host.speller                    # type by looking: 3 choices per letter, 1 s dwell each
python -m ssvep_host.speller --phrase "HELLO"   # copy-spelling with hints, 2 s dwell; prints chars/min
python -m ssvep_host.online sessions/train-*    # replay the live decoder over recorded runs
python -m ssvep_host.decoder sessions/train-*   # trained feature decoder: train/test split, leave-one-run-out
pytest
```

`notebooks/ssvep_walkthrough.ipynb` walks through the training runs: raw and filtered
waveforms, averaged responses, spectra and a spectrogram, CCA on one trial step by step,
classification of every trial, and the live decoder replayed. Open it in VS Code, pick
the Python environment `ssvep_host` is installed in as the kernel, and Run All.

| Module | Job |
|---|---|
| `app.py` | Control window |
| `stim/` | Stimulus window (separate process) |
| `device.py` | BLE, USB serial, simulator |
| `recorder.py` | Saves sessions |
| `analysis/` | Photodiode onsets, epochs, CCA / FBCCA |
| `bench.py` | Bench checks: ADC self-test, touch test, plots |
| `scope.py` | Bench scope: raw traces, spectrum, DC / rms / gain readout |
| `session.py` | Survey and training sessions over BLE: stimulus + scope + report |
| `stim/flicker.py` | Free-running flicker you retune from the keyboard (with `scope --flicker`) |
| `online.py` | Live decoder (sliding-window CCA, debounced) and its replay over recordings |
| `live.py` | Live decoding: stimulus + scope + decoder panel, free or cued-test mode |
| `speller.py` | Speller: letter tree over the live targets, dwell-to-select, copy-spelling |
| `decoder/` | Trained feature decoder: per-candidate features, multinomial logit, evaluation |

`INA_GAIN` in `protocol.py` (501) must match the front-end gain resistors.

See [docs/session.md](../docs/session.md).
