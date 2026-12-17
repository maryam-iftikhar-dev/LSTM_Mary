# Deep learning-based M-ary spread spectrum UWA communication: reimplementation and improvement

Reimplementation of the paper below, plus a proposed improvement. Everything here was produced by one end-to-end run of the notebook on Kaggle (GPU). The figures and numbers in this README are copied directly from that run's output files in [`results/`](results).

**Paper:** Qiao, G., Liu, Y., Zhou, F., Zhao, Y., Mazhar, S. & Yang, G. (2022). Deep learning-based M-ary spread spectrum communication system in shallow water acoustic channel. *Applied Acoustics*, 192, 108742. https://doi.org/10.1016/j.apacoust.2022.108742

No code or data were released with the paper and no public implementation could be found, so the whole simulation chain was rebuilt from the paper's description.

## Repository structure

```
uwa-mary-ss-lstm/
├── MarySS_LSTM_UWA_Kaggle.ipynb   # the executed Kaggle notebook (all outputs included)
├── code/
│   ├── sim.py                     # transmitter, BELLHOP channels, conventional receiver, OMP + VTRM
│   ├── dl.py                      # dataset generation, LSTM / BiLSTM / SBULSTM, proposed model, training
│   ├── requirements.txt
│   └── bellhop/                   # BELLHOP input (.env) and output (.arr, .prt) files used in the run
│       ├── grid.*                 # 216-channel training/test grid
│       └── mm.*                   # displaced-node channels for the mismatch test
├── figures/                       # all figures produced by the run
└── results/
    ├── summary.csv                # BER of every receiver, scheme 1 and scheme 2
    ├── paper_vs_ours_fig8a.csv    # our scheme 1 BER next to values read from the paper's Fig. 8(a)
    ├── ablation_G31.csv           # ablation of the proposed receiver
    ├── clock_offset_G31.csv       # sampling-rate offset experiment (paper Sec. 4)
    ├── results.json               # all results, including the mismatch test
    └── run_log.txt                # console output of the run
```

The notebook is self-contained: it writes `sim.py` and `dl.py` itself (the copies in `code/` are identical), so it can be run on its own.

## How to run

1. Upload `MarySS_LSTM_UWA_Kaggle.ipynb` to Kaggle.
2. In the notebook settings, turn **Internet on**: BELLHOP is compiled from the [Acoustics Toolbox](https://github.com/oalib-acoustics/Acoustics-Toolbox) source.
3. Set **Accelerator** to a GPU. On CPU the run does not finish within Kaggle's 12-hour limit.
4. Run all. The config cell should print `device: cuda`. Outputs are written to `/kaggle/working/results`.

`QUICK = True` in the configuration cell gives a short smoke test with tiny data. Its numbers are not meaningful.

## What was reimplemented

| Item | Setting (as in the paper unless noted) |
|---|---|
| Modulation | M-ary DSSS: 2 bits/symbol. Bit 2 selects one of two m-sequences (preferred pair), bit 1 sets the BPSK sign |
| Signal | 48 kHz sampling, 6 kHz carrier, 4 kHz bandwidth, 0.5 ms chips, Tukey chip window, spreading gain G = 31 and 63 |
| Channels | BELLHOP, 90 m water, source and receiver depths 5:10:55 m, range 2:0.2:3 km, beams ±50° → 216 CIRs. All 216 are used for training; 54 (every 4th) are tested with new data and noise |
| Conventional receiver | De-carrier + correlation with both codes (Eqs. 3–6), synchronised to the main path |
| Preprocessing (scheme 2) | 0.1 s LFM probe → OMP channel estimate → virtual time reversal mirror (VTRM) |
| Paper models | LSTM(20), BiLSTM(20), SBULSTM = BiLSTM(20) → LSTM(10); softmax, cross-entropy, Adam; trained at −5 dB only |
| Data | 100 symbols (200 bits) per frame; 5 training frames per channel (108,000 symbols) |

**Assumptions, because the paper does not give them:**
- **Sound speed profile and seabed.** The measured South China Sea profile and the bottom parameters are not published. A typical shallow-water profile (1540 → 1526 m/s) and a silty bottom (1550 m/s, 1.5 g/cm³, 0.8 dB/λ) were used.
- **Synchronisation.** The receiver synchronises on the first arrival whose amplitude is at least 7% of the strongest. Later, stronger reflections with random carrier phase then corrupt the correlator, which is the failure the paper describes in Sec. 3.2. This reproduces the conventional receiver's high BER floor.
- **SNR reference.** The paper does not define its SNR. Noise is white over the full 0–24 kHz band, and the paper's SNR axis is mapped to it by one global constant (`SNR_OFFSET = +8 dB`). This is the same for every receiver, so comparisons stay fair.
- **Input framing.** Each symbol's waveform is fed to the LSTMs as a sequence of chips (G steps × 24 samples).
- **Model selection.** 10-fold cross-validation was replaced by a 10% hold-out set with the best-epoch checkpoint.

## Proposed improvement: context-aware learned-RAKE CNN-BiLSTM

The paper's receiver classifies each symbol on its own from 744–1512 raw samples. The proposed receiver changes three things:

1. **Context window.** The input is [previous | current | next] symbol. Multipath energy that arrives after the symbol ends is collected, and interference from the previous symbol can be cancelled instead of treated as noise.
2. **Learned RAKE front end.**
   - A convolution spanning one chip learns carrier/chip matched filters.
   - A convolution spanning one whole symbol (64 filters) learns the code correlators. It is evaluated at every delay from −2 ms to +15.5 ms, so each output is one multipath "finger".
   - A BiLSTM(32) runs along this 71-step delay axis and combines the fingers. Attention pooling and a small classifier follow.
3. **Multi-SNR training.** Training frames use SNRs drawn uniformly from −14 to +2 dB (−26 to +2 dB in scheme 2) instead of −5 dB only. The number of training frames is the same as for the paper models.

## Results

Scheme 1, scheme 2, the ablation and the clock-offset test use the 54 test channels: 43,200 test bits per SNR point in scheme 1 and the ablation, 21,600 in scheme 2 and the clock-offset test. The mismatch test uses 36 channels (14,400 bits). A value of **0 means no errors in those bits**, not a true BER of zero. In the figures, zero values are drawn at the 10⁻⁵ floor.

### 1. Scheme 1, no preprocessing (paper Fig. 8)

![Scheme 1 BER](figures/fig8a_scheme1.png)

**G = 31**

| Receiver | -12 dB | -9 dB | -6 dB | -3 dB | 0 dB |
|---|---|---|---|---|---|
| Conventional (CM) | 0.3113 | 0.2890 | 0.2756 | 0.2687 | 0.2678 |
| LSTM | 0.2598 | 0.1799 | 0.1158 | 0.0824 | 0.0708 |
| BiLSTM | 0.2731 | 0.1988 | 0.1341 | 0.0933 | 0.0728 |
| SBULSTM | 0.2344 | 0.1450 | 0.0752 | 0.0403 | 0.0263 |
| **Proposed (ours)** | 0.0378 | 0.0125 | 0.0039 | 0.0009 | 0.0004 |
| *BER reduction, Proposed vs best paper model* | 83.9% | 91.4% | 94.8% | 97.8% | 98.6% |

**G = 63**

| Receiver | -12 dB | -9 dB | -6 dB | -3 dB | 0 dB |
|---|---|---|---|---|---|
| Conventional (CM) | 0.2573 | 0.2357 | 0.2266 | 0.2189 | 0.2140 |
| LSTM | 0.1890 | 0.0976 | 0.0391 | 0.0160 | 0.0086 |
| BiLSTM | 0.1556 | 0.0714 | 0.0251 | 0.0082 | 0.0036 |
| SBULSTM | 0.1887 | 0.0831 | 0.0215 | 0.0042 | 0.0005 |
| **Proposed (ours)** | 0.0110 | 0.0019 | 0.0002 | 2.3e-05 | 0 |
| *BER reduction, Proposed vs best paper model* | 92.9% | 97.3% | 98.9% | 99.4% | 100.0% |

**Comparison with the paper** (paper values read off Fig. 8(a), so approximate):

| G | Receiver | Paper −12 dB | Ours −12 dB | Paper 0 dB | Ours 0 dB |
|---|---|---|---|---|---|
| 31 | Conventional (CM) | 0.38 | 0.3113 | 0.23 | 0.2678 |
| 31 | LSTM | 0.24 | 0.2598 | 0.045 | 0.0708 |
| 31 | BiLSTM | 0.2 | 0.2731 | 0.027 | 0.0728 |
| 31 | SBULSTM | 0.25 | 0.2344 | 0.037 | 0.0263 |
| 63 | Conventional (CM) | 0.34 | 0.2573 | 0.22 | 0.2140 |
| 63 | LSTM | 0.18 | 0.1890 | 0.022 | 0.0086 |
| 63 | BiLSTM | 0.16 | 0.1556 | 0.013 | 0.0036 |
| 63 | SBULSTM | 0.15 | 0.1887 | 0.006 | 0.0005 |

- **Paper models:** the reimplementation follows the paper closely. At G = 63 they reach lower BER than the paper at 0 dB, and at G = 31 most are somewhat higher.
- **Conventional receiver:** its high, almost flat floor is reproduced (0.27 / 0.21 at 0 dB vs about 0.23 / 0.22 in the paper).
- **G = 63** is better than G = 31 for every receiver, as in the paper.
- **Model ranking:** SBULSTM is the best paper model at 0 dB for both code lengths. The paper reports BiLSTM as best at G = 31, which was not reproduced.
- **Proposed receiver:** at G = 31 it lowers BER by 84% (−12 dB) to 99% (0 dB) relative to the best paper model; at G = 63 by 93% to 100%.

![Conventional receiver BER per channel](figures/fig8b_channels.png)

### 2. Scheme 2, OMP + VTRM preprocessing (paper Fig. 9)

![Scheme 2 BER](figures/fig9a_vtrm.png)

**G = 31**

| Receiver | -24 dB | -21 dB | -18 dB | -15 dB | -12 dB | -9 dB | -6 dB | -3 dB | 0 dB |
|---|---|---|---|---|---|---|---|---|---|
| Conventional (CM) | 0.0399 | 0.0023 | 4.6e-05 | 0 | 0 | 0 | 0 | 0 | 0 |
| LSTM | 0.3488 | 0.2306 | 0.1111 | 0.0345 | 0.0056 | 0.0009 | 4.6e-05 | 4.6e-05 | 0 |
| BiLSTM | 0.3175 | 0.1896 | 0.0810 | 0.0175 | 0.0024 | 0.0004 | 4.6e-05 | 0 | 0 |
| SBULSTM | 0.3499 | 0.2386 | 0.1154 | 0.0302 | 0.0035 | 0.0006 | 0 | 0 | 0 |
| **Proposed (ours)** | 0.0724 | 0.0065 | 0.0002 | 0 | 0 | 0 | 0 | 0 | 0 |
| *BER reduction, Proposed vs best paper model* | 77.2% | 96.6% | 99.7% | 100.0% | 100.0% | 100.0% | – | – | – |

**G = 63**

| Receiver | -24 dB | -21 dB | -18 dB | -15 dB | -12 dB | -9 dB | -6 dB | -3 dB | 0 dB |
|---|---|---|---|---|---|---|---|---|---|
| Conventional (CM) | 0.0051 | 2.3e-05 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| LSTM | 0.3557 | 0.2415 | 0.1229 | 0.0437 | 0.0103 | 0.0022 | 0.0006 | 0.0002 | 0 |
| BiLSTM | 0.3697 | 0.2782 | 0.1472 | 0.0287 | 0.0015 | 0 | 0 | 0 | 0 |
| SBULSTM | 0.3710 | 0.2676 | 0.1418 | 0.0431 | 0.0119 | 0.0016 | 0.0010 | 0.0002 | 0 |
| **Proposed (ours)** | 0.0147 | 0.0002 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| *BER reduction, Proposed vs best paper model* | 95.9% | 99.9% | 100.0% | 100.0% | 100.0% | – | – | – | – |

- **VTRM helps every receiver**, as the paper reports.
- **Paper range is near error-free:** after VTRM, the conventional receiver and the proposed model make no errors over the paper's −12 to 0 dB range, and the paper models stay below 0.012 BER. The axis was therefore extended to −24 dB.
- **Proposed vs paper models:** the proposed receiver is clearly better than all three paper models.
- **The paper's claim is not reproduced.** The paper says the deep learning receivers are better than the conventional receiver after preprocessing. Here, the conventional receiver after VTRM is the best of all (0.0399 vs 0.0724 for the proposed model at −24 dB, G = 31). VTRM focuses the multipath onto the synchronised path, so the correlator becomes close to an optimal detector. The paper's conventional receiver after VTRM (about 0.2 BER at −12 dB) is far weaker than ours, which suggests much poorer channel estimation there.

![VTRM BER per channel](figures/fig9b_channels.png)

### 3. Robustness to node displacement (paper Fig. 10)

Receiver at 15 m (36 matched and 36 mismatched channels). "Mismatched" channels move the source 2 m deeper and 50 m further away, so the test CIRs were never seen in training. Models are those from scheme 1.

![Mismatch](figures/fig10_mismatch.png)

| G | Receiver | Matched −12 dB | Mismatched −12 dB | Matched 0 dB | Mismatched 0 dB |
|---|---|---|---|---|---|
| 31 | LSTM | 0.2329 | 0.3676 | 0.0615 | 0.3097 |
| 31 | BiLSTM | 0.2408 | 0.3956 | 0.0667 | 0.3570 |
| 31 | SBULSTM | 0.2119 | 0.3931 | 0.0237 | 0.3338 |
| 31 | **Proposed (ours)** | 0.0352 | 0.1827 | 0.0003 | 0.1631 |
| 63 | LSTM | 0.1701 | 0.3129 | 0.0085 | 0.2878 |
| 63 | BiLSTM | 0.1540 | 0.2740 | 0.0028 | 0.2082 |
| 63 | SBULSTM | 0.1618 | 0.3305 | 0.0003 | 0.2955 |
| 63 | **Proposed (ours)** | 0.0085 | 0.1055 | 0 | 0.0933 |

- **Not reproduced:** the paper reports no significant impact from node displacement. Here every receiver degrades strongly on displaced channels; the paper models end at 0.21–0.36 BER, close to the conventional receiver.
- **Proposed receiver:** it degrades least and stays the best (0.163 at G = 31 and 0.093 at G = 63, at 0 dB).
- **Interpretation:** the networks largely memorise the training channels. The paper does not say how far its nodes were moved, so its test may have used smaller displacements.

### 4. Ablation of the proposed receiver (G = 31, scheme 1)

| Variant | -12 dB | -9 dB | -6 dB | -3 dB | 0 dB |
|---|---|---|---|---|---|
| BiLSTM (paper) | 0.2731 | 0.1988 | 0.1341 | 0.0933 | 0.0728 |
| Proposed (full) | 0.0378 | 0.0125 | 0.0039 | 0.0009 | 0.0004 |
| BiLSTM + multi-SNR | 0.2387 | 0.1832 | 0.1333 | 0.1025 | 0.0828 |
| Proposed, no context | 0.1096 | 0.0432 | 0.0153 | 0.0069 | 0.0038 |
| Proposed, single SNR | 0.0646 | 0.0120 | 0.0016 | 0.0004 | 6.9e-05 |

- **Learned-RAKE front end:** even without context it is about 19× better than BiLSTM at 0 dB (0.0038 vs 0.0728).
- **Context window:** adding it gives a further ~10× (0.0004).
- **Multi-SNR training:**
  - It helps only at the lowest SNR (−12 dB: 0.0378 vs 0.0646 with single-SNR training).
  - At −6 dB and above, single-SNR training is better (6.9e-05 vs 3.7e-04 at 0 dB).
  - For the paper's BiLSTM it gives no consistent gain.
  - So it is a trade-off between low and high SNR, not an overall improvement. The gain comes from the architecture and the context window.

### 5. Sampling-rate offset and training-data acquisition (paper Sec. 4, G = 31)

A 20 ppm receiver clock offset. Scheme A sends training data as long groups (2 × 250 symbols per channel), scheme B as short groups (5 × 100 symbols), each with its own sync head. "Resampled" means the clock offset is removed.

| Variant | -12 dB | -9 dB | -6 dB | -3 dB | 0 dB |
|---|---|---|---|---|---|
| BiLSTM scheme A | 0.3087 | 0.2522 | 0.1946 | 0.1612 | 0.1441 |
| BiLSTM scheme A resampled | 0.2686 | 0.1948 | 0.1324 | 0.0957 | 0.0762 |
| SBULSTM scheme A | 0.3073 | 0.2374 | 0.1780 | 0.1422 | 0.1272 |
| SBULSTM scheme A resampled | 0.2299 | 0.1419 | 0.0747 | 0.0370 | 0.0249 |
| Proposed scheme A | 0.1176 | 0.0696 | 0.0450 | 0.0309 | 0.0240 |
| BiLSTM scheme B | 0.2586 | 0.1992 | 0.1478 | 0.1145 | 0.1001 |
| BiLSTM scheme B resampled | 0.2784 | 0.1959 | 0.1364 | 0.0967 | 0.0799 |
| SBULSTM scheme B | 0.2256 | 0.1499 | 0.0859 | 0.0577 | 0.0424 |
| SBULSTM scheme B resampled | 0.2462 | 0.1524 | 0.0902 | 0.0496 | 0.0311 |
| Proposed scheme B | 0.0433 | 0.0157 | 0.0050 | 0.0019 | 0.0012 |

- **Paper's tank finding reproduced for the paper models:** scheme B is better than scheme A (SBULSTM 0.0424 vs 0.1272 at 0 dB), and resampling greatly helps scheme A (SBULSTM 0.1272 → 0.0249).
- **Resampling in scheme B:** the effect is small and mixed.
- **Proposed receiver:** it is best in both schemes and benefits most from short groups (scheme B: 0.0012 at 0 dB).

## Summary

| | Paper claim | This reimplementation |
|---|---|---|
| DL beats the conventional receiver without preprocessing | Yes | **Reproduced** |
| G = 63 better than G = 31 | Yes | **Reproduced** |
| Best model: BiLSTM (G = 31), SBULSTM (G = 63) | Yes | SBULSTM best for both at 0 dB |
| VTRM improves all receivers | Yes | **Reproduced** |
| DL beats the conventional receiver after VTRM | Yes | **Not reproduced**: the conventional receiver is best after VTRM |
| Robust to node displacement | Yes | **Not reproduced**: all receivers degrade strongly |
| Short training groups (scheme B) beat long groups (scheme A); resampling helps | Yes | **Reproduced** |
| **Proposed receiver** | – | 84–99% lower BER than the best paper model at G = 31 and 93–100% at G = 63 (scheme 1); best receiver in the mismatch and clock-offset tests |

## Limitations

- Channel parameters, SNR reference and input framing had to be assumed (see above), so absolute BER values are not expected to match the paper exactly.
- Each result comes from a single training run. No repeated seeds or confidence intervals were computed.
- Channels are static BELLHOP channels without Doppler or time variation, as in the paper's simulations.
