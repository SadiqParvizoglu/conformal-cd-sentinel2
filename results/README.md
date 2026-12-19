# Result tables

CSV files produced by the scripts in `code/` (all runs: 4 detectors x 3 seeds, 64 x 64 px tiles).

| File | Scenario | Script |
|---|---|---|
| `s2_shift.csv` | S2, unseen OSCD city: CRC, LTT, City-CP, weighted CRC | `run_shift_s2.py` |
| `s4_local.csv` | S4, m labelled tiles from the new city | `run_s4_local.py` |
| `s3_ravaen.csv` | S3-A to S3-D on RaVAEn | `run_s3.py` |
| `extra_objfdp_oracle.csv` | object-level FDP (S1, S2) and oracle thresholds | `run_extra.py` |
| `<detector>_s<seed>/s1.csv`, `s2.csv` | S1 random splits and S2 baseline rules | `run_oscd_calibration.py` |

Columns: `risk` is the realised test risk, `recall` the pooled recall, `trivial`
whether the threshold predicts nothing; a violation is `risk > alpha`.
