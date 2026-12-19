# Site-level conformal false-alarm control for Sentinel-2 change detection

Code and result tables for the paper

> S. Malikov, "Site-level conformal calibration for distribution-free false-alarm
> control in Sentinel-2 change detection under domain shift", submitted to the
> *Journal of Applied Remote Sensing* (SPIE).

The method is post-hoc: it takes the probability maps of any trained change
detector and chooses a threshold with a guarantee on the false-positive rate (FPR).

## What is here

| Folder | Content |
|---|---|
| `code/ccd/` | Risk curves per tile (FPR, FDP, object FDP), CRC, Learn-then-Test, baselines |
| `code/` | Detectors (FCEF, SiamDiff, BIT-style, SSL4EO-S12 ResNet-50), OSCD loader, training, inference on RaVAEn, all scenario scripts, figures |
| `tests/` | Synthetic checks that CRC and LTT meet their guarantees |
| `results/` | CSV result tables used in the paper |

## Calibration rules

* **CRC**: conformal risk control, expected FPR of a new tile <= alpha.
* **LTT**: Learn-then-Test (Hoeffding-Bentkus, fixed sequence), P(risk <= alpha) >= 1 - delta; also for FDP.
* **City-CP**: site-level split conformal. For each calibration site take the smallest
  threshold whose site FPR stays <= alpha; use the ceil((K+1)(1-delta))-th smallest of
  these K thresholds. P(FPR at a new site <= alpha) >= 1 - delta if sites are exchangeable.
  Needs K >= 1/delta - 1 sites (9 for delta = 0.1).
* Weighted CRC, fixed 0.5, best-F1, pixel quantile, local CRC/LTT, oracle (reference rules).

## Install

    pip install -r requirements.txt
    PYTHONPATH=code python -m pytest -q tests

## Data

* OSCD (Daudt et al., 2018). The training script downloads it from the Hugging Face
  dataset `hkristen/oscd`.
* RaVAEn (Ruzicka et al., 2022), available from its authors. Tifs are LZW-compressed
  (needs `imagecodecs`).

## Reproduce (one GPU, e.g. Google Colab T4)

    # 1. train a detector (fcef | siamdiff | bit | ssl4eo), seeds 42, 43, 44
    python code/train.py --model ssl4eo --pretrained --lr 1e-4 --seed 42 \
        --images "<OSCD>/Images" --train-labels "<OSCD>/Train Labels" \
        --test-labels "<OSCD>/Test Labels" --out runs/ssl4eo_s42
    # (fcef, siamdiff, bit: default lr 3e-4; the settings of each run are in runs/<run>/config.json)

    # 2. S1 and S2 baseline rules
    PYTHONPATH=code python code/run_oscd_calibration.py --preds runs/ssl4eo_s42/preds \
        --out runs/ssl4eo_s42/calib64 --tile 64

    # 3. score maps on RaVAEn
    python code/ravaen_infer.py --zips <folder with RaVAEn zips> --runs runs/*_s*

    # 4. scenarios and figures (all runs at once)
    python code/run_shift_s2.py --runs runs/*_s* --tile 64 --out runs/s2_shift.csv
    python code/run_s4_local.py --runs runs/*_s* --out runs/s4_local.csv
    python code/run_s3.py       --runs runs/*_s* --out runs/s3_ravaen.csv
    python code/run_extra.py    --runs runs/*_s* --out runs/extra_objfdp_oracle.csv
    python code/make_figs.py    --root runs --out figs

Fixed settings: 64 x 64 px tiles, alpha in {0.5%, 1%, 2%} for FPR and
{0.1, 0.2, 0.3} for FDP, delta = 0.1, 100 random splits with seed 20270101.

## License

MIT, see `LICENSE`.
