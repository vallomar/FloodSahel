# FloodSahel

**An end-to-end deep learning and MLOps platform for flood detection and forecasting in Mauritania**

*Plateforme de détection et de prévision des inondations en Mauritanie, basée sur le Deep Learning et le MLOps*

Final-year Master's project, Omar Med Vall, FST, Université de Nouakchott.

In October 2024 the Senegal River flooded villages in Guidimakha, Gorgol, Brakna and Trarza. In summer, short
violent storms flood towns far from the river. This project studies both: it maps water on radar images, and
it forecasts dangerous river levels and heavy rain up to 72 hours ahead.

> Research prototype. **Not an emergency warning system.** Forecast outputs are hazard proxies (extreme
> modelled discharge, extreme rainfall), not confirmed probabilities that a village will be flooded.

## Status

| Part | Status |
|---|---|
| Data inventory and sources | Done, see [docs/data_inventory.md](docs/data_inventory.md) |
| Global detection data (Sen1Floods11, 446 chips) | Downloaded and checked |
| Forecasting data (8 sites, 2000-2024) | Downloaded and checked |
| U-Net | First CPU training; full GPU training on Colab to do |
| Forecasting models and baselines | Trained and tested |
| Mauritanian Sentinel-1 images | Script written, needs an Earth Engine account |
| Evaluation of the U-Net on Mauritania | **Not started** |
| DVC | Pipeline defined; no remote storage and no full `dvc repro` yet |
| MLflow | Tracking works locally; registry not started |
| API, Gradio app, Docker, monitoring, retraining, agent | Not started |

## Results: water detection

First training of the U-Net: 15 epochs on a CPU, starting from ImageNet weights, 357 chips from 7 flood events.
Nigeria and Spain were used for validation. Bolivia and Somalia were never seen before the final test.

| Test event | U-Net IoU | U-Net F1 | Otsu threshold IoU | Otsu F1 |
|---|---|---|---|---|
| Bolivia (15 chips) | **0.68** | 0.81 | 0.38 | 0.55 |
| Somalia (26 chips) | **0.24** | 0.39 | 0.10 | 0.19 |
| Both | **0.42** | 0.59 | 0.19 | 0.32 |

The U-Net clearly beats the simple threshold, but **it is weak on dry land**. In Somalia only 32 % of the pixels
it calls water are water. The likely cause is visible below: dry, smooth ground is as dark as water on radar.
Mauritania is also dry, so the same problem should be expected there. It has to be measured on local images.

![Radar image, reference and U-Net errors for one Bolivia chip and one Somalia chip](reports/figures/detection_test_examples.png)

Numbers: [detection_cpu15.json](reports/metrics/detection_cpu15.json) (same settings as `params.yaml`, except
15 epochs and patience 6). The full 60-epoch GPU run has not been done yet.


## Results: forecasting

Test period 2020-2024. Training used 2000-2016 and validation 2017-2019. Scores are for **onset days**: the
threshold is not yet exceeded when the forecast is issued. Including days when the river is already high makes
every method look excellent (persistence alone reaches a PR-AUC of 0.99 at 24 h).

**River: discharge above the local 95th percentile** (Rosso, Boghé, Kaédi, Gouraye). PR-AUC, higher is better:

| Model | 24 h | 48 h | 72 h |
|---|---|---|---|
| Persistence (level today) | 0.14 | 0.16 | 0.19 |
| Climatology (season) | 0.07 | 0.13 | 0.19 |
| Trend (today's rise continues) | 0.54 | 0.44 | 0.39 |
| **XGBoost (selected)** | **0.73** | **0.69** | **0.63** |
| LSTM | 0.57 | 0.59 | 0.56 |

XGBoost beats the LSTM here, so the LSTM is not the selected model. The test holds only 33 threshold
crossings, and the four towns often rise together, so there are fewer than 33 independent floods. The 90 %
interval for XGBoost at 24 h is 0.55 to 0.86.

**Rain: daily total above the local 90th percentile of wet days** (six towns):

| Model | 24 h | 48 h | 72 h |
|---|---|---|---|
| **Climatology (selected)** | 0.05 | 0.10 | 0.15 |
| Persistence | 0.06 | 0.07 | 0.08 |
| XGBoost | 0.07 | 0.10 | 0.13 |
| LSTM | 0.06 | 0.10 | 0.13 |

**No model learned to forecast heavy rain** better than the calendar does. Past local weather says little about
the next storm. The next step is to add archived weather forecasts as inputs.

## How it works

**Detection.** A U-Net with a ResNet34 encoder reads two radar bands (VV, VH) and gives a water probability
per pixel. Smooth water reflects radar away from the satellite, so it looks dark. The loss is BCE + Dice:
BCE scores every pixel, and Dice = 1 − 2·|P∩Y| / (|P|+|Y|) stops the model from ignoring water, which covers
only about 10 % of pixels. The flood is then `water after AND NOT water before`, so permanent rivers are not
counted. Areas are measured in an equal-area projection.

**Forecasting.** The LSTM reads the last 30 days. Its head predicts q₁, q₂, q₃, the chance that the threshold is
first crossed on day 1, 2 or 3, and p(h) = 1 − ∏(1 − qₖ). The three outputs can therefore never contradict
each other: p(24 h) ≤ p(48 h) ≤ p(72 h).

**Protection against data leakage**

- Images are split by flood event, never by chip.
- Series are split by date, with a 3-day gap so that no target crosses a boundary.
- Thresholds and scaling use the training years only. Tests check that changing the future does not change a feature.
- Decision thresholds and the selected model come from validation only.

## Run it

```bash
pip install -e ".[dev]"
pytest

python -m floodsahel.forecasting.ingest      # download (free API, no key)
python -m floodsahel.forecasting.features
python -m floodsahel.forecasting.train

python -m floodsahel.detection.ingest        # 700 MB
python -m floodsahel.detection.train         # GPU recommended
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Notebooks for Google Colab:
[02 Mauritania images](https://colab.research.google.com/github/vallomar/FloodSahel/blob/main/notebooks/02_mauritania_data_collection.ipynb) ·
[03 U-Net training](https://colab.research.google.com/github/vallomar/FloodSahel/blob/main/notebooks/03_unet_training.ipynb) ·
[04 Forecasting](https://colab.research.google.com/github/vallomar/FloodSahel/blob/main/notebooks/04_forecasting_training.ipynb)

## Known limits

- Discharge comes from a model (GloFAS), not from river gauges, and it does not measure water in a village.
- The discharge series changes GloFAS run after July 2022, inside the test period.
- "Today's" discharge and rain are assumed to be known on the day. In real use they arrive days late.
- Near Boghé the modelled river is about 67 km off its true course.
- ERA5 rain is too coarse for local storms: it nearly misses the documented floods of July 2022 and 2023.
- Radar misses water under dense plants and between buildings, and smooth dry sand can look like water. That
  second risk matters in Mauritania and has not been measured yet.

## References

Bonafilia et al. (2020), *Sen1Floods11*, CVPR Workshops. Ronneberger et al. (2015), *U-Net*, MICCAI.
Harrigan et al. (2020), *GloFAS-ERA5*, ESSD 12. Hochreiter and Schmidhuber (1997), *Long Short-Term Memory*.
