# Material Intensity Predictor

This repository packages the current notebook-trained material-intensity model from `prediction_model.ipynb` together with the Streamlit app that serves it.

Web app: https://predictmi.streamlit.app/

## Source Of Truth

The current model is defined, trained, evaluated, and exported from `prediction_model.ipynb`.

The main exported files are:
- `model_finalquery.joblib` - primary serialized `FinalQueryModel`
- `preprocessor.joblib` - fitted preprocessing pipeline
- `model_classes.py` - lightweight class definitions for `joblib` deserialization in the app
- `model_info.json` - saved schema and training metadata

`Material_Intensity_Predictor.py` loads `model_finalquery.joblib` first and falls back to `model.joblib` for backward compatibility.

## Model Overview

The exported model is a two-stage `FinalQueryModel`:

- Stage 1: `ObservationModel` fits one calibrated `XGBClassifier` per material and predicts `P(recorded | x)`.
- Stage 2: `IntensityModel` fits one quantile-regression `XGBRegressor` plus one mean-regression `XGBRegressor` per material in `log1p` space.
- Stage 2 uses inverse-propensity sample weights derived from Stage 1 out-of-fold probabilities.
- The current export keeps `BLEND_MAX_ALPHA = 0.0`, so archetype-mean blending is disabled in the shipped model.

Important interval note:

- `query()` returns the raw Stage 2 quantile outputs `p05`, `p50`, and `p95`.
- Validation-set conformal calibration is computed in the notebook for evaluation reporting only; it is not baked into `model_finalquery.joblib`.

## Input Schema

`model_info.json` records the notebook feature list as:

- `Construction period`
- `Construction period bucket`
- `Typology`
- `Primary Code`
- `Hybrid Structure`
- `Country`
- `Geo_macro`

The saved `preprocessor.joblib` currently transforms these columns:

- numeric: `Construction period`
- categorical: `Construction period bucket`, `Typology`, `Primary Code`, `Hybrid Structure`, `Country`, `Geo_macro`

Archetype support metadata is computed from:

- `Construction period bucket`
- `Typology`
- `Primary Code`
- `Country`

Implementation note:

- The saved `preprocessor.joblib` transforms `Hybrid Structure` as a categorical feature alongside the others listed above.
- The current Streamlit app should supply `Geo_macro` when serving freshly exported notebook artifacts.

## Prediction Outputs

For each material (`Concrete`, `Glass`, `Steel`, `Wood`, `Brick`), `FinalQueryModel.query()` returns:

- `database_reporting_probability` - probability that the material is recorded in the source database
- `p_recorded` - alias of `database_reporting_probability`
- `p05`, `p50`, `p95` - conditional reported-intensity quantiles in kg/m²
- `mean` - conditional reported-intensity mean in kg/m²
- `expected_reported` - `p_recorded * p50`
- `n_observed_train` - number of observed training rows for that material
- `coverage_warning` - `True` when `n_observed_train < 30`
- `archetype_n_train` - number of training rows matching the input archetype
- `archetype_support_level` - one of `none`, `very_low`, `low`, `medium`, `high`

## Current Training Summary

From `model_info.json`:

- `SEED = 42`
- data split: train `1848`, validation `396`, test `396` (deterministic, ID-based split; see `fixed_split_manifest.csv` in the main [material-intensity](https://github.com/City-Syntax/material-intensity) repository)

Observed training rows per material:

| Material | Observed Train Rows |
|---|---:|
| Concrete | 1450 |
| Glass | 920 |
| Steel | 1674 |
| Wood | 1530 |
| Brick | 1259 |

## Held-Out Test Metrics

From the latest evaluation export (single fixed test split; see the [material-intensity](https://github.com/City-Syntax/material-intensity) repository for the paper's primary 5-fold cross-validated results):

| Material | AUC | MAE | RMSE | R2 | Uncal. Cov. | Cal. Cov. |
|---|---:|---:|---:|---:|---:|---:|
| Concrete | 0.922 | 442.56 | 687.85 | 0.369 | 0.818 | 0.886 |
| Glass | 0.963 | 1.30 | 2.55 | 0.171 | 0.885 | 0.922 |
| Steel | 0.957 | 27.34 | 98.76 | 0.070 | 0.848 | 0.888 |
| Wood | 0.926 | 9.98 | 18.68 | 0.697 | 0.800 | 0.925 |
| Brick | 0.946 | 250.48 | 966.50 | 0.088 | 0.872 | 0.917 |

`Cal. Cov.` refers to validation-derived conformal calibration analysed during evaluation, not to interval values returned directly by the exported model.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run Material_Intensity_Predictor.py
```

If you regenerate artifacts from `prediction_model.ipynb`, rerun the export cell so these files are refreshed together:

- `model_finalquery.joblib`
- `preprocessor.joblib`
- `model_info.json`
- `model_classes.py`
- `Material_Intensity_Predictor.py`

## Troubleshooting

- If port `8501` is occupied: `streamlit run Material_Intensity_Predictor.py --server.port 8502`
- Confirm `model_finalquery.joblib`, `preprocessor.joblib`, `model_classes.py`, and `model_info.json` exist in the project root.
- If `joblib.load` fails on the model artifact, ensure `model_classes.py` is available so the app can register `ObservationModel`, `IntensityModel`, and `FinalQueryModel` under the `prediction_model` module name.

## Inference Example

```python
import joblib
import pandas as pd

model = joblib.load("model_finalquery.joblib")
pre = joblib.load("preprocessor.joblib")

input_df = pd.DataFrame([
	{
		"Construction period": 2010,
		"Construction period bucket": "post_2010",
		"Typology": "R-SFH",
		"Primary Code": "C",
		"Country": "Singapore",
		"Geo_macro": "Asia",
	}
])

x_proc = pre.transform(input_df)
result = model.query(x_proc, X_raw=input_df)
print(result["Concrete"].keys())
```
