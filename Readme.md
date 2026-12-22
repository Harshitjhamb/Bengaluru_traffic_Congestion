# Bengaluru traffic incident response

**Gridlock Hackathon 2.0 · Event-driven congestion**

Explore an incident in Bengaluru, see which factors affect its priority and closure scores, and divide a limited pool of officers across several incidents. The app runs three XGBoost models locally in Streamlit. It uses historical events and has no live traffic feed or dispatch connection.

> **For simulation only.** Confirm closures, staffing needs and jurisdiction with a qualified operator. The closure model missed 47 of 123 recorded closures in the later-event test. A low score cannot rule out a closure.

## Run the app

Use Python 3.12. The repository includes native XGBoost model files, so inference works without the private training CSV.

```bash
git clone https://github.com/Harshitjhamb/Bengaluru_traffic_Congestion.git
cd Bengaluru_traffic_Congestion
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/app_v2.py
```

On Windows, use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. On macOS, if XGBoost reports a missing `libomp.dylib`, install the OpenMP runtime with `brew install libomp` and restart Streamlit.

Open [localhost:8501](http://localhost:8501). Try a vehicle breakdown at Silk Board, add it to **Staffing plan**, then add a second incident at Hebbal. Reduce the available headcount to see where shortfalls occur.

- **Incident** updates as you edit event type, cause, vehicle, coordinates, zone or local time. Expand the explanation for the severity calculation and grouped TreeSHAP contributions in log-odds.
- **Staffing plan** keeps a queue for the current session. Each request is capped and total assignments cannot exceed the available staff.
- **Evaluation** shows coverage, false alarms, missed closures and duration error. Scores are uncalibrated model outputs.

## What the tests show

The ASTRAM sample has 8,173 events from November 2023 through April 2024. Cleaning retained 8,104. For the shipped model, 4,862 earlier events formed the training split, 1,621 formed the validation split and 1,621 formed the test split. Of the latter, 1,567 were within supported coverage and 54 were declined. The test window runs from 15 March to 8 April 2024 in India Standard Time.

| Evaluation | Task | Scored / held out | Accuracy | Precision | Recall | F1 | ROC AUC | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Later events | High priority | 1,567 / 1,621 | 87.9% | 91.8% | 88.7% | .902 | .943 | .963 |
| Later events | Closure | 1,567 / 1,621 | 85.4% | 29.5% | 61.8% | .399 | .803 | .363 |
| Unseen areas | High priority | 1,128 / 1,292 | 63.3% | 56.8% | 66.5% | .612 | .658 | .565 |
| Unseen areas | Closure | 1,128 / 1,292 | 82.2% | 33.3% | 54.6% | .414 | .765 | .430 |

The spatial experiment fits a separate model after holding out entire 0.02° grid cells. Accuracy falls substantially for high priority in unfamiliar areas. Both evaluations exclude unsupported points and use the vehicle and zone fields when recorded. Performance may differ if users leave them unknown.

**Closure tradeoff.** The validation-selected cutoff is 0.3953. At that cutoff the model flagged 76 closures and produced 182 false alarms. At 0.5 the same model flagged 57 and produced 109 false alarms on the same incidents. Always predicting no closure would score 92.2% accuracy but detect zero closures. The original V2 scores came from a different split with a test-tuned cutoff and are not directly comparable.

**Duration.** Only closed incidents lasting 0–24 hours are eligible. The later-event evaluation includes 496 such cases. The model's mean absolute error was 101.5 minutes, compared with 93.5 minutes for the training median. The app shows both the prediction and the historical median. In the spatial experiment the corresponding errors were 77.4 and 81.6 minutes on 363 cases. Treat these estimates as exploratory. An initial evaluation prompted the duration baseline comparison. The final selection uses validation error, and a new time window is needed for independent confirmation.

[Later-event metrics](models/metrics.json) · [Spatial metrics](models/spatial_metrics.json) · [Priority feature importance](assets/model1_feature_importance.png)

| Priority | Road closure |
|---|---|
| ![Priority confusion matrix](assets/model1_confusion_matrix.png) | ![Road closure confusion matrix](assets/model2_confusion_matrix.png) |

## Modelling decisions

1. The training script converts offset-aware timestamps to IST and treats naive values as local. It removes duplicates, demo events, inconsistent times, invalid labels and out-of-area rows. Missing closure timestamps do not exclude an event from classification.
2. A shared [feature transformation](app/features.py) encodes cyclical time, weekends, local peak hours, cause interactions, vehicle type, zone and distances to six fixed reference points. Model coordinates are rounded to three decimal places. The priority classifier excludes corridor.
3. Geographic summaries come only from the training partition. The app rejects nonfinite coordinates, points outside the demo envelope and locations farther than 2 km from any supported grid centre. Closure and duration use the same inferred corridor during fitting and prediction.
4. The closure classifier compares six weight, depth and tree-count settings on validation data. The selected cutoff maximizes F2, which gives more weight to recall than precision. Test labels do not choose models or thresholds.
5. Duration training uses out-of-fold priority and closure predictions grouped by GPS pair. No true priority or closure labels enter the duration features. Rows whose closures occurred after the next time split began are excluded from duration fitting or validation. Three log-duration regressors and a median baseline compete on validation MAE.

## How recommendations work

Severity adds the cause weight, one point for unplanned or two for planned, one for low priority or two for high, and two if closure is flagged. Risk is low at 4 or below, medium at 5–7, high at 8–9 and critical at 10–11. The [staffing table](app/features.py) is a manually chosen simulation rule.

The [allocation routine](app/engine.py) maximizes the sum of `severity × log(1 + assigned)` across incidents. It awards each next officer to the largest remaining marginal gain, breaking ties by queue order. This objective gives diminishing returns and does not account for shifts, travel time, district boundaries or personnel qualifications.

Station and corridor suggestions use coarse historical cells. Cells require at least five observations. A label needs at least five matching records and a strict majority. The nearest usable label within 2 km is a historical association. The app shows no station distance in this mode.

For distances, supply an independently verified `private/stations.csv` with columns `police_station,latitude,longitude`. The app then uses straight-line distance to the nearest listed station site. No official directory is bundled. The default map is drawn locally. Enabling street tiles may contact a third-party map provider.

## Reproduce training

Place an authorized CSV at `Dataset/Hack_dataset.csv` or pass `--data PATH`. Required fields are `start_datetime`, `closed_datetime`, `event_type`, `event_cause`, `priority`, `requires_road_closure`, `latitude`, `longitude`, `police_station` and `corridor`. Optional fields are `end_datetime`, `veh_type` and `zone`.

```bash
python notebook/train_v2.py --split time --output private/time
python notebook/train_v2.py --split spatial --output private/spatial
INCIDENT_MODEL_DIR=private/time python -m streamlit run app/app_v2.py
```

Each run needs a fresh output directory and produces three UBJ model files, a manifest and a metrics file. The shipped spatial report comes from the second run. Use `python -m pip install matplotlib==3.10.8` and `python -m notebook.render_metrics` to refresh the figures from the shipped models. The other EDA plots in `assets/` are from the original exploratory analysis.

## Tests and data handling

```bash
python -m pip check
python -m unittest discover -s tests -v
```

Tests cover all six hotspots, 15 supported causes, both event types, invalid coordinates, simulated staffing shortages, Streamlit interactions and an end-to-end synthetic retraining run. One test changes held-out labels and checks that the fitted models stay identical.

Keep source CSVs, private directories and detailed maps out of Git. The native models and coarse summaries still reflect historical patterns. Previous Git revisions may retain the old pickle and detailed map. Dataset rights remain with the ASTRAM data providers and hackathon organizers.
