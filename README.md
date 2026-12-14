# Cattle live-weight estimation from 3-D point clouds

Non-contact estimation of a cow's live weight from three Kinect v2 depth views
(left, right, top), with a prediction interval and a flag that says when the
estimate should not be trusted. Research code for a master's thesis (KhNURE)
and the core library behind the REST API and the React web console.

## What it does

```
3 PLY clouds ──► floor fit (RANSAC) ──► animal segmentation ──► body frame (metres kept)
            ──► trunk volume, mid-body cross-section, heights, side areas
            ──► ensemble (physics a·V+b, robust linear, LightGBM)
            ──► weight, 90 % interval, in-operating-range flag + reason
```

A figure-by-figure explanation of the method and of how it plugs into the
API and the web console is in [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md).

## Results on public data (`reports/results.md`)

Two public herds captured with the same three-Kinect setup:

| herd | animals | weight | 3-D ensemble MAE | manual tape model MAE | MAPE |
|---|---|---|---|---|---|
| CowDatabase2, Black Angus | 94 | 556–746 kg | 20.7 kg [17.6, 24.2] | 22.6 kg | 3.34 % |
| CowDatabase, Hereford | 101 | 243–605 kg | 16.1 kg [13.3, 19.4] | 22.1 kg | 3.70 % |

Nested 5-fold CV × 5 seeds, one row per animal, bootstrap CIs over animals.
The model includes a 10-slice back profile from the top view. That feature
set was chosen after comparing eight variants on these same animals, so its
gain (about 1.4 kg on Hereford, 0.7 kg on Black Angus) is exploratory, not
pre-registered.

- **Transfer to a new herd without calibration fails, and the failure is bias**
  for the deployable ensemble (|bias|/MAE 0.88–1.00). With 20–30 reference
  weighings and a slope+intercept correction, the average error comes back to
  within 1 MAPE point of training on the herd itself (90–99 % of random
  reference sets meet that margin).
- **3-D versus manual measurements**: better on the Hereford herd by 6.0 kg
  (bootstrap CI [2.2, 9.9], Wilcoxon p = 0.005, Holm-adjusted p = 0.019,
  exploratory because of the feature selection above); no claimable
  difference on the narrow-range Black Angus herd.
- **The public CowDatabase release mislabels files 22–87** (cloud file N is not
  table row N there). The join was re-derived from heights only; see
  `reports/cowdb1_join_audit.md`. Weight–volume correlation goes from 0.60 to 0.94.

## Install

Python 3.11+.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"          # Windows: .venv\Scripts\pip install -e ".[dev]"
```

## Data

Both datasets are public on GitHub. They are large (≈5 GB each); clone them
anywhere outside this repository:

```bash
git clone --depth 1 https://github.com/ruchaya/CowDatabase2
git clone --depth 1 https://github.com/ruchaya/CowDatabase
```

## Demo for the defence

One command starts the web console on this computer and on phones in the same
Wi-Fi network. It needs only the CowDatabase2 folder (CowDatabase adds a second
demo farm):

```bash
sh scripts/run_demo.sh ../CowDatabase2 ../CowDatabase        # Linux / macOS
scripts\run_demo.bat C:\data\CowDatabase2 C:\data\CowDatabase   # Windows
```

The script creates `.venv` and installs the package on the first run, then runs
`cattle3d demo`. The first start also computes features for the herds (about
a minute per herd) and trains the demo model (seconds); later starts take a few
seconds. The browser opens at `http://localhost:8000/weigh`, and the terminal
prints the phone addresses with a QR code (the same QR code is on the **Ферма**
page).

If the phone cannot open the page, the cause is the network, not the app:

- **Firewall.** On Windows, `run_demo.bat` adds an inbound rule for port 8000
  (Windows asks for administrator rights once). Without it phones time out.
- **Wrong address.** A computer with WSL, Hyper-V, VirtualBox or a VPN has
  several addresses; the terminal prints all of them, try each.
- **Wi-Fi that isolates devices.** Guest and university networks often block
  devices from reaching each other. Install
  [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
  (`winget install Cloudflare.cloudflared`): the scripts then add `--tunnel`,
  which publishes the demo at a temporary `https://….trycloudflare.com`
  address that a phone opens over any network, mobile data included, and the
  QR code points there. The API key in the link still protects the data.
  Without cloudflared, connect the laptop to the phone's own hotspot.

### Public cloud demo (Railway)

`deploy/railway.Dockerfile` builds the same demo as a hosted service. The
build clones both public datasets, computes features, trains the demo model,
seeds the two demo farms and then keeps only the demo animals' clouds
(`scripts/railway_prepare.py`), so the server starts in seconds. On Railway:
connect the repository, set the service's Dockerfile path to
`deploy/railway.Dockerfile`, set the variable `CATTLE3D_API_KEY`, and generate
a domain. Open `https://<domain>/weigh#key=<CATTLE3D_API_KEY>` on a phone.
Scans added there live in the container and reset on each deploy.

What the console shows (Ukrainian, phone and computer):

- **Огляд**: the farm at a glance: animals, scans of the last 14 days by
  status, calibration, drift, estimate against scale weight, recent weighings.
- **Зважити**: pick three PLY files (left, right, top) or one of six demo cows,
  watch the upload and the processing stages, get the weight with its 90 %
  interval and trust status, the depth frames with the animal found in each,
  and a rotatable 3-D view of the whole animal: the three clouds merged with the
  station calibration (camera poses shipped with the datasets), coloured by
  height or by camera, with the 64 trunk slices that make the volume. With a scale weight the error is shown next to it.
  The same file in two slots is caught before upload; the server names a top
  cloud in a side slot or left and right swapped, and the console then offers
  to swap them. If the three clouds still do not line up as one animal (files
  from different cows), the weight is flagged or refused; see the slot and
  same-animal checks in [`docs/API.md`](docs/API.md).
- **Ферма**: herd calibration from reference weighings, drift control, every
  scan with scale readings added afterwards, new farms, the phone QR code.
- **Тварини**: animals of the farm with last weight and daily gain; one
  animal's weight history with its intervals and scale weights. The «3D»
  button of a weighing opens it as it was seen: the result, the depth frames
  and the 3-D model of the points uploaded then (kept for an animal's latest
  20 weighings), to see why a weight was odd, flagged or refused.
- **Модель**: the model card, when an estimate is not trusted, study figures.
- **Про систему**: how the station, service, library and console fit together.

Honesty rule: the six demo cows and the 20 reference cows of each demo farm are
left out of the demo model, and each demo farm is calibrated on those 20
reference cows only, as a new farm would be. A demo weighing is therefore an
out-of-sample prediction. On the 12 demo cows the mean absolute error is
12.6 kg; that number is for illustration, the study figures are above.

The same server is what a farm would reach in the cloud. The `Dockerfile`
packages it; `--public-url https://your.server` makes the QR code point at the
public address instead of the local network.

## Use it

```bash
# 1. Features for both herds -> data/features.csv (a few minutes, 4 processes)
cattle3d extract --cowdb2 ../CowDatabase2 --cowdb1 ../CowDatabase

# 2. Full study -> reports/results.md, reports/figures/*.png, reports/oof_predictions.csv
cattle3d evaluate

# 3. Deployable model trained on both herds -> artifacts/weight_model.joblib
cattle3d train

# 4. Predict one animal
cattle3d predict --left L.ply --right R.ply --top T.ply

# 5. Permissible depth-sensor error -> reports/sensor_limits.md, figure 16
#    (re-extracts every degraded herd; about an hour with 4 processes, cached in data/sensor)
cattle3d sensor --cowdb2 ../CowDatabase2 --cowdb1 ../CowDatabase
```

`predict` prints JSON:

```json
{"weight_kg": 723.0, "lower_kg": 676.3, "upper_kg": 769.6,
 "in_operating_range": true, "size_score": 1.38, "reason": null}
```

### Thesis figures

```bash
# 15 schemes and figures, Ukrainian and English -> reports/figures/thesis/{uk,en}/
cattle3d figures --cowdb2 ../CowDatabase2 --cowdb1 ../CowDatabase
```

Without the dataset paths only the schemes and the result figures are drawn.
Ukrainian captions: [`docs/thesis_figure_captions_uk.md`](docs/thesis_figure_captions_uk.md).

### Calibrating for a new herd

Weigh 10–30 animals on a scale, put their clouds and weights in a CSV
(`left,right,top,weight_kg`), and store a correction for that herd:

```bash
cattle3d calibrate --herd my-farm --reference reference.csv
cattle3d predict --herd my-farm --left L.ply --right R.ply --top T.ply
```

With fewer than 5 animals only the intercept is corrected (from 5, a slope
too when it predicts the reference animals better, each left out in turn),
and with fewer than 9 there is no 90 % interval (the weight is corrected, the bounds are
empty and the prediction says why). The model file keeps the whole
correction: slope, intercept, number of animals, interval width and level,
rule, range of the reference predictions and the id of the model it belongs
to. Models saved by older versions load with their (slope, intercept) pairs
marked as legacy: the weight is still corrected, the lost width is reported
as "recalibrate". An optional `animal_id` column in the CSV guards against
weighing the same animal twice.

### REST API and web console

```bash
pip install -e ".[api]"
cattle3d serve            # console at http://127.0.0.1:8000/, API docs at /docs
```

Herds, scans, scale weighings, per-herd calibration and drift checks over
HTTP, stored in SQLite. See [`docs/API.md`](docs/API.md).

The same server serves the web console at `/`: a React + TypeScript
single-page app (source in `web/`) that uses only the public API. Its build
is committed to `src/cattle3d/web/static/`, so a farm computer needs no Node.
Thesis figures on the **Модель** page come from `reports/figures/thesis/`
(`--figures` to change; `--no-site` for the API only). To change the console:

```bash
cd web
npm ci
npm run dev       # http://localhost:5173, API proxied to a server on port 8000
npm test          # unit tests (vitest)
npm run build     # type check, then build into src/cattle3d/web/static/
```

### From Python

```python
from pathlib import Path
from cattle3d.modeling.weight_model import WeightModel
from cattle3d.pipeline import features_from_files
from cattle3d.types import View

model = WeightModel.load(Path("artifacts/weight_model.joblib"))
features = features_from_files({View.LEFT: Path("L.ply"), View.RIGHT: Path("R.ply"), View.TOP: Path("T.ply")})
print(model.predict_row(features))
```

## Layout

```
src/cattle3d/
  types.py                 value objects (views, records, prediction)
  io/ply.py                binary PCL PLY reader
  io/datasets.py           CowDatabase2 / CowDatabase loaders and joins
  io/alignment.py          monotone file-to-row alignment (join audit)
  audit.py                 CowDatabase join audit (heights only)
  geometry/segment.py      floor RANSAC, segmentation, body frame
  features/geometry_features.py   volumes, areas, heights
  pipeline.py              clouds -> feature row and feature table (shared by CLI, API, experiments)
  modeling/models.py       physics, robust linear, LightGBM, ensemble
  modeling/weight_model.py deployable artifact: interval, range check, herd calibration
  modeling/calibration.py  herd correction, its interval, drift check
  api/                     SQLite store, farm service, FastAPI app (docs/API.md)
  preview.py               what the cameras saw: depth thumbnails, body points, trunk slices
  geometry/rig.py          station calibration and merging the three views for display
  geometry/quality.py      per-scan recording check: floor noise and scattered missing pixels
  demo.py                  defence demo: held-out cows, demo model, seeded demo farms
  network.py               how a phone reaches the demo: LAN addresses, Cloudflare quick tunnel
  web/static/              built web console served at / (do not edit; built from web/)
  evaluation/              metrics and bootstrap, CV and transfer, study, report, sensor-error study
  figures/                 thesis schemes and figures (uk/en) drawn from the code itself
  cli.py                   thin command-line adapter
web/                       React + TypeScript web console (Vite): pages, API client, charts, 3-D view
scripts/run_demo.*         one-command demo start (Windows .bat, POSIX .sh)
Dockerfile                 the farm service as a container
tests/                     synthetic-cloud unit tests, no dataset needed
reports/                   generated results and figures, never edited by hand
docs/                      how the method works, thesis captions
```

## Evaluation rules

- The animal is the unit: no animal is in training and scoring at once, and
  bootstrap resampling draws animals.
- Hyperparameters are tuned inside each training fold (nested CV).
- MAE, RMSE, bias, MAPE, p95 and worst-case error are reported together;
  differences smaller than the bootstrap CI are not claimed.
- Reports are regenerated by `cattle3d evaluate`.

## Tests

```bash
python -m pytest -q
```
