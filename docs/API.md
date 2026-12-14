# Weight API

A REST service around the same library call the study uses
(`features_from_clouds` → `WeightModel.predict`), so the API computes features
exactly as training did. The React web console at `/` (source in `web/`) is
a client of this API and uses nothing else.

```bash
pip install -e ".[api]"
cattle3d serve                                   # http://127.0.0.1:8000, docs at /docs
CATTLE3D_API_KEY=... cattle3d serve --host 0.0.0.0 --db /srv/farm.sqlite3
```

The web console is served at `/` and the thesis figures at
`/figures/{uk,en}/` (both public; `--no-site` turns the console off). Page
addresses such as `/herd` or `/animals/UA-0427` return the console's
`index.html`, unknown `/v1` paths and missing files stay 404. The console
calls this API and asks for the key when one is set.

Serving beyond localhost requires `CATTLE3D_API_KEY`. Every `/v1` route then
needs the `X-API-Key` header. Herds, scans, weighings and calibrations are
kept in one SQLite file. The model artifact is never modified by the API.

## How a farm uses it

1. **Create the herd**: `POST /v1/herds {"name": "North barn"}`.
2. **Collect reference weighings**: scan about 20 animals and send
   `scale_weight_kg` with each scan, or attach the weight later with
   `PUT /v1/scans/{id}/weighing`. Until the herd is calibrated, every weight
   is returned with status `flagged` and the reason "herd not calibrated":
   the study found that a model moved to a new herd is off by a shift of
   30–107 kg.
3. **Calibrate**: `POST /v1/herds/{id}/calibration` fits
   `weight = slope × model + intercept` on the latest weighed scan of each
   animal. With fewer than 5 animals only the intercept is fitted (from 5, the
   slope too when it predicts the reference animals better, each left out in
   turn), and the minimum is 3. In the study, 20 animals brought the error back to within
   1 MAPE point of a herd-specific model in 90–96 % of random reference sets.
4. **Scan daily**: `POST /v1/herds/{id}/scans` (multipart: `animal_tag`,
   `left`, `right`, `top` PLY files). It takes about 1.2 s per animal on one
   CPU core.
5. **Spot-check**: put a few animals on the scale now and then and attach
   their weights. `GET /v1/herds/{id}` reports drift once 5 spot weighings
   exist. Drift is declared when the recent mean residual is at least 10 kg
   and its 95 % CI excludes zero; then recalibrate. The 10 kg threshold is an
   engineering default, not a validated limit.

## What a scan returns

| field | meaning |
|---|---|
| `status` | `trusted`: use the weight. `flagged`: a weight is returned, but `reasons` says why it is outside the validated range (herd not calibrated, body volume outside the training range, too few points in a view, a camera noisier or losing more pixels than the training cameras, the three views may not show the same animal). `refused`: no weight; rescan (no animal or floor in a view, or the three views contradict each other). |
| `weight_kg`, `lower_kg`, `upper_kg` | herd-corrected weight and its 90 % interval; the bounds are `null` when the herd's calibration has too few reference animals for an interval (fewer than 9 at 90 %) |
| `interval_status` | `ok` (bounds are a 90 % interval), `unavailable` (a weight without an interval; `reasons` says why), `none` (refused, no weight) |
| `raw_weight_kg` | model output before the herd correction (kept so the herd can be recalibrated without re-processing clouds) |
| `calibration_id` | which herd correction was applied |

The interval after calibration comes from leave-one-out residuals of the
correction on the reference animals (split conformal); every LOO refit uses
the same rule as the full fit. The rule: intercept only below 5 animals; from
5 on, slope and intercept when they predict the reference animals better than
the intercept alone, each animal left out in turn, and the reference
predictions span at least 10 kg (`reports/experiments/calibration_rule`). It is
never narrower than the model's own interval. A split-conformal 90 % interval
needs at least 9 residuals: with 3–8 reference animals the weight is still
corrected but the calibration has no interval (`interval_half_width_kg: null`,
`interval_status: insufficient_reference`) and scans are flagged. With 20
reference animals expect about ±49–53 kg at 90–95 % coverage on the public
herds (H4, deployed procedure, in `reports/results.md`).

A calibration also stores its level, rule (`method`), interval method, the
range of the reference animals' model outputs and the `model_id` of the model
it was fitted for. A calibration made for another model is not applied: the
scan is flagged with "recalibrate". Databases from the previous version are
migrated on start-up (schema version 2): their widths for fewer than 9
animals are dropped, the rest are kept and labelled `legacy-loo`.

Refused scans are stored as well, so a station's refusal rate can be watched
(`scans_by_status` in the herd status). Each scan also keeps its feature row
for later retraining, and what the cameras saw (see `preview` below), so the
history can show an earlier weighing's 3-D model from the points uploaded then.

## Endpoints

| method | path | purpose |
|---|---|---|
| GET | `/health` | liveness, no key |
| GET | `/v1/model` | training herds, weight range, interval, CV metrics |
| POST / GET | `/v1/herds` | create / list herds |
| GET | `/v1/herds/{id}` | calibration, reference count, scans by status, drift |
| POST | `/v1/herds/{id}/calibration` | fit a new herd correction |
| POST | `/v1/herds/{id}/scans` | weigh one animal from three clouds (`preview=true` adds what the cameras saw) |
| GET | `/v1/herds/{id}/scans?limit=50` | the herd's recent scans, newest first |
| GET | `/v1/scans/{id}` | one scan |
| GET | `/v1/scans/{id}/preview` | what the cameras saw at that scan, as kept when it was made (404 when none was kept) |
| PUT | `/v1/scans/{id}/weighing` | attach a scale reading |
| GET | `/v1/herds/{id}/animals/{tag}/scans` | an animal's weight history |

Example:

```bash
curl -H "X-API-Key: $KEY" -F animal_tag=UA-0042 \
     -F left=@left.ply -F right=@right.ply -F top=@top.ply \
     http://localhost:8000/v1/herds/1/scans
```

```json
{"id": 31, "status": "trusted", "reasons": [], "weight_kg": 618.4,
 "lower_kg": 558.5, "upper_kg": 678.3, "raw_weight_kg": 612.3,
 "calibration_id": 1, "animal_tag": "UA-0042", "scale_weight_kg": null, ...}
```

With the form field `preview=true` the response also carries `preview`
(null when no animal was found in a view): a depth thumbnail per view with the
animal found in it, the body points (`points_mm`, base64 int16 millimetres, x
along the body, y lateral, z height) with the camera of each point
(`point_view`, base64 uint8 indexing `view_order`), the 64 trunk
cross-sections that are integrated into the volume, the main body measures,
and processing times. The farm web app draws its 3-D view from this; it adds
about 280 KB. A scan refused because its views contradict each other has a
preview too: it shows why.

The server keeps the preview of every scan whose views were segmented, whether
or not the request asked for it, and `GET /v1/scans/{id}/preview` returns it
later without the processing times: the same points, not a rebuilt model. It
is stored zlib-compressed (about 170 KB) for an animal's latest 20 scans; a
new scan drops the preview of the 21st newest, so a herd of 300 needs about
1 GB. Scans imported from features, refused for lack of an animal, or made
before previews were kept have none (404).

The three views are merged into one animal (`views_merged: true`) when the
station calibration is known: the form field `rig`, JSON
`{"left": [[R row], [R row], [R row], [t]], "right": ...}` mapping each side
camera into the top camera frame in metres, or else the calibration the server
holds for the herd. A small translation-only alignment on the overlapping
upper flanks absorbs cameras that moved a few centimetres. Without a
calibration only the top view is shown. The weight never depends on it: every
feature is computed inside one view.

### Slot check

The public datasets name the three views of a capture alike (`cloud.ply` in
CowDatabase2, `22.ply` in CowDatabase) and every frame has the same size, so a
cloud chosen one at a time easily lands in the wrong slot. Such an upload is
answered with 422 and nothing is stored, since the scan itself may be fine:

| detail | when |
|---|---|
| "the left and right clouds are the same file: ..." (any two slots) | two slots hold identical clouds |
| "the cloud in the top slot was taken by a side camera; the top camera's cloud is in the right slot" | the floor lies below the camera instead of across its view (the plane across the optical axis holds less than twice the points of the plane below; at least 4.4 times in every top cloud of both public herds, at most 0.9 times in every side cloud) |
| "the left and right clouds are in each other's slots: ..." | with a station calibration, the views fail the same-animal check below but pass it with left and right swapped |

Every other order of one capture's clouds moves the top cloud out of its slot.
Left and right swapped without a station calibration are not detectable and do
no harm: the weight uses only the mean and maximum of the side features. On the
196 captures of the public herds with the station calibration, the slot check
names 196 of 196 duplicated files and top/side mix-ups and 181 of 196 left/right
swaps (in 7 the swapped views still line up, with the same weight; in 7 the
right order fails the same-animal check too; one capture cannot be segmented).
It never fires on a correct upload of these captures, whose results are
unchanged; it adds about 70 ms per scan.

### Same-animal check

With a station calibration the service also checks that the three clouds show
one animal; mixing up files from different animals or slots is the most likely
operator error, and without this check it still produced a confident weight.
After merging, it measures the share of each side view's body (points above
0.5 m) that falls inside the top view's footprint, the median height gap
between each side view's and the top view's back line, and how far the
alignment had to shift a side view.

| result | when | thresholds |
|---|---|---|
| `flagged`, reason "the three views do not seem to show the same animal" | any check outside what genuine scans show | footprint share < 0.70, back gap > 0.15 m, or shift > 0.18 m |
| `refused`, "rescan: the three views contradict each other" | far beyond any genuine scan | footprint share < 0.40 or back gap > 0.25 m |

On the 195 animals of the two public herds (station calibration as the demo
uses it), 2.6 % of genuine scans are flagged, while 72 % of scans with one view
taken from another animal of the same herd and 81 % of scans with three
different animals are caught (flagged or refused). These rates are in-sample
and therefore optimistic; animals of similar size and build can pass. Without a
station calibration (a new farm in the demo) there is no check. The preview
reports the numbers as `view_agreement`
(`same_animal`, `footprint_share`, `back_gap_m`, `shift_m`).

### Recording check

Every scan (with or without a station calibration) also checks that each
camera records as well as the cameras the model was trained on. On the floor
pixels it measures the depth noise (second differences of adjacent pixels, as
a share of the distance), and over the whole frame the edge density (pairs of
neighbouring pixels where one has depth and the other not, per valid pixel;
scattered single missing pixels raise it). A view above 0.75 % noise or 0.85
edge density flags the weight ("depth noise in left view 1.2 % of range ...",
"many scattered missing pixels in top view ..."). With `preview=true` the
values are in `preview.recording_quality`.

The limits come from `cattle3d sensor` ([`reports/sensor_limits.md`](../reports/sensor_limits.md)):
the recordings of both public herds show at most 0.33 % noise and 0.74 edge
density in any view; the model tolerates added random depth noise of 0.5 % of
the distance but not 1 %, and 10 % lost pixels but not 20 %. No recorded scan is
flagged; every scan with 1 % noise or 20 % lost pixels is. The thresholds were
chosen on the same 195 animals, from one camera model in one barn.

`cattle3d demo` adds three read-only routes for the defence demo:
`GET /v1/demo` (demo farms and the held-out sample cows),
`GET /v1/demo/samples/{id}/{left|right|top}.ply` (their clouds) and
`GET /v1/demo/qr.svg` (the phone address as a QR code).

Errors: 401 wrong key, 404 unknown herd or scan, 409 duplicate herd name,
413 file over 16 MB, 422 invalid request (not a dense 512×424 PLY, clouds in
the wrong slots, a scale weight outside 20–2000 kg, too few weighings to
calibrate).

## Code

| module | owns |
|---|---|
| `cattle3d/modeling/calibration.py` | the herd correction, its interval, the drift check (pure functions) |
| `cattle3d/api/store.py` | SQLite schema and queries |
| `cattle3d/api/service.py` | scan → decision, reference selection, herd status; no HTTP |
| `cattle3d/api/app.py` | FastAPI routes and schemas only |
