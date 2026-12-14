"""Command-line interface: a thin adapter over the library.

Owns: argument parsing, paths and printing. No business logic lives here.

    cattle3d extract     --cowdb2 PATH --cowdb1 PATH          -> data/features.csv
    cattle3d audit-join  --cowdb1 PATH                         -> resources join + reports/cowdb1_join_audit.md
    cattle3d evaluate                                          -> reports/results.md, figures, OOF CSV
    cattle3d train                                             -> artifacts/weight_model.joblib
    cattle3d calibrate   --herd NAME --reference ref.csv       -> stores a herd correction in the model
    cattle3d predict     --left L.ply --right R.ply --top T.ply [--herd NAME]  -> JSON
    cattle3d figures     [--cowdb2 PATH --cowdb1 PATH]               -> reports/figures/thesis/{uk,en}/
    cattle3d serve       [--db data/farm.sqlite3 --port 8000]        -> REST API + web console at / (needs the [api] extra)
    cattle3d demo        --cowdb2 PATH [--cowdb1 PATH]               -> web console for a computer and a phone
    cattle3d sensor      --cowdb2 PATH --cowdb1 PATH                 -> reports/sensor_limits.md, figures (tolerated depth error)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

DEFAULT_FEATURES = Path("data/features.csv")
DEFAULT_MODEL = Path("artifacts/weight_model.joblib")
REPORTS = Path("reports")
LOCAL_HOSTS = ("127.0.0.1", "localhost")


def _load_features(path: Path) -> pd.DataFrame:
    from cattle3d.pipeline import read_feature_table

    if not path.is_file():
        sys.exit(f"{path} not found; run `cattle3d extract` first")
    table = read_feature_table(path)
    failed = table[table["error"].notna()]
    if len(failed):
        print(f"excluding {len(failed)} animal(s) whose views could not be segmented:")
        for _, row in failed.iterrows():
            print(f"  {row['herd']}/{row['animal_id']}: {row['error']}")
    return table[table["error"].isna()].reset_index(drop=True)


def _load_herds(args: argparse.Namespace, join: str = "audited") -> list:
    """The public herds named by ``--cowdb2`` / ``--cowdb1``, at least one."""
    from cattle3d.io.datasets import load_cowdatabase, load_cowdatabase2

    herds = []
    if args.cowdb2:
        herds.append(load_cowdatabase2(Path(args.cowdb2)))
    if args.cowdb1:
        herds.append(load_cowdatabase(Path(args.cowdb1), join=join))  # type: ignore[arg-type]
    if not herds:
        sys.exit("give --cowdb2 and/or --cowdb1")
    return herds


def _optional_path(value: str | None) -> Path | None:
    return Path(value) if value else None


def _views(left: object, right: object, top: object, base: Path = Path()) -> dict:
    from cattle3d.types import View

    return {View.LEFT: base / str(left), View.RIGHT: base / str(right), View.TOP: base / str(top)}


def cmd_extract(args: argparse.Namespace) -> None:
    from cattle3d.pipeline import extract_herd

    tables = []
    for herd in _load_herds(args, join=args.join):
        for skipped in herd.skipped:
            print(f"skip {herd.herd}/{skipped.animal_id}: {skipped.reason}")
        table = extract_herd(herd.animals, workers=args.workers, use_station=not args.head_from_shape)
        print(f"{herd.herd}: {len(table)} animals, {int((table['error'] != '').sum())} failed")
        tables.append(table)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(out, index=False)
    print(f"wrote {out}")


def cmd_audit_join(args: argparse.Namespace) -> None:
    from importlib import resources

    from cattle3d.audit import audit_join
    from cattle3d.evaluation.report import audit_markdown
    from cattle3d.io.datasets import load_cowdatabase
    from cattle3d.pipeline import extract_herd

    herd = load_cowdatabase(Path(args.cowdb1), join="published")
    table = extract_herd(herd.animals, workers=args.workers)
    audit = audit_join(table[table["error"] == ""])
    control = None
    if args.cowdb2:
        from cattle3d.io.datasets import load_cowdatabase2

        table_a = extract_herd(load_cowdatabase2(Path(args.cowdb2)).animals, workers=args.workers)
        table_a = table_a[table_a["error"] == ""].copy()
        control = audit_join(table_a)
    join_path = Path(str(resources.files("cattle3d.resources").joinpath("cowdb1_audited_join.csv")))
    audit.mapping.to_csv(join_path, index=False)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "cowdb1_join_audit.md").write_text(audit_markdown(audit, control) + "\n")
    print(f"wrote {join_path} and {REPORTS / 'cowdb1_join_audit.md'}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from cattle3d.evaluation.report import (
        results_markdown,
        write_figures,
        write_oof_csv,
        write_splits_csv,
    )
    from cattle3d.evaluation.study import run_study

    table = _load_features(Path(args.features))
    seeds = tuple(range(args.seeds))
    result = run_study(table, seeds=seeds)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "results.md").write_text(results_markdown(result) + "\n")
    write_oof_csv(result, REPORTS / "oof_predictions.csv")
    write_splits_csv(table, seeds, REPORTS / "splits.csv")
    figures = write_figures(result, REPORTS / "figures")
    print(f"wrote {REPORTS / 'results.md'}, {REPORTS / 'oof_predictions.csv'}, {REPORTS / 'splits.csv'}")
    for path in figures:
        print(f"wrote {path}")


def cmd_train(args: argparse.Namespace) -> None:
    from cattle3d.modeling.weight_model import WeightModel

    table = _load_features(Path(args.features))
    if args.herds:
        table = table[table["herd"].isin(args.herds)].reset_index(drop=True)
    model = WeightModel.fit(table)
    model.save(Path(args.out))
    print(json.dumps(model.card(), indent=2, ensure_ascii=False))
    print(f"saved {args.out}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    from cattle3d.modeling.weight_model import WeightModel
    from cattle3d.pipeline import features_from_files

    reference = pd.read_csv(args.reference)
    required = {"left", "right", "top", "weight_kg"}
    if not required <= set(reference.columns):
        sys.exit(f"{args.reference} needs columns {sorted(required)} (optional: animal_id)")
    base = Path(args.reference).parent
    rows = []
    for _, r in reference.iterrows():
        rows.append({**features_from_files(_views(r["left"], r["right"], r["top"], base)),
                     "weight_kg": float(r["weight_kg"])}
                    | ({"animal_id": str(r["animal_id"])} if "animal_id" in reference.columns else {}))
    model = WeightModel.load(Path(args.model))
    try:
        c = model.calibrate_herd(args.herd, pd.DataFrame(rows))
    except ValueError as exc:
        sys.exit(f"calibration refused: {exc}")
    model.save(Path(args.model))
    print(f"herd {args.herd!r}: weight = {c.slope:.3f} × model + {c.intercept_kg:+.1f} kg ({c.n_reference} reference animals)")
    print(c.interval_note or f"{round((1 - c.alpha) * 100)} % interval: ±{c.half_width_kg:.1f} kg")
    print(json.dumps(c.to_dict(), indent=2))


def cmd_predict(args: argparse.Namespace) -> None:
    from cattle3d.modeling.weight_model import WeightModel
    from cattle3d.pipeline import features_from_files

    model = WeightModel.load(Path(args.model))
    features = features_from_files(_views(args.left, args.right, args.top))
    prediction = model.predict_row(features, herd=args.herd)
    print(json.dumps(asdict(prediction), indent=2))


def cmd_figures(args: argparse.Namespace) -> None:
    from cattle3d.figures.thesis import write_thesis_figures

    table = _load_features(Path(args.features)) if Path(args.features).is_file() else None
    study = None
    if table is not None and not args.no_results:
        from cattle3d.evaluation.study import run_study

        study = run_study(table, seeds=tuple(range(args.seeds)), deployed=False)
    half_width = None
    if Path(args.model).is_file():
        from cattle3d.modeling.weight_model import WeightModel

        half_width = WeightModel.load(Path(args.model)).interval_half_width_kg
    paths = write_thesis_figures(
        Path(args.out), tuple(args.lang), table,
        _optional_path(args.cowdb2), _optional_path(args.cowdb1), study, half_width,
    )
    for path in paths:
        print(f"wrote {path}")


def cmd_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn

        from cattle3d.api.app import app_from_files
    except ImportError:
        sys.exit('the API needs its extra: pip install -e ".[api]"')
    api_key = os.environ.get("CATTLE3D_API_KEY")
    if not api_key and args.host not in LOCAL_HOSTS:
        sys.exit("set CATTLE3D_API_KEY before serving beyond localhost")
    app = app_from_files(Path(args.model), Path(args.db), api_key, Path(args.figures), site=not args.no_site)
    uvicorn.run(app, host=args.host, port=args.port)


def cmd_demo(args: argparse.Namespace) -> None:
    try:
        import uvicorn

        from cattle3d.api.app import create_app
        from cattle3d.demo import prepare
        from cattle3d.network import lan_addresses, start_tunnel
        from cattle3d.web import SITE_DIR
    except ImportError:
        sys.exit('the demo needs the API extra: pip install -e ".[api,demo]"')
    import secrets
    import webbrowser

    key = os.environ.get("CATTLE3D_API_KEY") or secrets.token_urlsafe(9)
    # The computer opens the overview with the "open on a phone" window up front.
    local_url = f"http://localhost:{args.port}/?phone=1#key={key}"
    phone_urls: list[tuple[str, str]] = []  # (route, url), best first; the QR code encodes the first
    if args.public_url:  # a cloud deployment: phones open the server's public address
        phone_urls.append(("internet", args.public_url.rstrip("/")))
    elif args.tunnel:
        print("opening an internet address through a Cloudflare quick tunnel…", flush=True)
        tunnel = start_tunnel(args.port, Path(args.model).parent / "bin")
        if tunnel is None:
            print("  no tunnel (cloudflared missing or no answer): phones need the same Wi-Fi as this computer")
        else:
            phone_urls.append(("internet", tunnel[0]))
    if args.host not in LOCAL_HOSTS and not args.public_url:  # a cloud server has no Wi-Fi route
        phone_urls += [("lan", f"http://{a}:{args.port}") for a in lan_addresses()]
    phone_urls = [(route, f"{base}/weigh#key={key}") for route, base in phone_urls]
    service, demo = prepare(
        Path(args.features), Path(args.model), Path(args.db),
        _optional_path(args.cowdb2), _optional_path(args.cowdb1), phone_urls,
    )
    app = create_app(service, key, SITE_DIR, Path(args.figures), demo=demo)
    print(f"\n  demo animals: {len(demo.samples)} (not seen by the demo model)")
    print(f"  computer: {local_url}")
    print(f"  access key: {key}")
    routes = {"internet": "phone, any network", "lan": "phone, same Wi-Fi"}
    for i, (route, url) in enumerate(phone_urls):
        print(f"  {routes[route]}: {url}" + ("   <- QR code" if i == 0 else ""))
    if phone_urls:
        print("  The QR codes for every address are also in the browser window (button «Телефон»).")
        try:
            import qrcode

            qr = qrcode.QRCode(border=2)
            qr.add_data(phone_urls[0][1])
            qr.print_ascii(invert=True)
        except Exception:  # optional: no package or a console without block characters
            pass
        if phone_urls[0][0] == "lan":
            print("  If the phone does not open it: Windows Firewall must let Python accept connections")
            print("  (scripts\\run_demo.bat sets this up), the phone must be on the same Wi-Fi, and guest or")
            print("  university Wi-Fi often isolates devices. Then start with --tunnel or use the phone's hotspot.")
    print("  stop: Ctrl+C\n", flush=True)
    if not args.no_browser:
        webbrowser.open(local_url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def cmd_sensor(args: argparse.Namespace) -> None:
    from sklearn.dummy import DummyRegressor

    from cattle3d.evaluation import sensor
    from cattle3d.figures.draw import Lang
    from cattle3d.figures.sensor import sensor_tolerance
    from cattle3d.modeling.models import VOLUME_FEATURES, deployable_model
    from cattle3d.pipeline import read_feature_table

    herds = _load_herds(args)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    clean = sensor.Perturbation("noise", 0.0)
    levels = [clean, *sensor.default_perturbations()]
    results = []
    for herd in herds:
        tables = {}
        for p in levels:
            path = cache / sensor.cache_name(herd.herd, p)
            if not path.is_file():  # each level re-segments every animal; cached because it is slow
                sensor.extract_degraded(herd.animals, p, workers=args.workers).to_csv(path, index=False)
                print(f"{herd.herd}: extracted {p.label}")
            tables[p] = read_feature_table(path)
        results += sensor.score_herd(
            herd.herd, tables[clean], tables, VOLUME_FEATURES, deployable_model,
            lambda s: DummyRegressor(), seeds=tuple(range(args.seeds)),
        )
    floor_path = cache / "floor_noise.csv"
    if not floor_path.is_file():
        pd.concat([sensor.floor_noise_frame(h.animals) for h in herds]).to_csv(floor_path, index=False)
    floor = pd.read_csv(floor_path)
    quality_path = cache / "quality_check.csv"
    if not quality_path.is_file():
        pd.concat([sensor.quality_check_frame(h.animals, args.workers) for h in herds]).to_csv(quality_path, index=False)
    quality = pd.read_csv(quality_path, dtype={"animal_id": str})
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "sensor_limits.md").write_text(sensor.sensor_markdown(results, floor, quality))
    frame = sensor.results_frame(results)
    frame.to_csv(REPORTS / "sensor_limits.csv", index=False)
    print(f"wrote {REPORTS / 'sensor_limits.md'}")
    for code in args.lang:
        path = sensor_tolerance(frame, floor, Path(args.figures) / code / "16_sensor_tolerance.png", Lang(code))
        print(f"wrote {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cattle3d", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract", help="segment clouds and compute features for the public herds")
    p.add_argument("--cowdb2", help="path to a CowDatabase2 checkout (herd A)")
    p.add_argument("--cowdb1", help="path to a CowDatabase checkout (herd B)")
    p.add_argument("--join", choices=["audited", "published"], default="audited")
    p.add_argument("--out", default=str(DEFAULT_FEATURES))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--head-from-shape", action="store_true",
                   help="ignore the stations' head direction and guess each head end from shape (old behaviour)")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("audit-join", help="re-derive the CowDatabase file-to-row join")
    p.add_argument("--cowdb1", required=True)
    p.add_argument("--cowdb2", help="also run the control on CowDatabase2")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_audit_join)

    p = sub.add_parser("evaluate", help="run the study and write reports/")
    p.add_argument("--features", default=str(DEFAULT_FEATURES))
    p.add_argument("--seeds", type=int, default=5)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("train", help="fit and save the deployable model")
    p.add_argument("--features", default=str(DEFAULT_FEATURES))
    p.add_argument("--herds", nargs="*", help="limit training to these herds (default: all)")
    p.add_argument("--out", default=str(DEFAULT_MODEL))
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("calibrate", help="fit a herd correction from reference weighings")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--herd", required=True, help="name to store the correction under")
    p.add_argument(
        "--reference", required=True,
        help="CSV with columns left,right,top (PLY paths, relative to the CSV) and weight_kg",
    )
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("predict", help="predict one animal from its three PLY clouds")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.add_argument("--top", required=True)
    p.add_argument("--herd", help="apply this herd's stored calibration (slope, intercept and interval)")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("figures", help="thesis schemes and figures, Ukrainian and English")
    p.add_argument("--features", default=str(DEFAULT_FEATURES))
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="its interval width goes on the decision scheme")
    p.add_argument("--cowdb2", help="CowDatabase2 checkout: stage figures on a real cow")
    p.add_argument("--cowdb1", help="CowDatabase checkout: the join-audit figure")
    p.add_argument("--lang", nargs="+", choices=["uk", "en"], default=["uk", "en"])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--no-results", action="store_true", help="skip the study-result figures (no 30 s study run)")
    p.add_argument("--out", default=str(REPORTS / "figures" / "thesis"))
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("serve", help="run the REST API (API key from CATTLE3D_API_KEY)")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--db", default="data/farm.sqlite3", help="SQLite file for herds, scans and calibrations")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--figures", default=str(REPORTS / "figures" / "thesis"), help="thesis figures shown in the web console")
    p.add_argument("--no-site", action="store_true", help="serve the API only, without the web console at /")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("sensor", help="how much depth-sensor error the model tolerates")
    p.add_argument("--cowdb2", help="path to a CowDatabase2 checkout (herd A)")
    p.add_argument("--cowdb1", help="path to a CowDatabase checkout (herd B)")
    p.add_argument("--cache", default="data/sensor", help="degraded feature tables, reused between runs")
    p.add_argument("--figures", default="reports/figures/thesis")
    p.add_argument("--lang", nargs="+", default=["uk", "en"], choices=["uk", "en"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_sensor)

    p = sub.add_parser("demo", help="farm demo for a computer and a phone on the public herds")
    p.add_argument("--cowdb2", help="CowDatabase2 folder: Black Angus demo farm")
    p.add_argument("--cowdb1", help="CowDatabase folder: Hereford demo farm")
    p.add_argument("--features", default=str(DEFAULT_FEATURES))
    p.add_argument("--model", default="artifacts/demo_model.joblib", help="cached demo model (retrained when missing)")
    p.add_argument("--db", default="data/demo.sqlite3")
    p.add_argument("--host", default="0.0.0.0", help="0.0.0.0 lets a phone on the same network connect")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--figures", default=str(REPORTS / "figures" / "thesis"))
    p.add_argument("--public-url", help="address phones should open, e.g. https://cattle.example.org (cloud deployment)")
    p.add_argument("--tunnel", action="store_true",
                   help="also publish the demo at a temporary https address via a Cloudflare quick tunnel, for phones on "
                        "any network (downloads cloudflared once if it is not installed)")
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
