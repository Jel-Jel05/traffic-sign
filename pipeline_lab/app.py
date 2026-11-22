"""Flask backend for the Traffic Sign Processing Laboratory.

Run from anywhere:

    python pipeline_lab/app.py
    python pipeline_lab/app.py --port 5050
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import traceback
import webbrowser
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import dataset  # noqa: E402
import engine  # noqa: E402

app = Flask(__name__, static_folder=str(LAB_DIR / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = engine.MAX_UPLOAD_BYTES + (2 * 1024 * 1024)
app.config["JSON_SORT_KEYS"] = False


def _error_response(message: str, status: int, **extra):
    payload = {"error": {"message": message, **extra}}
    return jsonify(payload), status


@app.errorhandler(413)
def too_large(_error):
    limit_mb = engine.MAX_UPLOAD_BYTES // (1024 * 1024)
    return _error_response(f"Upload is too large (limit {limit_mb} MB).", 413)


@app.errorhandler(engine.LabError)
def lab_error(error: engine.LabError):
    return (
        jsonify(
            {
                "error": {
                    "message": error.message,
                    "details": error.details,
                    "suggestion": error.suggestion,
                }
            }
        ),
        400,
    )


@app.errorhandler(dataset.DatasetError)
def dataset_error(error: dataset.DatasetError):
    return _error_response(error.message, 400, suggestion=error.suggestion)


@app.errorhandler(HTTPException)
def http_error(error: HTTPException):
    if request.path.startswith("/api/"):
        return _error_response(error.description or "Request failed.", error.code or 500)
    return error


@app.errorhandler(Exception)
def unexpected_error(error: Exception):
    traceback.print_exc()
    return _error_response(
        f"Unexpected server error: {type(error).__name__}: {error}", 500
    )


@app.get("/")
def index():
    return send_from_directory(str(LAB_DIR), "index.html")


@app.get("/favicon.ico")
def favicon():
    return send_from_directory(
        str(LAB_DIR / "static"), "favicon.svg", mimetype="image/svg+xml"
    )


@app.get("/api/catalog")
def catalog():
    return jsonify(engine.get_catalog())


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "outputs": str(engine.OUTPUTS_DIR)})


@app.get("/api/config")
def config():
    return jsonify(dataset.load_config())


@app.put("/api/config")
def update_config():
    payload = request.get_json(silent=True) or {}
    root_value = payload.get("root")
    root = dataset.resolve_root(str(root_value) if root_value else None)
    return jsonify(dataset.remember_root(root))


@app.get("/api/fs/dirs")
def fs_dirs():
    return jsonify(dataset.list_directories(request.args.get("path")))


@app.get("/api/dataset")
def dataset_index():
    index = dataset.index_dataset(request.args.get("root"))
    root = Path(index["root"])
    # The client builds URLs itself, but including one example keeps the API
    # discoverable from /api/health-style exploration.
    index["example_url"] = dataset.file_url(root, index["images"][0]["rel"]) if index["images"] else None
    return jsonify(index)


@app.get("/api/dataset/meta")
def dataset_meta():
    return jsonify(
        dataset.image_meta(request.args.get("root"), request.args.get("rel"))
    )


@app.get("/api/dataset/file")
def dataset_file():
    path = dataset.resolve_image(request.args.get("root"), request.args.get("rel"))
    mimetype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return send_file(path, mimetype=mimetype, conditional=True, max_age=3600)


@app.get("/api/dataset/thumb")
def dataset_thumb():
    size = request.args.get("size", "160")
    try:
        size_value = max(48, min(512, int(size)))
    except (TypeError, ValueError):
        size_value = 160
    path = dataset.thumbnail_path(
        request.args.get("root"), request.args.get("rel"), size_value
    )
    return send_file(
        path,
        mimetype="image/jpeg",
        conditional=True,
        max_age=604800,
    )


@app.post("/api/run-dataset")
def run_dataset():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise engine.LabError("The run request must be a JSON object.")
    root_value = payload.get("root")
    rel_value = payload.get("rel")
    pipeline = payload.get("pipeline", [])
    batch = payload.get("batch")
    if batch is not None and not isinstance(batch, dict):
        raise engine.LabError("Batch metadata must be an object.")
    if not isinstance(pipeline, list):
        raise engine.LabError("Pipeline must be a list of stages.")

    path = dataset.resolve_image(root_value, rel_value)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise engine.LabError(
            "The selected image could not be read.",
            details=str(exc),
            suggestion="Check that the file is readable and try another image.",
        ) from exc
    if len(data) > engine.MAX_UPLOAD_BYTES:
        raise engine.LabError(
            f"This image is larger than {engine.MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    class_id, class_name = dataset.classify_rel(str(rel_value))
    source_meta = {
        "root": str(dataset.resolve_root(root_value)),
        "rel": Path(str(rel_value)).as_posix(),
        "name": path.name,
        "class_id": class_id,
        "class_name": class_name,
    }
    manifest = engine.run_experiment(
        data,
        str(rel_value),
        pipeline,
        source_meta=source_meta,
        batch=batch,
    )
    return jsonify({"experiment": manifest})


@app.post("/api/run")
def run():
    upload = request.files.get("image")
    if upload is None:
        raise engine.LabError(
            "No image was uploaded.",
            suggestion="Choose a PNG, JPG, or JPEG file first.",
        )
    raw_pipeline = request.form.get("pipeline", "[]")
    try:
        pipeline = json.loads(raw_pipeline)
    except json.JSONDecodeError as exc:
        raise engine.LabError(
            "The pipeline description is not valid JSON.",
            details=str(exc),
        ) from exc

    data = upload.read()
    manifest = engine.run_experiment(data, upload.filename or "", pipeline)
    return jsonify({"experiment": manifest})


@app.get("/api/experiments")
def experiments():
    return jsonify({"experiments": engine.list_experiments()})


@app.get("/api/experiments/<exp_id>")
def experiment(exp_id: str):
    return jsonify({"experiment": engine.get_experiment(exp_id)})


@app.delete("/api/experiments/<exp_id>")
def delete_experiment(exp_id: str):
    engine.delete_experiment(exp_id)
    return jsonify({"deleted": exp_id})


@app.delete("/api/experiments")
def delete_experiments():
    removed = engine.clear_experiments()
    return jsonify({"removed": removed})


@app.get("/outputs/<exp_id>/<path:filename>")
def output_file(exp_id: str, filename: str):
    if not engine.is_valid_experiment_id(exp_id):
        abort(404)
    directory = engine.OUTPUTS_DIR / exp_id
    if not directory.is_dir():
        abort(404)
    return send_from_directory(str(directory), filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="Traffic Sign Processing Laboratory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the interface in the default browser after starting.",
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/"
    print("=" * 68)
    print(" Traffic Sign Processing Laboratory")
    print(f" Interface: {url}")
    print(f" Outputs:   {engine.OUTPUTS_DIR}")
    print(" Press Ctrl+C to stop.")
    print("=" * 68)
    if args.open:
        webbrowser.open(url)
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
        use_reloader=False,
        threaded=True,
    )


if __name__ == "__main__":
    main()
