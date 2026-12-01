import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Query, Request, Response

from src.config.paths import drift_baseline_stats_path, inference_log_path
from src.deployment.drift import (
    DRIFT_DEFAULT_DAYS,
    detect_drift,
    load_baseline_stats,
    load_inference_logs,
)

MODEL_PATH = os.getenv("MODEL_PATH", "models/model")
PORT = int(os.getenv("PORT", "5001"))
UPSTREAM_HOST = os.getenv("UPSTREAM_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.getenv("UPSTREAM_PORT", "5002"))

scoring_proc: subprocess.Popen | None = None


def _start_scoring_server() -> subprocess.Popen:
    env = os.environ.copy()
    interpreter_bin = os.path.dirname(os.path.abspath(sys.executable))
    env["PATH"] = os.pathsep.join([interpreter_bin, env.get("PATH", "")])
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mlflow",
            "models",
            "serve",
            "-m",
            MODEL_PATH,
            "-p",
            str(UPSTREAM_PORT),
            "--workers",
            "1",
            "--host",
            UPSTREAM_HOST,
            "--no-conda",
        ],
        env=env,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global scoring_proc
    # Allow skipping subprocess launch during unit tests when SKIP_SCORING_SERVER=1
    if os.getenv("SKIP_SCORING_SERVER") != "1":
        scoring_proc = _start_scoring_server()
    yield
    if scoring_proc is not None and scoring_proc.poll() is None:
        scoring_proc.terminate()
        scoring_proc.wait(timeout=10)


app = FastAPI(lifespan=lifespan, docs_url=None, openapi_url=None, redoc_url=None)


def _upstream_health() -> int | None:
    try:
        with urllib.request.urlopen(
            f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}/health", timeout=1.0
        ) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


@app.get("/health")
def health():
    if scoring_proc is not None and scoring_proc.poll() is not None:
        return Response(
            content='{"status": "error"}', status_code=503, media_type="application/json"
        )
    if _upstream_health() == 200:
        return Response(content='{"status": "ok"}', media_type="application/json")
    return Response(
        content='{"status": "loading"}', status_code=503, media_type="application/json"
    )


@app.get("/version")
def version():
    version_file = Path(MODEL_PATH) / "version.json"
    if version_file.exists():
        return json.loads(version_file.read_text())
    return {"model_version": "unknown", "trained_at": None}


@app.post("/invocations")
@app.post("/infer")
async def invocations(request: Request):
    body = await request.body()
    req = urllib.request.Request(
        f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}/invocations",
        data=body,
        headers={"Content-Type": request.headers.get("content-type", "application/json")},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return Response(
                content=resp.read(),
                status_code=resp.status,
                media_type=resp.headers.get("content-type", "application/json"),
            )
    except urllib.error.HTTPError as e:
        return Response(
            content=e.read(),
            status_code=e.code,
            media_type=e.headers.get("content-type", "application/json"),
        )
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return Response(
            content=json.dumps({"status": "error", "detail": str(e)}),
            status_code=502,
            media_type="application/json",
        )


@app.get("/drift")
def drift(days: int = Query(default=DRIFT_DEFAULT_DAYS, ge=1)):
    logs = load_inference_logs(inference_log_path)
    baseline = load_baseline_stats(drift_baseline_stats_path)
    return detect_drift(logs, days=days, baseline_stats=baseline)


if __name__ == "__main__":
    uvicorn.run("src.deployment.serve:app", host="0.0.0.0", port=PORT)