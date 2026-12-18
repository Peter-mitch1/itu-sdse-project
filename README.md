## Vial Classification
This code trains, tests, serves, and deploys a model that classifies images of vials as either good or defective. See more about this project [here](https://github.com/lasselundstenjensen/itu-sdse-project).

## Endpoints
Our model is deployed at `https://mlops-itu-jtk.blackwater-3104733f.swedencentral.azurecontainerapps.io`

One can interact with it using these endpoints:

`[GET] /health` - returns `200 {"status": "ok"}` if the model is loaded

`[POST] /invocations` or `[POST] /infer` - predicts an image given a request body holding raw image data

`[GET] /drift` - returns information about model/data drift

`[GET] /version` - returns information about the model version

## Training the model locally
To train the model locally, follow these steps:
*  Clone the repository
* Install the latest version of Dagger
* run `dagger call -m ./ci train-and-export --src=. export --path=./models` in the root folder.
* Find the trained model in the `models` folder.


## FILE STRUCTURE
```
itu-sdse-project/
├── az_setup.md
├── ci                               # Contains the Dagger pipeline (main.go) as well as many other automatically generated files
│   ├── dagger.gen.go
│   ├── dagger.json
│   ├── go.mod
│   ├── go.sum
│   ├── internal
│   │   └── dagger
│   │       └── dagger.gen.go
│   ├── LICENSE
│   ├── main.go
│   └── README.md
├── data                            # Contains the dvc metadata for the image data
│   ├── images
│   │   └── metadata.csv.dvc
│   └── test
│       └── metadata.csv.dvc
├── docs
│   ├── diagrams.excalidraw
│   ├── pharmaceutical-vial-dataset.md
│   ├── project-architecture.png
│   ├── training-deploy.excalidraw
│   └── training-deploy.png
├── .github                         # Contains the github workflow
│   └── workflows
│       ├── ci-cd.yaml
│       └── drift-monitor.yaml
├── infra                           # Contains information about digitalocean and azure
│   ├── azure
│   │   ├── app.yaml
│   │   └── Dockerfile
│   └── digitalocean
│       └── app.yaml
├── Makefile
├── models
├── notebooks                       # Contains the unchanged notebooks
│   ├── 01_training.ipynb
│   ├── 02_deployment.ipynb
│   └── requirements.txt
├── pyproject.toml
├── README.md                       # You are currently reading me
├── references
├── reports
│   └── figures
├── requirements.txt
├── setup.cfg
├── src                             # Contains all the code to be run in the dagger workflow (except testing)
│   ├── config
│   │   ├── constants.py
│   │   ├── __init__.py
│   │   └── paths.py
│   ├── deployment
│   │   ├── drift.py
│   │   ├── __init__.py
│   │   ├── promote_and_export.py
│   │   └── serve.py
│   ├── README.md
│   ├── setup
│   │   ├── clean_artifacts.py
│   │   ├── __init__.py
│   │   ├── mlflow_setup.py
│   │   └── setup_files.py
│   └── training
│       ├── drift_baseline.py
│       ├── evaluate.py
│       ├── __init__.py
│       ├── load_dataset.py
│       ├── logging_wrapper.py
│       ├── model_training.py
│       ├── preprocessing.py
│       ├── read_data.py
│       ├── run_training.py
│       ├── training_helpers.py
│       └── tuning.py
└── tests                             # Contains the code for testing
    ├── __init__.py
    ├── test_api.py
    ├── test_data.py
    ├── test_drift.py
    └── test_promotion.py

```
## Notes on Modularity 3 vs 8
Peter Mitchell here. I changed Chrysovalantis's initial deployment configuration.
It is of note that in doing so I have touched our notebook files and changed a few fundamentals that in hindsight 
may have been better retained to keep continuity and integrity with the original file structure as well as project.

Here is the exact breakdown of what actually changed in the logic versus what was only reorganized:

1. Functional Code Changes (Behavior Changed)
    - Unified registration + promotion + export (src/deployment/promote_and_export.py):
        * The original src/Model_Registration/model_registration.py stopped at
        registering the latest run and transitioning it to Staging with alias "best".
        * The new promote_and_export.py adds Production F1-score comparison, promotes
        the winner to Production (with alias "Production"), downloads the
        model_pyfunc directory to models/model/, and writes models/model/version.json.
    - Proper container lifecycle management (src/deployment/serve.py):
        * The notebook launched uvicorn inside a background thread and relied on
        atexit to kill the MLflow scoring server subprocess.
        * serve.py replaces that with FastAPI's lifespan context manager so uvicorn
        manages the subprocess cleanly on startup and shutdown inside Docker/Azure.
        Testability hooks (src/deployment/serve.py):
        * Added environment-variable overrides (MODEL_PATH, PORT, UPSTREAM_HOST,
        UPSTREAM_PORT) and a SKIP_SCORING_SERVER=1 flag so pytest can test FastAPI
        routes without launching PyTorch/MLflow.
    - Hardcoded path fix (src/config/paths.py & src/config/constants.py):
        * Changed parents[1] to parents[2] in paths.py so artifact_dir and
        mlflow_state_dir resolve to the repository root instead of src/, and
        removed the stray os.makedirs("output", exist_ok=True) in constants.py.
        Safer defaults in src/deployment/drift.py:
        * Passed log_path and stats_path explicitly as function arguments with
        src.config.paths defaults rather than relying on notebook globals, making
        it easier to test with tmp_path.

2. Purely Structural Changes (Same Core Logic)
    - Drift math: The two-sample KS test logic (ks_2samp), 0.05 p-value threshold,
    0.1 mean-difference threshold, and 7-day time-window filter are unchanged
    from 02_deployment.ipynb.
    - API routes & proxy behavior: /health, /version, /invocations, /infer, and
    /drift return the same JSON shapes and status codes as the notebook.
    - MLflow serving command: Still spawns
    `python -m mlflow models serve -m models/model -p 5002 --workers 1 --host 127.0.0.1 --no-conda`

With these changes I was of the stance that someone entirely new to the project would have an easier time learning the deployment flow
by reading three python scripts instead of 8 where they may have to jump back and forth. Having spoken to Hjalte, Peter and Chrysovalantis
I now hold the view that potentially 8 maybe a better structure if the project were to grow.
