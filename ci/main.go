// ci/main.go
package main

import (
	"context"
	"dagger/mlops-pipeline/internal/dagger"
)
// Full pipeline struct for running the tests, training phase and deployment, while exporting models, artifacts and mlflow-state
type MlopsPipeline struct{}

func (m *MlopsPipeline) BaseContainer(src *dagger.Directory) *dagger.Container {
	return dag.Container().
		From("python:3.13-slim").
		WithEnvVariable("GIT_PYTHON_REFRESH", "quiet").
		WithWorkdir("/app").
		// Copy requirements.txt first so pip install stays cached across git commits
		WithFile("/app/requirements.txt", src.File("requirements.txt")).
		WithExec([]string{"pip", "install", "--no-cache-dir", "-r", "requirements.txt", "pytest", "httpx"}).
		// Mount the repository source code. Keep .git included so DVC can verify
		// commit/workspace state, while excluding CI definitions and build outputs
		// to avoid unnecessary cache invalidation.
		WithDirectory("/app", src, dagger.ContainerWithDirectoryOpts{
			Exclude: []string{"ci", "dist"},
		}).
		// Ensure output directories exist before training or export scripts run
		WithExec([]string{"mkdir", "-p", "/app/models", "/app/artifacts"})
}
// Runs the tests from root/tests now defined in the BaseContainer and returns the output
func (m *MlopsPipeline) Test(ctx context.Context, src *dagger.Directory) (string, error) {
	return m.BaseContainer(src).
		WithExec([]string{"pytest", "-v", "tests/"}).
		Stdout(ctx)
}

// TrainAndExport restores DVC metadata, trains the CNN, promotes the winner in MLflow, and exports/returns (models/ + artifacts/ + mlflow-state/)
func (m *MlopsPipeline) TrainAndExport(ctx context.Context, src *dagger.Directory) *dagger.Directory {
	pipeline := m.BaseContainer(src).
		WithExec([]string{"dvc", "checkout"}).
		WithExec([]string{"python", "-m", "src.training.run_training"}).
		WithExec([]string{"python", "-m", "src.deployment.promote_and_export"})

	return dag.Directory().
		WithDirectory("models", pipeline.Directory("/app/models")).
		WithDirectory("artifacts", pipeline.Directory("/app/artifacts")).
		WithDirectory("mlflow-state", pipeline.Directory("/app/mlflow-state"))
}
