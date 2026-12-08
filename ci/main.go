// ci/main.go
package main

import (
	"context"
	"dagger/mlops-pipeline/internal/dagger"
)

type MlopsPipeline struct{}

func (m *MlopsPipeline) BaseContainer(src *dagger.Directory) *dagger.Container {
	return dag.Container().
		From("python:3.11-slim").
		WithDirectory("/app", src, dagger.ContainerWithDirectoryOpts{
			Exclude: []string{".git", ".dvc/cache", "ci"},
		}).
		WithWorkdir("/app").
		WithExec([]string{"pip", "install", "--no-cache-dir", "-r", "requirements.txt", "pytest"})
}

func (m *MlopsPipeline) Test(ctx context.Context, src *dagger.Directory) (string, error) {
	return m.BaseContainer(src).
		WithExec([]string{"pytest", "tests/"}).
		Stdout(ctx)
}

// TrainAndExport trains the CNN, promotes the winner in MLflow, and exports models/ + artifacts/database
func (m *MlopsPipeline) TrainAndExport(ctx context.Context, src *dagger.Directory) *dagger.Directory {
	pipeline := m.BaseContainer(src).
		WithExec([]string{"python", "-m", "src.training.run_training"}).
		WithExec([]string{"python", "-m", "src.deployment.promote_and_export"})

	return dag.Directory().
		WithDirectory("models", pipeline.Directory("/app/models")).
		WithDirectory("artifacts", pipeline.Directory("/app/artifacts")).
		WithDirectory("mlflow-state", pipeline.Directory("/app/mlruns"))
}
