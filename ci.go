// ci/main.go
package main

import (
	"context"
	"dagger/mlops-pipeline/internal/dagger"
)

type MlopsPipeline struct{}

// BaseContainer builds a reproducible Python environment with dependencies installed
func (m *MlopsPipeline) BaseContainer(src *dagger.Directory) *dagger.Container {
	return dag.Container().
		From("python:3.11-slim").
		WithDirectory("/app", src, dagger.ContainerWithDirectoryOpts{
			Exclude: []string{".git", ".dvc/cache", "ci"},
		}).
		WithWorkdir("/app").
		WithExec([]string{"pip", "install", "--no-cache-dir", "-r", "requirements.txt", "pytest"})
}

// Test runs the pytest suite inside the container
func (m *MlopsPipeline) Test(ctx context.Context, src *dagger.Directory) (string, error) {
	return m.BaseContainer(src).
		WithExec([]string{"pytest", "tests/"}).
		Stdout(ctx)
}

// Train executes the training pipeline and exports the resulting models directory
func (m *MlopsPipeline) Train(ctx context.Context, src *dagger.Directory) *dagger.Directory {
	trained := m.BaseContainer(src).
		WithExec([]string{"python", "-m", "src.training.run_training"})

	return trained.Directory("/app/models")
}
