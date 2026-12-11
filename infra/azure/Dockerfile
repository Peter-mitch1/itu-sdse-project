FROM python:3.11-slim

WORKDIR /app

# Install Python runtime dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, exported MLflow model directory, and drift baseline
COPY src/ ./src/
COPY models/ ./models/
COPY artifacts/drift_baseline_stats.json ./artifacts/drift_baseline_stats.json

# Azure Container Apps ingress targets port 5001 (infra/azure/app.yaml)
EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5001/health')" || exit 1

CMD ["uvicorn", "src.deployment.serve:app", "--host", "0.0.0.0", "--port", "5001"]