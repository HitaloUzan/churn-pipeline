# --- builder: install deps into a venv so the final stage stays slim ---
FROM python:3.14-slim AS builder

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- final: runtime image, no compilers/build tools ---
FROM python:3.13-slim

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY src/ src/
COPY models/model.joblib models/model.joblib
COPY models/metrics.json models/metrics.json
COPY models/calibrator.joblib models/calibrator.joblib
COPY models/retention_policy.json models/retention_policy.json

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
ENV PYTHONPATH=/app/src

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
