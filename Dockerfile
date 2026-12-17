# Serving image: CloudIDS-Fusion API + trained model in models/. Train first (dvc repro).
# Pure NumPy inference (no PyTorch or scikit-learn) so image and RAM fit Render's free 512 MB tier.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/__init__.py src/features.py src/predictor.py src/
COPY app/ app/
COPY models/ models/

# Render sets $PORT (default 10000); locally it falls back to 7860.
RUN useradd -m -u 1000 user && mkdir -p logs && chown -R user /app
USER user
EXPOSE 7860
HEALTHCHECK CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\",\"7860\")}/health')"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
