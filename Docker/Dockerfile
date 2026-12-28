# Use slim Python 3.10 image matching .python-version
FROM python:3.10-slim

# Prevent .pyc files and flush stdout/stderr immediately for Render logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=10000

WORKDIR /app

# System runtime required by scikit-learn / xgboost / catboost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install production Python dependencies first for better Docker layer caching
COPY Docker/requirement_prod.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirement_prod.txt

# Copy application code, templates, static assets, and trained artifacts
COPY . .

# Render dynamically binds to $PORT (default 10000)
EXPOSE 10000

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 2 --timeout 120 app:app"]
