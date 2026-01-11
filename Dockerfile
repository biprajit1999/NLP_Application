# =========================
# Stage 1: Base Python image
# =========================
FROM python:3.10-slim

# Prevents Python from writing .pyc files and enables unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# System dependencies (git often needed by transformers to fetch models; 
# libgomp for some BLAS backends, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for better Docker caching)
COPY requirements.txt /app/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# =========================
# Stage 2: Application code
# =========================

# Copy the rest of the project:
# - app.py (or main .py)
# - models/ (bert_qa_model, bert_qa_tokenizer)
# - templates/ (with index.html)
# - static/ (CSS/JS/etc.)
COPY . /app

# Expose the Flask port (matching config.PORT = 2010)
EXPOSE 2010

# Environment variable so Flask binds correctly if you ever use flask run
ENV FLASK_APP=app.py \
    FLASK_RUN_HOST=0.0.0.0 \
    FLASK_RUN_PORT=2010

# By default run the app with Python (using the app.run() you already have)
# If you want, you can later switch to gunicorn for stricter production:
# CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:2010", "app:app"]
CMD ["python", "app.py"]
