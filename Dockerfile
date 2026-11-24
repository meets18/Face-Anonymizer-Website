# Base image
FROM python:3.10-slim

# Environment
ENV PYTHONUNBUFFERED=1

# Working directory
WORKDIR /app

# System dependencies (CRITICAL for OpenCV & FFmpeg video encoding)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (cache optimization)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy entire project
COPY . .

# Create runtime directories inside container
RUN mkdir -p runtime/uploads runtime/outputs runtime/thumbnails runtime/jobs

# Expose port
EXPOSE 5000

# Run using gunicorn single-worker multi-threaded for in-process job state
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "120", "-b", "0.0.0.0:5000", "run:app"]