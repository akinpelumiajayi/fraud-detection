
# Use a stable Python runtime.
FROM python:3.11-slim

# Prevent Python from writing bytecode files.
ENV PYTHONDONTWRITEBYTECODE=1

# Show Python logs immediately.
ENV PYTHONUNBUFFERED=1

# Set the working directory inside the container.
WORKDIR /app

# Install system dependencies needed by Python packages.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency list first to improve Docker build caching.
COPY requirements.txt .

# Install Python dependencies.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source code and model artifacts.
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

# Expose FastAPI port.
EXPOSE 8000

# Start the API.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
