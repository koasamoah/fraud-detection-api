# ============================================================
# Dockerfile — packages the fraud detection API into a container
# ============================================================
# Base image: lightweight Python 3.11
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Copy requirements first (Docker caches this layer — faster rebuilds)
COPY requirements.txt .

# Install all dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project into the container
COPY . .

# Tell Docker the app listens on port 8000
EXPOSE 8000

# Command to start the API when the container runs
CMD ["uvicorn", "phase3_api:app", "--host", "0.0.0.0", "--port", "8000"]
