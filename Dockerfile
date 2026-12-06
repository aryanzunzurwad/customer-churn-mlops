
# Use Python 3.9 as the base environment
FROM python:3.9-slim

# Set project working directory
WORKDIR /app

# Python configuration
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Copy Docker dependencies
COPY requirements-docker.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy API source code
COPY src/ ./src/

# Copy trained ML model
COPY models/ ./models/

# Expose API port
EXPOSE 8000

# Start FastAPI server
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
