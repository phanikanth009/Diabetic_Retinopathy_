
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install Python dependencies
COPY docker-requirements.txt .

RUN pip install --no-cache-dir -r docker-requirements.txt

# Copy application code
COPY api/ ./api/
COPY app/ ./app/
COPY src/ ./src/

# Copy the trained model checkpoint
COPY models/checkpoints/efficientnet_b0_class_weighted_best.pth ./models/checkpoints/efficientnet_b0_class_weighted_best.pth

# Application ports
EXPOSE 8000 8501
