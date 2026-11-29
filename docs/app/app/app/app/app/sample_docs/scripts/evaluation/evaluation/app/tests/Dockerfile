# FinDoc AI — Docker image
# Packages the API service with everything it needs, so it runs
# identically on any machine that has Docker.
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (cached layer — reinstalls only
# when requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project code
COPY app ./app
COPY sample_docs ./sample_docs

EXPOSE 8000

# Start the API service
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
