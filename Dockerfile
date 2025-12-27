# Use lightweight Python image
FROM python:3.10-slim

# Set working directory inside container
WORKDIR /app

# Copy dependency list
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ src/

# Copy data
COPY data/ data/

# Copy MLflow runs (so experiments persist)
COPY mlruns/ mlruns/

# Avoid tokenizer deadlock warnings
ENV TOKENIZERS_PARALLELISM=false

# Run the experiment
CMD ["python", "src/run_rag_experiment.py"]
