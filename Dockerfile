FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY ingest.py .
RUN useradd --system --create-home agentrag
USER agentrag
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
