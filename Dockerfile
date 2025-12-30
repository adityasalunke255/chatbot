FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn9-runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# System deps (git often needed by HF)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code and local assets (model + vector store)
COPY interjob_bot.py ./
COPY run_bot.py ./
COPY model ./model
COPY interjob_brain_full ./interjob_brain_full
COPY api_server.py ./

EXPOSE 8000

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000"]
