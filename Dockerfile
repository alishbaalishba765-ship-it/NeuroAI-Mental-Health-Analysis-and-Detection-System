FROM node:24-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build
FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8000 MODELS_DIR=/home/appuser/models HF_HUB_DISABLE_XET=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -m -u 10001 appuser
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV BERT_DIR=/opt/bert-base-uncased OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "transformers>=4.45,<5" "huggingface_hub>=0.30,<1"
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('google-bert/bert-base-uncased', token=False, local_dir='/opt/bert-base-uncased', allow_patterns=['config.json','vocab.txt','tokenizer_config.json','model.safetensors'], max_workers=1)"
COPY src/ src/
COPY api.py fetch_models.py ./
COPY --from=ui /ui/dist frontend/dist/
USER appuser
CMD ["sh","-c","exec uvicorn api:app --host 0.0.0.0 --port $PORT --workers 1 --no-access-log"]
