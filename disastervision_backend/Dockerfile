FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DV_DEVICE=cpu
WORKDIR /app
RUN groupadd --system dv && useradd --system --gid dv --no-create-home dv \
    && apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0 \
    && python -m pip install -r requirements.txt \
    && python -m pip check
COPY app/ ./app/
COPY model/model_card.json ./model/model_card.json
COPY tests/ ./tests/
USER dv
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
