FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps "vieneu>=3.9.0"

COPY audio_utils.py dictionary.json launcher.py server.py settings.json srt_utils.py text_cleaner.py tts_service.py ./
COPY static ./static
COPY voice_packs ./voice_packs

ENV HF_HUB_CACHE=/app/models/hf_cache
ENV HF_HUB_DISABLE_SYMLINKS_WARNING=1
ENV VIENEU_NO_BROWSER=1

EXPOSE 8001

CMD ["python", "launcher.py"]
