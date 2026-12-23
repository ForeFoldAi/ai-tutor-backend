# Tesseract 5.5.3 (latest upstream, includes CVE-2026-73066/73067 fixes). Debian bookworm only
# ships 5.3.0, so build the official release tarball here; only the binary, library and
# tessdata (configs + English) are copied into the runtime image.
FROM python:3.11-slim-bookworm AS tesseract-build
ARG TESSERACT_VERSION=5.5.3
ARG TESSERACT_SHA256=9218e62793116d42a9f6d14cd9348518b27f382096eea3d0f2d1a24616bb5884
ARG TESSDATA_FAST_TAG=4.1.0
ARG ENG_TRAINEDDATA_SHA256=7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2
RUN apt-get update && apt-get install -y --no-install-recommends \
    autoconf automake ca-certificates curl g++ libleptonica-dev libtool make pkg-config \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN curl -fsSL -o tesseract.tar.gz "https://github.com/tesseract-ocr/tesseract/archive/refs/tags/${TESSERACT_VERSION}.tar.gz" \
    && echo "${TESSERACT_SHA256}  tesseract.tar.gz" | sha256sum -c - \
    && tar xzf tesseract.tar.gz \
    && cd "tesseract-${TESSERACT_VERSION}" \
    && ./autogen.sh \
    && ./configure --prefix=/usr/local --disable-doc --disable-graphics --disable-openmp --without-curl --without-archive \
    && make -j"$(nproc)" \
    && make install \
    && curl -fsSL -o /usr/local/share/tessdata/eng.traineddata \
        "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/${TESSDATA_FAST_TAG}/eng.traineddata" \
    && echo "${ENG_TRAINEDDATA_SHA256}  /usr/local/share/tessdata/eng.traineddata" | sha256sum -c -

FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PDF_EXTRACTION_MODELS_DIR=/app/models \
    PDF_EXTRACTION_PIPELINE_ENABLED=true \
    OCR_ENABLED=true \
    USE_MULTIMODAL_IMAGE_RETRIEVAL=true \
    WARM_MULTIMODAL_ON_STARTUP=false \
    CELERY_AUTOSTART=false \
    ENABLE_VISUAL_INTENT_DETECTION=true \
    TESSDATA_PREFIX=/usr/local/share/tessdata \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# Native libs for psycopg2, PyMuPDF, OpenCV, PaddleOCR, Tesseract (liblept5), and torch.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libpq-dev \
    libsm6 \
    libxext6 \
    pkg-config \
    libavformat-dev \
    libavcodec-dev \
    libavutil-dev \
    libswresample-dev \
    liblept5 \
    wamerican \
    && rm -rf /var/lib/apt/lists/* \
    && test -s /usr/share/dict/words

COPY --from=tesseract-build /usr/local/bin/tesseract /usr/local/bin/tesseract
COPY --from=tesseract-build /usr/local/lib/libtesseract.so* /usr/local/lib/
COPY --from=tesseract-build /usr/local/share/tessdata /usr/local/share/tessdata
RUN ldconfig \
    && tesseract --version 2>&1 | head -1 | grep -q "tesseract 5.5.3" \
    && tesseract --list-langs 2>&1 | grep -qx eng

COPY requirements-docker.txt requirements-ml-docker.txt requirements-lesson-planner.txt requirements-voice-protection.txt ./
RUN pip install --upgrade pip \
    && pip install -r requirements-docker.txt \
    && pip install -r requirements-ml-docker.txt \
    && pip install -r requirements-lesson-planner.txt \
    && pip install -r requirements-voice-protection.txt

# Bake Silero VAD into the image so production cold-start does not need the network.
# Download the zip from github.com: torch.hub.load('snakers4/...') first calls api.github.com,
# and that unauthenticated check 403s on shared builder IPs (then KeyError: Authorization).
# Fixed release (not master), so a change upstream cannot break this build.
ARG SILERO_VAD_VERSION=6.3
ARG SILERO_VAD_SHA256=fc13285a4b0f763609cc7743650f132dcec97a61f0028018f36984c6b0507222
ENV SILERO_VAD_DIR=/opt/silero-vad
RUN curl -fsSL --retry 5 --retry-all-errors --retry-delay 3 \
      -o /tmp/silero-vad.zip \
      "https://github.com/snakers4/silero-vad/archive/refs/tags/v${SILERO_VAD_VERSION}.zip" \
    && echo "${SILERO_VAD_SHA256}  /tmp/silero-vad.zip" | sha256sum -c - \
    && python -c "import os, shutil, zipfile; from pathlib import Path; zipfile.ZipFile('/tmp/silero-vad.zip').extractall('/tmp/silero-vad-src'); src = next(Path('/tmp/silero-vad-src').iterdir()); shutil.rmtree('/opt/silero-vad', ignore_errors=True); shutil.move(str(src), '/opt/silero-vad'); os.remove('/tmp/silero-vad.zip'); shutil.rmtree('/tmp/silero-vad-src')" \
    && python -c "import torch; model, _ = torch.hub.load('/opt/silero-vad', model='silero_vad', source='local', onnx=False); model.eval()" \
    && test -f /opt/silero-vad/hubconf.py

# Bake the voice STT model (must match WHISPER_MODEL) so the first student turn never downloads it.
ARG WHISPER_MODEL=base.en
RUN python -c "from faster_whisper import download_model; download_model('${WHISPER_MODEL}')"

# Bake the layout weights (models/ and *.pt are dockerignored) so catalog-ingest works offline.
RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download('juliozhao/DocLayout-YOLO-DocStructBench', 'doclayout_yolo_docstructbench_imgsz1024.pt')"

COPY . .
RUN chmod +x docker-entrypoint.sh

RUN mkdir -p uploads chroma_db models/Layout/YOLO models/MFD/YOLO

EXPOSE 8000

# CLIP / Edge TTS warm-up can take a few minutes on cold start.
HEALTHCHECK --interval=30s --timeout=10s --start-period=300s --retries=5 \
    CMD sh -c 'curl -fsS "http://127.0.0.1:${PORT:-8000}/health" || exit 1'

ENTRYPOINT ["./docker-entrypoint.sh"]
