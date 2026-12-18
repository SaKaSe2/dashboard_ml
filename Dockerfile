



FROM python:3.11-slim

# Dependency sistem minimum untuk OpenCV headless, scikit-image/TensorFlow CPU, dan healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# User non-root UID 1000 sesuai ketentuan Hugging Face Spaces
RUN useradd -m -u 1000 user && \
    mkdir -p /home/user/app && \
    chown -R user:user /home/user/app

WORKDIR /home/user/app

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . /home/user/app

USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    SHUTTLECOCK_DATA_DIR=/home/user/app/dataset_shuttlecock \
    SHUTTLECOCK_MODEL_DIR=/home/user/app/saved_models \
    SHUTTLECOCK_AUTO_SYNC_MODELS=1

# Pastikan folder kerja dan tema gelap tersedia meskipun .streamlit tidak ikut diunggah
RUN mkdir -p /home/user/app/dataset_shuttlecock /home/user/app/saved_models /home/user/app/.streamlit && \
    if [ ! -f /home/user/app/.streamlit/config.toml ]; then \
      printf '[theme]\nbase = "dark"\nprimaryColor = "#10B981"\nbackgroundColor = "#09090B"\nsecondaryBackgroundColor = "#111113"\ntextColor = "#F4F4F5"\nfont = "sans serif"\n\n[server]\nheadless = true\n\n[browser]\ngatherUsageStats = false\n' > /home/user/app/.streamlit/config.toml; \
    fi

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:7860/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false"]
