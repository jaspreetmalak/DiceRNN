FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch tokenizers numpy

COPY models ./models
COPY hip_kernels ./hip_kernels
COPY data_utils ./data_utils
COPY generate.py ./generate.py
COPY serve/app.py ./serve/app.py
COPY results_gpu/bpe_clean_textbook_8192.json ./results_gpu/bpe_clean_textbook_8192.json
COPY results_pure_frontier/checkpoints/flagship_titans_ttt_32m_v2_clean_textbook_antidoom_ftpo_int8.pt \
     ./results_pure_frontier/checkpoints/flagship_titans_ttt_32m_v2_clean_textbook_antidoom_ftpo_int8.pt

EXPOSE 7860
CMD ["python", "serve/app.py"]
