FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    APP_MODE=ui

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

RUN python -m src.evaluate && python -m src.generate_charts

EXPOSE 7860

CMD ["sh", "-c", "if [ \"$APP_MODE\" = \"api\" ]; then uvicorn src.api:app --host 0.0.0.0 --port ${PORT}; else streamlit run src/app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true; fi"]
