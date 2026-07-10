FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8080

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backtester_v5.py .
COPY coinbase_live.py .
COPY coinbase_ws_engine.py .
COPY dsl_editor_assistant.py .
COPY frontend.py .
COPY assets ./assets

EXPOSE 8080

CMD ["sh", "-c", "streamlit run frontend.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
