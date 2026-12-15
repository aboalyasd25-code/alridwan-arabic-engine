
FROM python:3.11.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential cmake libboost-all-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
RUN git clone --depth 1 https://github.com/CAMeL-Lab/camel_parser.git /app/camel_parser
RUN pip install -r /app/camel_parser/requirements.txt
RUN cd /app/camel_parser && python download_models.py
RUN python -m pip install camel-tools && camel_data -i morphology-db-msa-r13 && camel_data -i disambig-bert-unfactored-msa
COPY app.py /app/app.py
ENV CAMEL_PARSER_DIR=/app/camel_parser CAMEL_MODEL=ud
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
