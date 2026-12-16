FROM torch-base-cu128-py312:latest

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    DATA_ROOT=/input \
    OUTPUT_DIR=/output \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_DEFAULT_TIMEOUT=120

WORKDIR /app/program

COPY requirements.txt ./requirements.txt

RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . /app/program/solution/

WORKDIR /app/program/solution

RUN sed -i 's/\r$//' run.sh && \
    chmod +x run.sh && \
    mkdir -p /input /output

ENTRYPOINT ["/app/program/solution/run.sh"]

CMD ["--task", "all"]
