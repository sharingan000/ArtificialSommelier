FROM ghcr.io/mlflow/mlflow:v3.17.0
RUN pip install --no-cache-dir "psycopg[binary]==3.3.6" boto3==1.43.111 \
    && useradd --uid 10002 --no-create-home --shell /usr/sbin/nologin mlflow
USER 10002:10002
EXPOSE 5000
