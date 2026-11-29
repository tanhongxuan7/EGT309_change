# One image for both uses:
#   - Pipeline (deployment): the default command runs prepare_data -> train -> evaluate via run.sh
#   - Development: override the command to start Jupyter for eda.ipynb (see docker-compose.yml)
FROM python:3.12-slim

# No .pyc files in the image; print logs immediately instead of buffering them
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first so this layer stays cached when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pipeline code, raw dataset and notebook
COPY src/ ./src/
COPY data/proj_machine_readings.csv ./data/
COPY eda.ipynb run.sh ./

# Strip Windows line endings (CRLF breaks bash scripts) and make the runner executable
RUN sed -i 's/\r$//' run.sh && chmod +x run.sh

# Jupyter port (development only)
EXPOSE 8888

# Default: run the whole pipeline in order. Arguments after the image name are passed to run.sh,
# e.g. `docker run egt309 all` or `docker run egt309 sensor --set tuning.enabled=false`
ENTRYPOINT ["./run.sh"]
CMD ["sensor"]
