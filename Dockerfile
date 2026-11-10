FROM python:3.14-slim

WORKDIR /app

# dependencies first, so this layer is cached when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml pytest.ini ./
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
RUN pip install --no-cache-dir --no-deps -e .

CMD ["pytest", "-q"]
