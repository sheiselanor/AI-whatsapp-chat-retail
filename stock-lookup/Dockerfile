FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app.py /app/app.py

# Default port (override with -e PORT=XXXX at runtime)
ENV PORT=8080
EXPOSE 8080

# Gunicorn is used in Docker for multi-worker support.
# Mount product directories as read-only volumes at runtime:
#   -v /host/products:/var/www/html/products:ro
CMD ["gunicorn", "-b", "0.0.0.0:8080", "app:app", \
     "--workers", "2", "--threads", "4", "--timeout", "120"]
