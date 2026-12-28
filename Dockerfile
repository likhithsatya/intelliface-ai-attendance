FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
# CPU build of PyTorch: the default one is several gigabytes of CUDA libraries.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY run.py ./
COPY app app
RUN useradd --create-home app && mkdir instance && chown -R app /srv
USER app
ENV HOST=0.0.0.0
VOLUME /srv/instance
EXPOSE 5000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:5000/health')"
CMD ["python", "run.py"]
