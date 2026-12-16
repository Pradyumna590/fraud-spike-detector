# One-command container build for the live demo. This makes the demo
# deployable somewhere reachable beyond localhost (a venue's shared WiFi,
# a quick ngrok tunnel, Render/Railway free tier) without depending on
# this local machine's environment.
#
# Build:  docker build -t fraud-spike-demo .
# Run:    docker run -p 8000:8000 -e DEMO_API_KEY=your-secret-here fraud-spike-demo
# (Omit -e DEMO_API_KEY for an unauthenticated local-only demo.)
#
# NOTE: the model artifact (outputs/xgb_model.json) and history files
# must exist before building - run `python3 main.py` locally first, or
# uncomment the RUN line below to generate them during the image build
# (slower build, but a fully self-contained image).

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Uncomment to bake a freshly generated model + outputs into the image
# instead of relying on a pre-existing outputs/ directory:
# RUN python3 main.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["python3", "demo_server.py"]
