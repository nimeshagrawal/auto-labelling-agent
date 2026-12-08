# Optional frozen model-server image: the same server as the compose services, with the code baked in instead
# of bind-mounted (reproducible runs, other hosts). NOT built by default; the compose file never builds.
# Build from the repo root (BuildKit sends only the COPY sources, not data/):
#   docker build -f docker/model_server.Dockerfile -t autolabel-models:$(git rev-parse --short HEAD) .
# Run like a compose service: GPU1 only, /data mounted, AUTOLABEL_DATA pointing at the shared data root.
#   docker run --rm --gpus '"device=1"' --shm-size 8g -p 127.0.0.1:8101:8000 -v /data:/data \
#     -e AUTOLABEL_DATA=/opt/autolabel/data autolabel-models:<tag> --model siglip-so400m
FROM vllm/vllm-openai:v0.12.0

WORKDIR /opt/autolabel
COPY autolabel/ /opt/autolabel/autolabel/
COPY configs/ /opt/autolabel/configs/

# AUTOLABEL_DATA must be set at run time: the default data root (configs/runtime.yaml) would resolve inside the image.
ENV PYTHONPATH=/opt/autolabel \
    AUTOLABEL_IN_CONTAINER=1 \
    HF_HOME=/data/hf_cache \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HOME=/tmp

USER 1008:1008
ENTRYPOINT ["python3", "-m", "autolabel.models.server"]
CMD ["--help"]
