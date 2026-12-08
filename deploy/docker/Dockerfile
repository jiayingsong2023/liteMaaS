FROM ghcr.io/astral-sh/uv@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv
FROM rocm/dev-ubuntu-24.04@sha256:749f9ee120c739682cc2e1553e62632c2676f98bc49e4d8133f380e0af682bcc

# Match the ROCm 7.2 runtime packages used on the validated workstation image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        hipblas=3.2.0.70200-43~24.04 hipblaslt=1.2.1.70200-43~24.04 \
        hipfft=1.0.22.70200-43~24.04 hiprand=3.1.0.70200-43~24.04 \
        hipsolver=3.2.0.70200-43~24.04 hipsparse=4.2.0.70200-43~24.04 \
        hipsparselt=0.2.6.70200-43~24.04 miopen-hip=3.5.1.70200-43~24.04 \
        rccl=2.27.7.70200-43~24.04 rocblas=5.2.0.70200-43~24.04 \
        rocfft=1.0.36.70200-43~24.04 rocrand=4.2.0.70200-43~24.04 \
        rocsolver=3.32.0.70200-43~24.04 rocsparse=4.2.0.70200-43~24.04 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,id=mini-pd-engine-uv,target=/root/.cache/uv,sharing=locked \
    uv sync --locked --no-dev --no-install-project --python /usr/bin/python3

COPY src ./src
RUN --mount=type=cache,id=mini-pd-engine-uv,target=/root/.cache/uv,sharing=locked \
    uv sync --locked --no-dev --no-editable --python /usr/bin/python3 \
    && groupadd --gid 10001 engine \
    && useradd --uid 10001 --gid 10001 --create-home engine

ENV PATH="/app/.venv/bin:${PATH}"
USER 10001:10001
CMD ["mini-pd-engine", "--help"]
