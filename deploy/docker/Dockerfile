FROM scratch AS rocm_packages
FROM scratch AS rocm_wheels
FROM ghcr.io/astral-sh/uv@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv
FROM rocm/dev-ubuntu-24.04@sha256:749f9ee120c739682cc2e1553e62632c2676f98bc49e4d8133f380e0af682bcc

# Match the ROCm 7.2 runtime packages used on the validated workstation image.
RUN --mount=type=bind,from=rocm_packages,target=/rocm-packages,readonly \
    if find /rocm-packages -maxdepth 1 -name '*.deb' -print -quit | grep -q .; then \
        apt-get update -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/rocm.list \
            -o Dir::Etc::sourceparts=-; \
    else apt-get update; fi \
    && for archive in /rocm-packages/*.deb; do \
        [ -f "$archive" ] || continue; \
        package="$(dpkg-deb -f "$archive" Package)"; \
        version="$(dpkg-deb -f "$archive" Version)"; \
        digest="$(apt-cache show "$package=$version" | sed -n 's/^SHA256: //p' | head -n 1)"; \
        [ -n "$digest" ] && printf '%s  %s\n' "$digest" "$archive" | sha256sum -c - \
            && cp "$archive" /var/cache/apt/archives/ || exit 1; \
    done \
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
    --mount=type=bind,from=rocm_wheels,target=/rocm-wheels,readonly \
    if find /rocm-wheels -maxdepth 1 -name '*.whl' -print -quit | grep -q .; then \
        uv export --frozen --no-dev --no-emit-project -o /tmp/requirements.lock >/dev/null \
        && sed -i -E 's#https://repo\.radeon\.com/rocm/manylinux/[^/]+/([^ ;]+\.whl)#file:///rocm-wheels/\1#g' /tmp/requirements.lock \
        && uv venv --python /usr/bin/python3 .venv \
        && uv pip sync --python .venv/bin/python --require-hashes /tmp/requirements.lock \
        && rm /tmp/requirements.lock; \
    else uv sync --frozen --no-dev --no-install-project --python /usr/bin/python3; fi

COPY src ./src
RUN --mount=type=cache,id=mini-pd-engine-uv,target=/root/.cache/uv,sharing=locked \
    uv pip install --python .venv/bin/python --no-deps . \
    && groupadd --gid 10001 engine \
    && useradd --uid 10001 --gid 10001 --create-home engine

# Register the newly installed ROCm libraries before starting the non-root process.
RUN ldconfig

ENV PATH="/app/.venv/bin:${PATH}"
USER 10001:10001
CMD ["mini-pd-engine", "--help"]
