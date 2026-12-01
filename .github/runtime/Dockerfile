FROM python:3.13-slim-bookworm AS build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake gfortran git \
    && rm -rf /var/lib/apt/lists/*

ARG NJOY_VERSION=2016.80
ARG TARA_REV=c2388d8ff882d4d2e4b5ce5dd5e77d9f45df4750
RUN git clone --depth 1 --branch "${NJOY_VERSION}" https://github.com/njoy/NJOY2016.git /tmp/njoy \
    && cmake -S /tmp/njoy -B /tmp/njoy-build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /tmp/njoy-build --target njoy_executable --parallel 2

RUN python -m venv /opt/tara \
    && /opt/tara/bin/python -m pip install --no-cache-dir \
        "tara @ git+https://github.com/AitorBengoechea/TARA.git@${TARA_REV}" \
    && /opt/tara/bin/python -m pip check

FROM python:3.13-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgfortran5 libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /tmp/njoy-build/njoy /usr/local/bin/njoy
COPY --from=build /opt/tara /opt/tara
ENV PATH="/opt/tara/bin:${PATH}"
WORKDIR /workspace
