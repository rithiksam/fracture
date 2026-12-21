# docker build -t fracture .
# docker run --rm -p 8321:8321 -v "$PWD:/work" fracture serve -r results --host 0.0.0.0 --no-open
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN uv pip install --system --no-cache --torch-backend cpu .
WORKDIR /work
EXPOSE 8321
ENTRYPOINT ["fracture"]
CMD ["--help"]
