FROM python:3.13-slim
WORKDIR /opt/tatha
COPY . /opt/tatha

# 预置 Chroma ONNX 模型缓存
RUN mkdir -p /root/.cache/chroma
COPY .chroma-cache /root/.cache/chroma

RUN pip install --no-cache-dir fastapi uvicorn pydantic chromadb litellm openai httpx python-jose pyyaml python-multipart
ENV DEEPSEEK_API_KEY=sk-73fd842e65f64862840a44ad94a4b5c8
ENV TATHA_DEFAULT_MODEL=deepseek/deepseek-chat
ENV TATHA_USE_LLM_INTENT=false
ENV PYTHONPATH=/opt/tatha/src
EXPOSE 8010
CMD ["uvicorn", "tatha.api.app:app", "--host", "0.0.0.0", "--port", "8010"]
