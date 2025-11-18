FROM nvidia/cuda:12.1-cudnn8-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y python3 python3-pip git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt .
RUN pip3 install --upgrade pip && pip3 install -r requirements.txt

COPY . /workspace

ENV TOKENIZERS_PARALLELISM=true
ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=true

CMD ["bash"]