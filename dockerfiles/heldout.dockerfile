# Copyright (c) Meta Platforms, Inc. and affiliates.

# Small image for the housePriceHeldout task, adapted from mlgym.dockerfile:
# - only tabular libraries in the agent's conda environment (heldout_conda_requirements.txt);
# - conda-forge for the environment, so no Anaconda channel terms are needed;
# - no tree-sitter, which only tools/filemap.py uses and which has no wheel for the base Python.
# Build from the repository root:
#   docker build -f dockerfiles/heldout.dockerfile -t mlgym-heldout:slim .
# For an x86 machine: docker buildx build --platform linux/amd64 --load -f dockerfiles/heldout.dockerfile -t mlgym-heldout:slim .
FROM ubuntu:jammy

ARG TARGETARCH

RUN apt-get update && \
    apt-get install -y bash gcc git jq wget g++ make file sudo && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd -r mlgym
RUN useradd -r -g mlgym -m -d /home/agent -s /bin/bash agent

RUN echo "agent ALL=(ALL) NOPASSWD: /usr/bin/apt-get, /usr/bin/apt" >> /etc/sudoers.d/agent \
    && chmod 440 /etc/sudoers.d/agent

ENV ROOT='/home/agent/'
ENV PS1="> "

WORKDIR /home/agent

ENV PATH="/home/agent/miniconda3/bin:${PATH}"
ARG PATH="/home/agent/miniconda3/bin:${PATH}"
ENV PATH="/home/agent/.local/bin:${PATH}"
ARG PATH="/home/agent/.local/bin:${PATH}"

COPY dockerfiles/heldout_requirements.txt /home/agent/requirements.txt
COPY dockerfiles/heldout_conda_requirements.txt /home/agent/generic_conda_requirements.txt
COPY dockerfiles/setup_conda.sh /home/agent/setup_conda.sh
COPY dockerfiles/custom_bashrc /home/agent/.bashrc
RUN chmod +x /home/agent/setup_conda.sh

USER agent
COPY dockerfiles/getconda.sh .
RUN bash getconda.sh ${TARGETARCH} \
    && rm getconda.sh \
    && mkdir /home/agent/.conda \
    && bash miniconda.sh -b -u -p /home/agent/miniconda3 \
    && rm -f miniconda.sh
RUN conda --version \
    && conda init bash \
    && . /home/agent/.bashrc \
    && conda config --append channels conda-forge

RUN conda create -y -n mlgym_generic --override-channels -c conda-forge python=3.11.18

RUN pip install -r /home/agent/requirements.txt
RUN /home/agent/setup_conda.sh

CMD ["/bin/bash"]
