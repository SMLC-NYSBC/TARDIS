FROM --platform=linux/amd64 nvidia/cuda:13.0.2-base-ubuntu24.04
LABEL name="TARDIS-em"
LABEL authors="robertkiewisz"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git wget ca-certificates &&\
    rm -rf /var/lib/apt/lists/*

ENV PYTHON_VERSION=3.14
ENV NAME=tardis

RUN wget -O ~/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh &&\
    chmod +x ~/miniconda.sh &&\
    ~/miniconda.sh -b -p /opt/conda &&\
    rm ~/miniconda.sh &&\
    /opt/conda/bin/conda create -y --name $NAME --override-channels -c conda-forge python=$PYTHON_VERSION &&\
    /opt/conda/bin/conda clean -ya

ENV PATH /opt/conda/bin:$PATH
ENV PATH /opt/conda/envs/$NAME/bin:$PATH
# PyTorch wheels from PyPI bundle the CUDA libraries
RUN pip install torch

# setup tardis-em install directory
WORKDIR /opt/tardis-em
COPY . .

# now install
RUN pip install -v .