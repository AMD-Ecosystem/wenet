# WeNet

[![License](https://img.shields.io/badge/License-Apache%202.0-brightgreen.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python-Version](https://img.shields.io/badge/Python-3.7%7C3.8-brightgreen)](https://github.com/wenet-e2e/wenet)
[![WeChat](https://img.shields.io/badge/WeChat-07C160?style=flat&logo=wechat&logoColor=white)](#discussion--communication)

[**Roadmap**](https://github.com/wenet-e2e/wenet/issues/1683)
| [**Docs**](https://wenet-e2e.github.io/wenet)
| [**Papers**](https://wenet-e2e.github.io/wenet/papers.html)
| [**Runtime**](https://github.com/wenet-e2e/wenet/tree/main/runtime)
| [**Pretrained Models**](docs/pretrained_models.md)
| [**HuggingFace**](https://huggingface.co/spaces/wenet/wenet_demo)
| [**Ask WeNet Guru**](https://gurubase.io/g/wenet)

**We** share **Net** together.

## Highlights

* **Production first and production ready**: The core design principle, WeNet provides full stack production solutions for speech recognition.
* **Accurate**: WeNet achieves SOTA results on a lot of public speech datasets.
* **Light weight**: WeNet is easy to install, easy to use, well designed, and well documented.


## Install

### Install python package

``` sh
pip install git+https://github.com/wenet-e2e/wenet.git
```

This pulls in `torch>=1.13.0` with no upper bound, so pip may install a torch
build newer than your installed GPU driver supports. If you plan to use a GPU,
verify it after install:

``` sh
python -c "import torch; print(torch.cuda.is_available())"
```

If this prints `False` on a machine with a GPU, torch silently falls back to
CPU with no error. Reinstall a torch build matching your driver's CUDA
version, e.g.:

``` sh
pip install torch==2.4.0+cu121 torchaudio==2.4.0+cu121 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall
```

**Command-line usage** (use `-h` for parameters):

``` sh
wenet -m paraformer audio.wav
```

You can set `-m` with `paraformer` or `firered` or `wenetspeech` for chinese,
and set it to `whisper-large-v3` or `whisper-large-v3-turbo` for english.

Note: this runs on **CPU by default** (`--device` defaults to `cpu`), even if
a GPU is available. Pass `--device cuda` explicitly to use the GPU (Python API:
`wenet.load_model(model_name, device='cuda')`). See
[python usage](docs/python_package.md#gpuhardware-notes) for GPU/Turing (e.g.
Tesla T4) specific notes on dtype and attention-backend options.


**Python programming usage**:

``` python
import wenet

model = wenet.load_model('paraformer')
result = model.transcribe('audio.wav')
print(result.text)
```

Please refer [python usage](docs/python_package.md) for more command line and python programming usage.

### Install for training & deployment

- Clone the repo
``` sh
git clone https://github.com/wenet-e2e/wenet.git
```

- Install Conda: please see https://docs.conda.io/en/latest/miniconda.html
- Create Conda env:

``` sh
conda create -n wenet python=3.10
conda activate wenet
conda install conda-forge::sox
```

- Install CUDA: please follow this [link](https://icefall.readthedocs.io/en/latest/installation/index.html#id1), It's recommended to install CUDA 12.1
- Install torch and torchaudio, It's recomended to use 2.2.2+cu121:

``` sh
pip install torch==2.2.2+cu121 torchaudio==2.2.2+cu121 -f https://download.pytorch.org/whl/torch_stable.html
```

<details><summary><b>For Huawei Ascend NPU users:</b></summary>

- Install CANN: please follow this [link](https://ascend.github.io/docs/sources/ascend/quick_install.html) to install CANN toolkit and kernels.

- Install WeNet with torch-npu dependencies:

``` sh
pip install -e .[torch-npu]
```

- Related version control table:

| Requirement  |      Minimum     | Recommend   |
| ------------ | ---------------- | ----------- |
| CANN         | 8.0.RC2.alpha003 | latest      |
| torch        | 2.1.0            | 2.2.0       |
| torch-npu    | 2.1.0            | 2.2.0       |
| torchaudio   | 2.1.0            | 2.2.0       |
| deepspeed    | 0.13.2           | latest      |

</details>

<details><summary><b>For AMD GPU (ROCm) users:</b></summary>

- Install the ROCm 10.2 builds of torch and torchaudio (Linux). The wheels
  bring the ROCm runtime with them, so only the AMD GPU driver is needed.
  They are built for Python 3.11 to 3.14, so create the conda env above with
  `python=3.11`. `device-gfx942` installs the GPU kernels for AMD Instinct
  MI300; replace `gfx942` with your GPU's LLVM target, e.g. `gfx1100` for
  Radeon RX 7900 XTX (see the
  [GPU specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)):

``` sh
pip install "torch[device-gfx942]==2.15.0+rocm10.2.0" torchaudio==2.11.1+rocm10.2.0 --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple
```

- Install the other python packages with these commands instead of
  `pip install -r requirements.txt` below. `openai-whisper==20231117` asks for
  `triton<3` on Linux, for which pip would replace the ROCm torch and Triton
  with CUDA builds, so it is installed without its dependencies. It is built from
  source by a `setup.py` that imports `pkg_resources`, which setuptools 82
  removed, so an older setuptools is installed first:

``` sh
grep -v openai-whisper requirements.txt > /tmp/requirements-rocm.txt
pip install -r /tmp/requirements-rocm.txt
pip install "setuptools<82"
pip install --no-deps --no-build-isolation openai-whisper==20231117
pip install more-itertools numba tiktoken
```

- ROCm builds of PyTorch keep the `cuda` device name, so `--device cuda`,
  `--gpu` and the `nccl` backend (RCCL on ROCm) work unchanged.
- With the ROCm 10.2 wheels above, transducer models train on the GPU with
  the default loss (`enable_k2: false`, torchaudio's `rnnt_loss`). The
  torchaudio builds for ROCm 6.4 and 7.2.4, including the one in the ONNX env
  below, have no GPU kernel for `rnnt_loss`; with those, train transducer
  models with `enable_k2: true` in `model_conf` and a ROCm build of
  [k2](https://k2-fsa.github.io/k2/installation/from_source.html).
- `wenet/bin/export_onnx_gpu.py` and `wenet/bin/recognize_onnx_gpu.py` use
  onnxruntime's MIGraphX execution provider on ROCm. `onnxruntime-migraphx`
  1.27.1 is built for ROCm 7.2.4 and must share one HIP runtime with torch,
  so for these scripts [install ROCm 7.2.4](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/)
  (its `rocm` package includes MIGraphX) and use, in a separate conda env,
  the torch and torchaudio wheels built for it in place of the ROCm 10.2
  wheels above, then the other packages as above. `onnxruntime-migraphx`
  1.27.1 needs Python 3.11 or newer, so create that env with `python=3.11`:

``` sh
pip install torch==2.8.0+rocm7.2.4.lw.gitd618db82 torchaudio==2.8.0+rocm7.2.4.git6e1c7fe9 -f https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.4/
pip install onnx onnxruntime-migraphx==1.27.1
```

- The Triton Inference Server deployment in `runtime/gpu` (TensorRT,
  FasterTransformer, CUDA decoders) runs on NVIDIA GPUs only.

</details>

- Install other python packages

``` sh
pip install -r requirements.txt
pre-commit install  # for clean and tidy code
```

- Frequently Asked Questions (FAQs)

``` sh
# If you encounter sox compatibility issues
RuntimeError: set_buffer_size requires sox extension which is not available.
# ubuntu
sudo apt-get install sox libsox-dev
# centos
sudo yum install sox sox-devel
# conda env
conda install  conda-forge::sox
```

**Build for deployment**

Optionally, if you want to use x86 runtime or language model(LM),
you have to build the runtime as follows. Otherwise, you can just ignore this step.

``` sh
# runtime build requires cmake 3.14 or above
cd runtime/libtorch
mkdir build && cd build && cmake -DGRAPH_TOOLS=ON .. && cmake --build .
```

Please see [doc](https://github.com/wenet-e2e/wenet/tree/main/runtime) for building
runtime on more platforms and OS.


## Discussion & Communication

You can directly discuss on [Github Issues](https://github.com/wenet-e2e/wenet/issues).

For Chinese users, you can also scan the QR code on the left to follow our official account of WeNet.
We created a WeChat group for better discussion and quicker response.
Please scan the personal QR code on the right, and the guy is responsible for inviting you to the chat group.

| <img src="https://github.com/robin1001/qr/blob/master/wenet.jpeg" width="250px"> |<img src="https://github.com/robin1001/qr/blob/master/chengdong.jpg" width="250px">| <img src="https://github.com/robin1001/qr/blob/master/binbin.jpeg" width="250px"> |
| ---- | ---- | ---- |


## Acknowledge

1. We borrowed a lot of code from [ESPnet](https://github.com/espnet/espnet) for transformer based modeling.
2. We borrowed a lot of code from [Kaldi](http://kaldi-asr.org/) for WFST based decoding for LM integration.
3. We referred [EESEN](https://github.com/srvk/eesen) for building TLG based graph for LM integration.
4. We referred to [OpenTransformer](https://github.com/ZhengkunTian/OpenTransformer/) for python batch inference of e2e models.

## Citations

``` bibtex
@inproceedings{yao2021wenet,
title={WeNet: Production oriented Streaming and Non-streaming End-to-End Speech Recognition Toolkit},
author={Yao, Zhuoyuan and Wu, Di and Wang, Xiong and Zhang, Binbin and Yu, Fan and Yang, Chao and Peng, Zhendong and Chen, Xiaoyu and Xie, Lei and Lei, Xin},
  booktitle={Proc. Interspeech},
  year={2021},
  address={Brno, Czech Republic },
  organization={IEEE}
}

@article{zhang2022wenet,
  title={WeNet 2.0: More Productive End-to-End Speech Recognition Toolkit},
  author={Zhang, Binbin and Wu, Di and Peng, Zhendong and Song, Xingchen and Yao, Zhuoyuan and Lv, Hang and Xie, Lei and Yang, Chao and Pan, Fuping and Niu, Jianwei},
  journal={arXiv preprint arXiv:2203.15455},
  year={2022}
}
```
