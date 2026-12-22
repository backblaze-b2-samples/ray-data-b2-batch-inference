# Third-party notices

This sample's own code is MIT licensed ([LICENSE](LICENSE)). It downloads or ships the
third-party models, data and software below. Each keeps its own license.

## Models (downloaded at first use, at pinned revisions, as safetensors)

| Model | Source | License | Notes |
|---|---|---|---|
| OpenCLIP ViT-B-32, LAION-2B weights | [laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) @ `1a25a446712ba5ee05982a381eed697ef9b435cf` | MIT | Trained on [LAION-2B](https://laion.ai/blog/laion-5b/) (English subset), image-text pairs collected from the public web. The license is MIT, but the [model card](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K#out-of-scope-use) calls the model a research output, says any deployed use case is currently out of scope, and recommends thorough in-domain testing with a fixed class taxonomy. This sample uses a fixed taxonomy; test it on your own footage before relying on its tags. |
| RT-DETR R50-vd | [PekingU/rtdetr_r50vd](https://huggingface.co/PekingU/rtdetr_r50vd) @ `df939e661d8c52e80608d1ec566561aabd25a4e7` | Apache-2.0 | Detects the 80 [COCO](https://cocodataset.org/#termsofuse) classes; trained on COCO 2017 (annotations CC BY 4.0). Original project: [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) (Apache-2.0). |

## Data

| Data | Source | License | Use |
|---|---|---|---|
| comma2k19 `Example_1` segment | [commaai/comma2k19](https://github.com/commaai/comma2k19) @ `4c7f1a6e1957745beadc1def0e7225f559b09a2a` | MIT ([LICENSES/MIT.txt](LICENSES/MIT.txt)) | The six clips in `examples/capture/` are 10-second cuts of it; see [ASSETS.md](ASSETS.md). |

## Software

| Package | License | Notes |
|---|---|---|
| [Ray](https://github.com/ray-project/ray) (`ray[data]`) | Apache-2.0 | Reader, labeling stages and Parquet writer. |
| [OpenCLIP](https://github.com/mlfoundations/open_clip) (`open-clip-torch`) | MIT | |
| [Transformers](https://github.com/huggingface/transformers), [timm](https://github.com/huggingface/pytorch-image-models), [safetensors](https://github.com/huggingface/safetensors) | Apache-2.0 | |
| [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision) | BSD-3-Clause | On Linux, PyPI's torch also installs NVIDIA CUDA libraries (`nvidia-*` packages) under the [NVIDIA software license](https://docs.nvidia.com/cuda/eula/index.html). |
| [PyArrow](https://github.com/apache/arrow) | Apache-2.0 | Bundles the AWS SDK for C++ (Apache-2.0). |
| [boto3](https://github.com/boto/boto3) | Apache-2.0 | |
| [PyAV](https://github.com/PyAV-Org/PyAV) (`av`) | BSD-3-Clause | See FFmpeg below. |
| [nvidia-ml-py](https://pypi.org/project/nvidia-ml-py/) | BSD-3-Clause | GPU utilization in the throughput report. |
| [moto](https://github.com/getmoto/moto) (tests only) | Apache-2.0 | |
| certifi, tqdm (dependencies of dependencies) | MPL-2.0 (tqdm: MPL-2.0 and MIT) | |

### FFmpeg, x264 and x265 inside the PyAV wheel

The PyAV wheel installed from PyPI bundles FFmpeg's libraries, which it reports as LGPL-3.0-or-later,
together with the **libx264 and libx265 encoders, which are GPL-2.0-or-later**. This sample only
decodes video (FFmpeg's own H.264 and HEVC decoders) and never calls those encoders, but the
installed wheel contains them. If you redistribute an environment or container built from this
sample, check those terms, or build PyAV against an FFmpeg without GPL components.
