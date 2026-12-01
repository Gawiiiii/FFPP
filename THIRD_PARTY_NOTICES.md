# Third-party notices

The FFPP paper has one author, Jiawei Liu. This does not change attribution for
the third-party software and resources used by the implementation.

| Source | Use | Notice |
| --- | --- | --- |
| [WDP / Facial Privacy Protection](https://github.com/parham1998/Facial-Privacy-Protection) | Teacher optimization, shared alignment/recognition utilities and original loss/CLIP integration | Upstream base `bd0a8e4`. No repository-wide license file was present in the supplied checkout; this release does not assign a new license to that code. |
| [Prompt-to-Prompt](https://github.com/google/prompt-to-prompt) | Attention-control lineage inherited through WDP | [Apache 2.0](third_party/licenses/Prompt-to-Prompt.txt); inherited code includes local adaptations. |
| [AMT-GAN](https://github.com/CGCL-codes/AMT-GAN) | Face-recognition definitions restored from its asset archive and evaluation resources | Available project notice: [MIT](third_party/licenses/AMT-GAN.txt). Existing source comments are preserved; datasets and weights are not redistributed. |
| [OpenAI CLIP](https://github.com/openai/CLIP) | `clip/`, retained for optional WDP makeup losses | [MIT](third_party/licenses/CLIP.txt). |
| [DiffAE](https://github.com/phizaz/diffae) and [FFHQ](https://github.com/NVlabs/ffhq-dataset) | Face-alignment lineage in `align.py` | Original source attribution comments and available [DiffAE](third_party/licenses/DiffAE.txt) / [FFHQ](third_party/licenses/FFHQ.txt) notices are preserved. |

Diffusers, PyTorch, Transformers, pretrained diffusion models and other external
dependencies remain subject to their respective terms. The license selection for
original FFPP contributions is intentionally left for the author in
[RELEASE_INFO.md](docs/RELEASE_INFO.md).
