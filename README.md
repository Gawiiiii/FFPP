# 📍 FFPP

Official repository for the PyTorch implementation of **FFPP**.

> **Fast Facial Privacy Protection via Target-Conditioned Distillation**<br>
> **Jiawei Liu**<br>
> School of Computer Science, Wuhan University, China<br>
> **Accepted at PRICAI 2026**

| Resource | Link |
| --- | --- |
| Paper | <!-- TODO: paper URL --> |
| Pretrained FFPP checkpoints | <!-- TODO: checkpoint URL --> |
| Benchmark split files | <!-- TODO: split URL --> |

## 📝 Abstract

Diffusion models can protect facial privacy by generating realistic faces that mislead automatic face recognition systems. However, strong protection often requires expensive optimization of several diffusion controls for every input image. FFPP accelerates this process by distilling a WDP teacher into a target-conditioned student. A shared identity-direction encoder conditions a latent residual adapter and a low-rank null-text residual adapter, while an optional learned refiner improves the predicted latent. The student learns from cached teacher controls and differentiable rollouts through a frozen diffusion model, using identity and attention supervision. At inference, DDIM inversion, student control prediction, and frozen diffusion decoding replace per-image teacher optimization. Experiments on CelebA-HQ and LADN show competitive privacy protection and image quality with substantially reduced inference time.

<p align="center">
  <img src="docs/assets/framework.png" alt="FFPP: offline teacher, target-conditioned latent and null-text adapters, learned refiner, and frozen diffusion decoding" width="100%">
</p>

The student predicts **diffusion controls**, not a complete image in one diffusion step. With the default schedule, image-input inference uses 19 inversion U-Net calls followed by three denoising steps and VAE decoding.

## 👩🏻‍💻 Usage and Examples

The release includes teacher caching, student training, image-input inference, and verification/image-quality evaluation. Model weights and datasets are obtained separately. The commands below demonstrate one target/model fold; exact paper split files and checkpoint-to-result mappings remain to be supplied. See [reproduction notes](docs/REPRODUCIBILITY.md).

### Environment 🌏

```bash
git clone https://github.com/Gawiiiii/FFPP.git
cd FFPP
conda create -n ffpp python=3.10 -y
conda activate ffpp
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

The dependency specification follows the original research environment: PyTorch 2.2.1, Torchvision 0.17.1, Diffusers 0.9.0, and Transformers 4.30.0. A CUDA-capable GPU is recommended for the full pipeline. CPU smoke tests require no downloaded models:

```bash
python -m unittest discover -s tests -v
```

For raw-image alignment, also install a C++ compiler, CMake, and the optional dependency:

```bash
python -m pip install -r requirements-align.txt
```

### Prepare Models and Data 📂

**1. Face recognition models.** Obtain the pretrained models from the [AMT-GAN asset instructions](https://github.com/CGCL-codes/AMT-GAN#usage). Place these checkpoints under `assets/face_recognition_models/`. Compatible model definitions are included in this repository.

| Recognition model | CLI name | Checkpoint |
| --- | --- | --- |
| IRSE50 | `irse50` | `irse50.pth` |
| IR152 | `ir152` | `ir152.pth` |
| FaceNet | `facenet` | `facenet.pth` |
| MobileFace | `mobile_face` | `mobile_face.pth` |

**2. Diffusion model.** Prepare a complete Stable Diffusion 2 Base checkpoint in Hugging Face Diffusers format under `assets/stable-diffusion-2-base/`. It must contain `model_index.json` and the referenced tokenizer, scheduler, text encoder, VAE, and U-Net components. A standalone `.ckpt` or `.safetensors` file is not sufficient. All pipeline commands accept `--sd_model` for an alternative local directory.

**3. Datasets.** Obtain CelebA-HQ from the [AMT-GAN assets](https://github.com/CGCL-codes/AMT-GAN) and LADN from the [official LADN repository](https://github.com/wangguanzhi/LADN). Align raw images before protection:

```bash
python align.py --input_imgs_path assets/datasets/CelebA-HQ_raw --output_imgs_path assets/datasets/CelebA-HQ_aligned
python align.py --input_imgs_path assets/datasets/LADN_raw --output_imgs_path assets/datasets/LADN_aligned
```

The alignment script downloads dlib's landmark predictor on first use and writes 256 × 256 images. Check the output for failed detections. Organize selected images into separate `train/`, `val/`, and `test/` directories using the intended split. The manuscript describes a 6:2:2 split; the exact file lists are pending. Use flat folders with unique filename stems. Never train from the evaluation-image cache.

**4. Target and test images.** Use the reference images supplied in [WDP's assets](https://github.com/parham1998/Facial-Privacy-Protection/tree/main/assets):

| Target index | `assets/target_images/` | `assets/test_images/` |
| --- | --- | --- |
| `1` | `005869.jpg` | `008793.jpg` |
| `2` | `085807.jpg` | `047073.jpg` |
| `3` | `116481.jpg` | `055622.jpg` |
| `4` | `169284.jpg` | `166607.jpg` |

Each pair contains different photographs of the same identity. The target guides protection; the test image is reserved for verification. Keep their original resolution and filenames because the inherited protocol uses fixed target/test crop coordinates.

```text
assets/
├── datasets/
│   ├── CelebA-HQ/{train,val,test}/
│   └── LADN/{train,val,test}/
├── face_recognition_models/
│   ├── facenet.py / facenet.pth
│   ├── ir152.py / ir152.pth
│   └── irse.py / irse50.pth / mobile_face.pth
├── stable-diffusion-2-base/
│   ├── model_index.json
│   ├── scheduler/
│   ├── tokenizer/
│   ├── text_encoder/
│   ├── unet/
│   └── vae/                         # plus any components referenced by model_index.json
├── target_images/
└── test_images/
```

Check the prepared assets without loading model weights:

```bash
python scripts/check_assets.py --sd_model assets/stable-diffusion-2-base --source_dir assets/datasets/CelebA-HQ/train
```

### Train the Student 🧑🏻‍🏫

The following example uses target `2`, with MobileFace held out and IR152, FaceNet, and IRSE50 as surrogates. Keep the target, surrogate set, and diffusion model consistent across caching, training, and inference. This example demonstrates the code path; it does not implement a held-out-target benchmark split.

**1. Cache the offline WDP teacher.** Include attention maps for the subsequent attention loss:

```bash
python cache_teacher_outputs.py \
  --source_dir assets/datasets/CelebA-HQ/train \
  --cache_dir outputs/teacher/target_2/holdout_mobile_face/cache \
  --sd_model assets/stable-diffusion-2-base \
  --target_choice 2 --test_model_name mobile_face \
  --surrogate_model_names ir152 facenet irse50 \
  --diffusion_steps 20 --start_step 17 \
  --null_optimization_steps 20 --prot_steps 35 --cache_attention
```

**2. Learn latent and null-text residuals** for 20 epochs:

```bash
python train_student_wdp.py \
  --cache_dir outputs/teacher/target_2/holdout_mobile_face/cache \
  --output_dir outputs/train/target_2/holdout_mobile_face/phase1 \
  --target_choice 2 --stage 1 --version B --epochs 20 \
  --batch_size 1 --lr 1e-4 --weight_decay 1e-4 --rollout_every 0
```

**3. Enable frozen-diffusion rollout supervision and the refiner** for 15 epochs. Replace `<phase1-run>` with the timestamped directory printed by the previous command. The second paper phase is named `--stage 3` in the inherited CLI:

```bash
python train_student_wdp.py \
  --cache_dir outputs/teacher/target_2/holdout_mobile_face/cache \
  --output_dir outputs/train/target_2/holdout_mobile_face/phase2 \
  --resume 'outputs/train/target_2/holdout_mobile_face/phase1/<phase1-run>/best.pt' \
  --sd_model assets/stable-diffusion-2-base \
  --target_choice 2 --test_model_name mobile_face \
  --surrogate_model_names ir152 facenet irse50 \
  --stage 3 --version E --epochs 15 --batch_size 1 \
  --lr 1e-4 --weight_decay 1e-4 --rollout_every 4
```

Each run writes `best.pt`, `last.pt`, and CSV loss logs. `best.pt` is selected by mean **training loss** in this implementation. Paper-exact loss weights and validation selection metadata can be filled in the [release information](docs/RELEASE_INFO.md).

### Generate Protected Images 🏃🏻‍♀️

Replace `<phase2-run>` with your trained run directory:

```bash
python generate_student_outputs.py \
  --checkpoint 'outputs/train/target_2/holdout_mobile_face/phase2/<phase2-run>/best.pt' \
  --source_dir assets/datasets/CelebA-HQ/test \
  --output_dir outputs/eval/target_2/holdout_mobile_face/protected_images/mobile_face/2 \
  --sd_model assets/stable-diffusion-2-base \
  --target_choice 2 --fr_models ir152 facenet irse50 \
  --version E --num_refine_steps 2 --diffusion_steps 20 --start_step 17 \
  --delta_z_scale 1 --delta_phi_scale 1 --refiner_scale 1
```

Inference writes protected PNGs and `generation_times.csv`. The `--source_dir` path performs image inversion, feature extraction, prediction, and decoding. The alternative `--cache_dir` entry skips inversion and feature extraction, so its timing is not comparable to image-input inference. Setup, model loading, and PNG writing are outside the per-image timer.

### Evaluate Protection and Image Quality 🧮

For the example fold:

```bash
python evaluate_baseline_verification_protocol.py \
  --run_root outputs/eval --targets 2 --fr_models mobile_face
python evaluate_quality_fast.py \
  --run_root outputs/eval --source_dir assets/datasets/CelebA-HQ/test \
  --targets 2 --fr_models mobile_face
python evaluate_protocol_fid.py \
  --run_root outputs/eval --reference_dir assets/datasets/CelebA-HQ/test \
  --targets 2 --fr_models mobile_face
python summarize_protocol_run.py --run_root outputs/eval
```

PSR uses target-test verification on the held-out recognizer, with the inherited FAR = 0.01 thresholds. The quality evaluator computes paired MSE, PSNR, and SSIM. FID uses this repository's Torchvision Inception-v3 implementation; values are not interchangeable with other FID packages. Inception weights are downloaded on first use. Full evaluation repeats the workflow over the four targets and four held-out models, using the corresponding three surrogates for each fold.

### Code Structure

| Component | Entry point |
| --- | --- |
| Teacher optimization and caching | `adversarial_optimization.py`, `cache_teacher_outputs.py` |
| Target encoder, latent/null-text adapters, refiner | `models/student_wdp.py` |
| Control, identity, attention, and auxiliary losses | `losses/student_wdp_losses.py` |
| Two-phase student training | `train_student_wdp.py` |
| Image/cache inference | `generate_student_outputs.py` |
| Attention capture / cache augmentation | `utils/attention_capture.py`, `scripts/augment_teacher_cache_attention.py` |
| Verification and quality | `evaluate_baseline_verification_protocol.py`, `evaluate_quality_fast.py`, `evaluate_protocol_fid.py` |

The `WDPStudent` class and `*_wdp.py` filenames are retained for compatibility with existing experiments and checkpoints. They implement the FFPP student distilled from the WDP teacher. See the [code selection map](docs/CODE_MAP.md) for the publication scope.

## 📊 Results

The following values are transcribed from the supplied FFPP manuscript, Tables 1 and 2. They are paper-reported results, not newly reproduced by the repository packaging checks. Full source tables are provided under [docs/results](docs/results).

### Black-box Face Verification

PSR (%), evaluated with one held-out recognizer and three surrogate recognizers:

| Dataset | IRSE50 | IR152 | FaceNet | MobileFace |
| --- | ---: | ---: | ---: | ---: |
| CelebA-HQ | 87.83 | 63.21 | 55.46 | 91.58 |
| LADN | 95.82 | 70.42 | 66.74 | 97.81 |

### Protection, Image Quality, and Efficiency

| Method | Reported average PSR ↑ | PSNR ↑ | SSIM ↑ | FID ↓ | Time / image ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| WDP teacher | 80.20% | 27.7223 | 0.8393 | 15.3212 | 25.639 s |
| FFPP | 78.61% | 28.2870 | 0.8481 | 17.9113 | 1.489 s |

The main-table runtimes imply **17.22× acceleration** on the reported RTX 4090 setup, with a 1.59 percentage-point difference in average PSR. The abstract's approximately 20× statement uses coarser wording. Average PSR is the mean over the eight dataset/model cells. See [reproduction notes](docs/REPRODUCIBILITY.md) for remaining paper/code differences.

## 🙋🏻‍♀️ Citation

If FFPP contributes to your research, please cite the paper when its bibliographic entry becomes available.

<!-- TODO: Add the confirmed BibTeX entry here. Intentionally left blank. -->

## 🤝 Acknowledgements

Our teacher implementation builds on [WDP / Facial Privacy Protection](https://github.com/parham1998/Facial-Privacy-Protection) and [Prompt-to-Prompt](https://github.com/google/prompt-to-prompt). We thank [AMT-GAN](https://github.com/CGCL-codes/AMT-GAN) for the recognition resources and evaluation protocol, [Hugging Face Diffusers](https://github.com/huggingface/diffusers) for the diffusion implementation, and [OpenAI CLIP](https://github.com/openai/CLIP) for the retained optional teacher dependency. The README organization follows [FADIM](https://github.com/mango2steen/FADIM).

Third-party provenance and available license notices are recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Unconfirmed release fields are left blank in [docs/RELEASE_INFO.md](docs/RELEASE_INFO.md).
