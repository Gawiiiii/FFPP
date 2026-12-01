# Reproduction scope

The public source provides a runnable research workflow once external assets are
prepared. The manuscript's Tables 1–2 are included as reported evidence. Packaging
checks do not reproduce those benchmarks.

## Protocol

- Use disjoint training, validation, and test inputs. The manuscript states a
  6:2:2 split; exact sample lists and identity overlap information are unconfirmed.
- For each held-out recognizer, use only the other three as training/inference
  surrogates. The paper also discusses held-out target identities; the provided
  single-target example is not that cross-target experiment. Its training-target
  assignments require the author's split metadata.
- Use target photographs for protection and the independent same-identity test
  photographs for verification. PSR here measures impersonation/target-test
  acceptance, not top-k identification or generic identity removal.
- Keep source/target preparation, crop settings, diffusion checkpoint, DDIM
  schedule, cache contents, and student checkpoint consistent within a run.
- The quality script `evaluate_quality_fast.py` uses the inherited OpenCV metric
  convention. `evaluate_quality_protocol.py` is the alternative PyTorch
  implementation; do not merge their SSIM results without checking conventions.
- `evaluate_protocol_fid.py` uses ImageNet Torchvision Inception-v3 features,
  not the TensorFlow FID checkpoint used by some other FID implementations.

## Paper and local implementation

| Item | Supplied manuscript | Released implementation / remaining information |
| --- | --- | --- |
| Text embedding dimension | Section 3.2 states 768; Section 4.1 names SD 2 Base | Training infers the dimension from caches. Image inference reads it from the loaded text encoder (1024 for the local SD 2 Base). The author should reconcile this difference. |
| Training phases | 20 epochs control fitting; 15 epochs rollout + attention + refiner | `--stage 1 --version B`, then `--stage 3 --version E`. Stage 3 is the CLI name for the second paper phase. |
| Attention supervision | Included in the second phase | Requires cached attention. Use `--cache_attention` or the augmentation script. A cache without maps otherwise disables attention supervision. |
| Objective | Equation 12 lists five principal terms | Local training also exposes low-frequency and refiner terms. The README uses existing CLI defaults, not an independently verified paper checkpoint recipe. |
| Checkpoint selection | Exact selection metadata pending | `best.pt` uses mean training loss, with no validation-set selection loop. |
| Speed | Abstract approximately 20×; main-table 25.639 / 1.489 s | Main-table ratio is 17.21894. Image-input and cache-input timing cover different operations. |
| Average PSR | Printed 78.61% / 80.20% | Mean over the eight model/dataset cells, rounded to two decimals. |
| Sample counts | Subsets of CelebA-HQ and LADN | Exact split lists and the mapping from historical caches/checkpoints to every paper result remain blank. |

## Publication maintenance

- Replaced broken FR-definition symlinks with ordinary source files from AMT-GAN.
- Kept the original class/state-dict names for checkpoint compatibility.
- Made the default diffusion path repository-relative and use the loaded text
  encoder's shape for image-input student construction.
- Validate mutually exclusive image/cache inputs and the diffusion start step.
- Preserve source filename stems and reject duplicate stems before creating
  flat cache/output files; use the dataset's actual image paths for teacher input.
- Synchronize CUDA around per-image timing to include completed GPU work.
- Split optional dlib alignment dependencies from the main requirements, correct
  the OpenCV/regex package versions, and document the PyTorch wheel index.

## Validation

Run `python -m unittest discover -s tests -v` for CPU-only predictor, gradient,
checkpoint and input-loader checks. These use synthetic tensors rather than
private data or pretrained weights. `scripts/check_assets.py` reports missing
external resources. A release validation record is saved in
[validation.json](validation.json), including the environment actually tested.

Full teacher caching, full distillation, and dataset-level PSR/FID reproduction
must be run after filling the missing release metadata. No benchmark result is
inferred from the smoke tests.
