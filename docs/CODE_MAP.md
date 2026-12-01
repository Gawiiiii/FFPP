# FFPP code selection

This release was extracted from the working Facial-Privacy-Protection project.
The upstream WDP Git base was `bd0a8e4`; the FFPP additions existed in the local
working tree. The source project and its experiment artifacts remain unchanged.
[source_manifest.json](source_manifest.json) records pre-cleanup hashes.

| Role | Selected files | Reason |
| --- | --- | --- |
| FFPP predictor | `models/student_wdp.py`, `models/__init__.py` | Target direction encoder, FiLM latent adapter, low-rank null-text adapter, learned latent refiner, module ablations |
| FFPP objectives | `losses/` | Latent/null-text fitting, target recognition, teacher displacement, attention alignment, low-frequency and refiner losses |
| Distillation | `train_student_wdp.py` | Cache loading, phase configuration, frozen rollout, checkpointing |
| FFPP inference | `generate_student_outputs.py` | Image inversion, recognition conditions, student prediction, frozen decoding; cache-input diagnostic path |
| Teacher | `cache_teacher_outputs.py`, `adversarial_optimization.py`, `attention_control.py` | WDP teacher controls and image/attention targets needed for distillation |
| Shared utilities | `dataset.py`, `utils/`, `align.py` | Input loading, recognition resources, reference images, attention capture, runtime monitoring and alignment |
| Evaluation | `evaluate_baseline_verification_protocol.py`, `evaluate_quality_fast.py`, `evaluate_quality_protocol.py`, `evaluate_protocol_fid.py`, `summarize_protocol_run.py` | Held-out recognition and image-quality protocol |
| Cache maintenance | `scripts/augment_teacher_cache_attention.py` | Add teacher attention to existing caches |
| Recognition definitions | `assets/face_recognition_models/` | Restored from the locally available AMT-GAN assets, replacing broken external symlinks |
| Teacher support | `criteria/`, `clip/` | Existing WDP loss dependencies; makeup/CLIP is optional and is not an FFPP contribution |
| Manuscript assets | `docs/assets/framework.png`, `docs/results/` | Method Figure 2 and Tables 1–2 from the supplied manuscript |

Excluded: dataset images, recognition/diffusion/student weights, teacher caches,
generated faces and experiment output folders, logs, presentation bundles,
archived code copies, graduation quantization plans, machine-specific scheduling
and recovery scripts, ad-hoc result-search scripts, and the original WDP-only
`main.py` / test entry points. They are not needed for this documented FFPP workflow.

Publication maintenance keeps the student architecture and loss formulas intact.
It adds portable asset defaults, dependency corrections, tests, documentation and
third-party notices, with small loader/input-validation fixes recorded in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).
