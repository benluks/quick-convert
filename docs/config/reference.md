# Configuration reference

See [optional dependency planning](dependencies.md) for deriving installation
requirements from a composed run.

Quick Convert installs its Hydra tree under `quick_convert/configs/`. A file in `run/` is an executable composition root rather than a separate kind of Python object.

## CLI resolution

| Invocation | Selected run config |
|---|---|
| `quick-convert train_vq_asr_librispeech` | `run/train_vq_asr_librispeech.yaml` |
| `train vq_asr_librispeech` | `run/train_vq_asr_librispeech.yaml` |
| `precompute tokens_librispeech` | `run/precompute_tokens_librispeech.yaml` |
| `evaluate asr_librispeech` | `run/eval_asr_librispeech.yaml` |
| `convert knnvc_clac` | `run/convert_knnvc_clac.yaml` |
| `quick-convert convert_reference_manifest` | `run/convert_reference_manifest.yaml` |

The universal command uses the full stem. A verb command prefixes its alias with `train_`, `precompute_`, `eval_`, or `convert_`.

Reference conversion presets and target overrides are described in the
[conversion guide](../guides/voice-conversion.md); output identity and resume
rules are in [conversion outputs](../guides/conversion-outputs.md).

## Composition slots

Run configs commonly select objects into named slots:

- `pipeline`: workflow orchestration;
- `system`: inference-ready task object;
- `trainer`: training backend and module;
- `source_dataset`: dataset used to derive or precompute resources;
- `train_dataset` and `val_dataset`: manifest-backed training inputs;
- `feature_extractor`: component used by precomputation.

The slot name matters because interpolations and instantiated constructor arguments refer to it. Prefer explicit names over deeply nested generic containers.

For example, the VQ-ASR run selects its dependencies with:

```yaml
defaults:
  - /global: default
  - /pipeline: training
  - /trainer: vq_asr
  - /system/vq_asr@system: w2vbert_conformer
  - /dataset@train_dataset: manifest
  - /dataset@val_dataset: manifest
  - /dataset@source_dataset: librispeech
  - _self_
```

`@system` places the selected config in the top-level `system` slot. `_target_`
identifies the Python class; interpolations such as `${system}` pass that object
configuration into the trainer or pipeline. Defaults are applied in order, with
`_self_` placing this run's own overrides last. Follow these defaults and then
inspect interpolations to trace the assembled object graph.

The SSL reconstruction CAMPPlus prefix runs use one recipe per decoder family,
`recipe/sslr_dit_campp_prefix.yaml` or `recipe/sslr_cmdiff_campp_prefix.yaml`.
Both reuse manifest training and the same frame-speaker conditioning. Each run
selects its content encoder at `components/encoders/content@system.online_encoders.content`
and supplies its own layer fusion or checkpoint-specific capabilities. Run names
and output directories are preserved. The system choices for the prefix runs
are `dit_cosyvoice` and `cmdiff_cosyvoice`, respectively. Causal masked diffusion
presets retain their `_cfs` manifest suffix through `data_file_suffix`.

The W2V-BERT DiT stream presets share `recipe/sslr_w2vbert_dit_streams.yaml`.
The DAC and SpeechTokenizer LibriSpeech precompute presets share
`recipe/librispeech_codec_precompute.yaml` and select their encoders and output
paths in their respective run files.

## Overrides

Hydra overrides use dotted paths:

```bash
uv run train vq_asr_librispeech \
    data_root=/data \
    out_root=/scratch/quick-convert \
    device=cuda \
    trainer.train_dataloader_kwargs.batch_size=16
```

Quote shell-sensitive lists and strings. Use `HYDRA_FULL_ERROR=1` when debugging a composition or instantiation failure.

## Learning-rate duration

The `adamw_cosine` optimizer preset uses `T_max: auto`. Training supplies
Lightning's estimated optimizer-step budget, accounting for accumulation and
the configured training limits. Automatic cosine decay uses the remaining
steps after warmup and stays at `eta_min` after its duration ends.

```yaml
trainer:
  module:
    optimization:
      warmup:
        steps: 0.05
      lr_scheduler_kwargs:
        T_max: auto
        eta_min: 1e-6
```

An integer warmup duration means an absolute number of steps; a floating-point
duration in `(0, 1]` means a fraction of total optimizer steps. Automatic cosine
requires a finite positive training budget, step-based scheduling with frequency
one, and enough steps remaining after warmup. Numeric `T_max` overrides retain
PyTorch's existing cosine behavior. Resume restores the saved scheduler duration;
extending the run does not automatically stretch an existing checkpoint's schedule.


## Adding a run

1. Reuse existing config groups where possible.
2. Put the composition root in `quick_convert/configs/run/`.
3. Use a verb prefix so the corresponding CLI alias can discover it.
4. Keep the task model at top-level `system` when the workflow has one.
5. Add the run to tests by relying on the existing all-run composition check.
6. Confirm the run is present in an installed wheel and in `quick-convert --help`.


## Trainable online encoders

SSL reconstruction and VQ-ASR systems freeze online encoders by default. Select
roles explicitly to allow downstream losses to update them:

```yaml
system:
  trainable_online_encoders: [content]
```

For an existing reconstruction run, use the Hydra override
`'+system.trainable_online_encoders=[content]'`. WavLM and W2V-BERT support
autograd through their online forwards. Other backends must also support
autograd; selecting a role cannot bypass a backend's internal inference context.
Precomputed batch resources take precedence and remain detached, so omit cached
content resources when fine-tuning the online content encoder. Encoder parameters
are registered on the system and included by the training module's optimizer.

For `WavLMContentEncoder`, `apply_final_layer_norm` defaults to `true` and
preserves the Transformers hidden states. Set it to `false` when selecting
the final layer of a pre-norm WavLM model to return the final transformer
block output. For WavLM-Large this is layer 24. The feature metadata
identifies the pre-norm representation so it can be distinguished in caches.
This option controls layer extraction. Checkpoint selection and waveform
padding are separate settings.

### Fitted transformations and checkpoint resume

`FitPipeline(dataset, transform, out_path, resources=None)` fits and persists plain
state. `resources` selects loaded named values in order; omitting it passes samples.
`Indexer` accepts `state_path` to restore a fixed label mapping.
See the [fitting guide](../guides/fitting.md) for canonical run configurations.

`trainer.ckpt_path` resumes a training checkpoint and restores the saved W&B run
identity when logger configuration has no explicit run ID. Legacy
`trainer_kwargs.ckpt_path` remains accepted; configuring both raises an error.

Disabling training logging selects a no-op media logger, including qualitative validation logging.

### Run seeds and compilation

The optional top-level `seed` is an integer in `[0, 2**32)`. The runner seeds
Python, NumPy, and PyTorch before constructing the pipeline. Omit it to retain
the environment's current random state. Use `+seed=17` when a run does not
already declare the field.

`trainer.compile.targets` accepts module attributes or dotted paths, such as
`[system.decoder]`. Compilation replaces the selected module on its owning
module. Training config files and external logger initialization belong to
rank zero during distributed preparation.

EMA RVQ commitment loss is computed in projected codebook space for masked,
unmasked, and top-k inputs. With cosine quantization, that space is normalized;
old runs that relied on the masked loss using unnormalized input may need their
commitment weight retuned.

### Saved inference systems

New standard training checkpoints embed the resolved top-level `system`
composition as `quick_convert_inference` metadata. The training pipeline
supplies it through the backend's `configure_inference(config)` hook.
Training-only runs without a system do not attach this metadata.

`quick_convert.inference.load_inference_system(source, checkpoint=None,
config=None, map_location="cpu", strict=True)` accepts a run directory,
checkpoint file or exported artifact. Run directories default to
`checkpoints/last.ckpt`; explicit `config` overrides embedded composition.
Artifact sources reject checkpoint/config overrides. See the
[inference guide](../guides/inference.md) for legacy configuration discovery,
export, and Python examples.

### Reconstruction timing and diagnostics

W2V-BERT reconstruction runs set dataset `target_sr` from the content encoder's
`SAMPLE_RATE` and derive flow timing from `FRAME_HZ`. `${frame_ratio:50,25}`
resolves to `2`; noninteger, nonpositive and nonfinite rates are rejected.
For other mel clocks, update the system wiring to the actual vocoder contract.

W2V-BERT batches filterbank preprocessing by default for supported CUDA input.
The encoder uses the Transformers processor for CPU inputs and unsupported
processor settings. Set `+system.online_encoders.content.cuda_filterbank=false`
to use the Transformers processor on CUDA.
`+system.online_encoders.content.model_fp32=true` disables autocast for the
W2V-BERT forward in mixed-precision runs with FP32 model weights.

The CFM decoder uses the first-party `UpsampleConformerEncoder`, whose
`upsample_factor` follows `token_mel_ratio`. Preset second-stack and lookahead
settings explicitly preserve the previous decoder architecture. See the
[encoder guide](../components/upsample-conformer.md).

`trainer.compile.targets=[system.decoder.flow]` compiles the owned flow.
`trainer.module.enable_grad_norm_logging=false` disables gradient norms;
layer-fusion and masked quantizer-usage diagnostics remain available at the
training module's 1,000-step logging cadence.

S3Tokenizer V3 uses batched FP32 mel extraction on CUDA by default.
The encoder and quantizer continue to use the run's precision.
Set `+system.online_encoders.content.batched_mels=false` to retain the serial
frontend when exact compatibility with existing tokens matters.

### Reference and prefix conditioning

CosyVoice CAMPPlus defaults to `backend=auto`, which uses PyTorch on CUDA and
ONNX on other devices. The PyTorch backend adapts the CosyVoice CAMPlus ONNX
checkpoint at load time and batches FP32 filterbanks and inference using each
clip's valid length for context pooling, statistics and prefix alignment.
To select a backend explicitly, set
`+system.online_encoders.speaker.backend=onnx` for pooled embeddings or
`+system.online_encoders.frame_speaker.backend=onnx` for prefix frames.
Both settings also accept `torch`.

`decoder.stream_conditioning` composes `StreamConditioning` with ordered named
dimensions. Its packed width is the sum of those dimensions plus one
availability channel per stream; the estimator's `cond_dim` must match.
`prefix_fraction`, `context_mask_fraction` and `stream_drop_probability` control
prefix visibility during training. `stream_inference_steps` is a positive
integer controlling named-stream sampling.

Stream resources use the mel clock and explicit valid lengths. The reserved
`mel` stream is extracted by the decoder. Online contextual encoders use
`encode_prefixes` to crop audio before encoding. A null speaker encoder disables
the global speaker resource when the estimator has `spk_dim: null`; explicitly
trainable content encoders remain supported.

`SameSpeakerReferenceProvider(manifest_path, speaker_column="spkid", seed=0)`
attaches `reference_path` without loading its audio. Set `kind="audio"` and
optionally `sample_rate=16000` to let dataset resource loading and collation
produce an audio batch; include `reference_path` in dataset `load`. `SpeechPromptBuilder`
assembles an exact active-speech duration without changing caller audio or
random state. See the [reference-conditioning guide](../guides/reference-conditioning.md)
for executable presets and Python examples.

The [PSST1 guide](../components/psst1.md) covers generated voices and its speaker-flow training recipe.
