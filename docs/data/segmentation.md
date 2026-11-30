# Segmentation

Segmentation changes the logical dataset rows before sampling or waveform loading.
A policy implements `build(rows)` and returns metadata intervals referencing
the original audio files. No new audio files are written. Sampling subsequently
groups those intervals into batches; it does not choose segment boundaries.

## Fixed duration

```yaml
dataset:
  segmentation:
    _target_: quick_convert.data.segmentation.FixedDurationSegmentation
    duration: 3.0
    min_duration: 1.0
    drop_remainder: false
```

By default, fixed segmentation retains the final short interval. If
`min_duration` is positive and the tail is shorter than that minimum, the
policy redistributes the recording into equally sized intervals. The minimum
is not guaranteed when it conflicts with retaining audio and the upper bound.
With `drop_remainder: true`, only full-duration intervals are retained;
`min_duration` does not affect this mode. Short recordings can disappear.

Fixed segmentation accepts existing source intervals. Segment IDs include an
ordinal suffix and are not unique across different segmentation configurations:
use separate feature-cache namespaces for different policies.

## Word-aligned segmentation

The generic alignment provider maps original utterance IDs to ordered word
intervals in seconds. A JSONL manifest has one object per utterance:

```json
{"id":"example-001","words":[{"word":"hello","start":0.1,"end":0.6},{"word":"world","start":0.8,"end":1.3}]}
```

`ManifestAlignmentProvider` accepts a path or list of paths to local JSONL
or Parquet files. Parquet requires pyarrow (for example, `uv run --with pyarrow ...`).
Only ID and word columns are read. Field names are configurable through
`id_field`, `words_field`, `word_field`, `start_field`, and `end_field`.
Duplicate IDs, missing alignments and invalid intervals fail explicitly.
The provider loads alignment metadata into memory. Dataset-specific field
mappings belong in YAML, not dataset subclasses.

```yaml
dataset:
  segmentation:
    _target_: quick_convert.data.segmentation.aligned.AlignmentAwareSegmentation
    target_duration: 1.5
    min_duration: 0.75
    max_duration: 2.25
    on_infeasible: relax
    alignment_provider:
      _target_: quick_convert.data.segmentation.alignments.ManifestAlignmentProvider
      paths: data/alignments/train-clean-100.jsonl
```

The supplied `segmentation/librispeech_mfa.yaml` config is another composition
of these generic classes. The alignment IDs must match the dataset's original
utterance IDs; times must be relative to the original recording.

Candidate cuts are the recording endpoints and midpoints between consecutive
words. Dynamic programming first seeks a complete partition satisfying the
minimum and maximum, minimizing squared relative deviation from the target
duration with a reward for pauses (`pause_weight`, default 0.1).

When no complete feasible partition exists:

| on_infeasible | Behavior |
| --- | --- |
| error | Raise an exception identifying the utterance. |
| relax (default) | Retain all audio, penalizing squared relative bound violations with weight 100. |
| drop | Minimize discarded duration first, then the relaxed partition cost; discard violating intervals. |

Drop can retain no segments from an individual utterance. It is not equivalent
to filtering the relaxed partition. Neither fallback introduces new candidate
cuts inside words. Guarantees depend on alignment accuracy; missing or malformed
alignments are not repaired by these policies.

Aligned segmentation requires original, unsegmented rows. Both policies reject
existing attached resources; dataset-level resource providers are also
incompatible with segmentation. Transcripts and cached features are not
automatically sliced. Segment rows retain source paths, bounds and parent IDs.
Both policies accept an optional `duration_cache` path for metadata scans.

## Metadata-only benchmarks

Compare original utterances, fixed intervals and arbitrary named policies
without decoding waveforms or training a model:

```bash
uv run quick-convert benchmark_segmentation_librispeech \
  root=/path/to/LibriSpeech \
  'pipeline.durations=[1.5,3]' \
  '+pipeline.policies.relax_1_5s={_target_:quick_convert.data.segmentation.aligned.AlignmentAwareSegmentation,target_duration:1.5,min_duration:0.75,max_duration:2.25,on_infeasible:relax,alignment_provider:{_target_:quick_convert.data.segmentation.alignments.ManifestAlignmentProvider,paths:data/alignments/train-clean-100.jsonl}}' \
  '+pipeline.policies.drop_1_5s={_target_:quick_convert.data.segmentation.aligned.AlignmentAwareSegmentation,target_duration:1.5,min_duration:0.75,max_duration:2.25,on_infeasible:drop,alignment_provider:{_target_:quick_convert.data.segmentation.alignments.ManifestAlignmentProvider,paths:data/alignments/train-clean-100.jsonl}}' \
  pipeline.output=outputs/benchmarks/segmentation/aligned_comparison.json
```

Use `pipeline.durations=[]` to omit fixed-duration sweeps. The original
baseline is always included. Named policies must have distinct names.
The run config defaults to train-clean-100, three seeds and random,
length-aware fixed-size and hybrid-budget batching strategies.

The report compares retained duration, example count, duration percentiles,
intrinsic attention cost (sum of squared durations), padded attention cost,
padding and batch statistics. These are metadata estimates, not measured GPU
throughput or reconstruction quality. See [Training throughput](training_throughput.md)
for actual timing.

### Violation audit

For each relax or drop policy the benchmark writes a JSONL manifest next to
the report, even when empty. For example:

- `aligned_comparison.relax_1_5s.violations.jsonl`
- `aligned_comparison.drop_1_5s.violations.jsonl`

Each record describes one violating interval: `parent_utt_id`, source
`path`, `start`, `end`, `duration`, `violation` (below_minimum or
above_maximum), `violation_seconds`, `action` (retained or dropped),
and overlapping `words`. All times are in seconds.

The report's `alignment_constraints` object includes fallback counts
(`relaxed_utterances` and `relaxed_fraction`, also used for drop),
discarded utterances, largest violation, violating and discarded audio
seconds, separate short/long duration distributions, and the manifest path.
`retention_without_violations` is one minus violating seconds divided by
original audio seconds: for relax it estimates retention after filtering,
and for drop it describes the optimized retained fraction.

An entirely discarded utterance is represented by its dropped intervals.
A benchmark with no retained rows anywhere is not currently verified.
Manifests are benchmark outputs, not automatically written by ordinary
training dataset construction. The policy exposes its latest build's
`violations` in Python. Keep audit outputs with experiment records; they
contain source paths and transcript words and may be sensitive.
