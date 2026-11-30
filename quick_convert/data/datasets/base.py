from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Literal

from torch.utils.data import DataLoader, Dataset

from quick_convert.utils.paths import TemplateFormatter

from quick_convert.utils.audio import get_supported_formats
from ..resources import BaseResourceProvider, ResourceCollection, ResourceRef, load_resource
from ..sampling import DistributedBatchSampler, SamplingPolicy
from ..segmentation import SegmentationPolicy
from ..types import AudioBatch, AudioSample, MetadataBatch, MetadataSample


class BaseDataset(Dataset):
    """Discover audio and attach lazily loaded named resources.

    Exactly one of ``root``, ``paths``, or ``rows`` selects the dataset
    source. Directory-backed datasets recursively discover supported audio
    files. Path-backed datasets use only existing files, and row-backed
    datasets preserve caller-supplied metadata.

    Audio and sidecar values are loaded on access only when selected by
    ``load``. Samples remain immutable; loading returns a new
    :class:`~quick_convert.data.AudioSample`.

    Args:
        root: Root directory to scan. When ``splits`` is provided, each split
            is interpreted as a child directory of this root.
        splits: Optional split directory names.
        file_format: One extension or an iterable of extensions, with or
            without leading dots. ``None`` accepts every supported format.
        paths: Explicit audio paths. Missing paths and directories are ignored.
        rows: Existing metadata rows to expose through the dataset.
        load: Values to materialize in :meth:`__getitem__`. Use ``False`` for
            metadata only, a list such as ``["audio", "content"]`` for a
            selection, or ``True``/``"all"`` for audio and every resource.
        target_sr: Optional sample rate used when loading audio.
        convert_to_mono: Downmix loaded audio to one channel.
        utt_id_template: Template used to derive utterance IDs from ``path``.
        get_utt_id_fn: Callable alternative to ``utt_id_template``.
        pattern: Glob pattern applied during directory discovery.
        exclude_patterns: Filename or full-path glob patterns to exclude.
        resource_providers: Providers that attach named resources to samples.
        sort_key: Template used to sort discovered rows. Set to ``None`` only
            when supplying ``rows``, whose order is preserved.
        max_length: Optional fixed waveform length used by collation. It must
            not be shorter than any loaded waveform.

    Raises:
        ValueError: If the source selection or an audio format is invalid.
        FileNotFoundError: If ``root`` or a requested split does not exist.
        NotADirectoryError: If ``root`` or a requested split is not a directory.
    """

    VALID_FORMATS = get_supported_formats()

    def __init__(
        self,
        root: str | Path | None = None,
        splits: Iterable[str] | None = None,
        file_format: str | Iterable[str] | None = None,
        paths: Iterable[str | Path] | None = None,
        rows: Iterable[MetadataSample] | None = None,
        load: bool | list[str] | Literal["all"] | None = False,
        target_sr: int | None = None,
        convert_to_mono: bool = True,
        utt_id_template: str | None = None,
        get_utt_id_fn: Callable[[Path], str] | None = None,
        pattern: str | None = None,
        exclude_patterns: Iterable[str] | None = None,
        resource_providers: Iterable[BaseResourceProvider] | None = None,
        sort_key: str | None = "{row.path}",
        # length to extend collated audio files to beyond the maximum sample length. This is used in
        # cudnn benchmark where all batches must have the same shape. Expressed in number of samples after resampling
        max_length: int | None = None,
        segmentation: SegmentationPolicy | None = None,
        **kwargs,
    ):
        sources = [
            root is not None,
            paths is not None,
            rows is not None,
        ]

        if sum(sources) != 1:
            raise ValueError(
                f"Provide exactly one of `root`, `paths`, or `rows`. Got root={root}, paths={paths}, rows={rows}."
            )

        self.file_formats = self._normalize_and_validate_format(file_format)
        self.splits = list(splits) if splits is not None else None
        self.convert_to_mono = convert_to_mono

        # for determining utterance ID
        self.utt_id_template = utt_id_template
        self.get_utt_id_fn = get_utt_id_fn

        self.target_sr = target_sr
        self.root = Path(root) if root is not None else None

        self.pattern = pattern or "*"
        self.exclude_patterns = exclude_patterns or []
        self.resource_providers = list(resource_providers or [])

        self.load_all_resources = load is True or load == "all"
        self.load = self._normalize_load(load)
        self.max_length = max_length

        if segmentation is not None and self.resource_providers:
            raise ValueError("Segmentation with resource providers requires explicit resource slicing.")

        if rows is not None:
            self.rows = segmentation.build(list(rows)) if segmentation is not None else rows
            return

        elif paths is not None:
            rows = []
            files = [Path(p) for p in paths if Path(p).is_file()]
            for p in files:
                rows.append(
                    MetadataSample(
                        utt_id=self.get_utt_id(p),
                        path=p,
                    )
                )
        else:
            if not self.root.exists():
                raise FileNotFoundError(f"Directory does not exist: {self.root}")
            if not self.root.is_dir():
                raise NotADirectoryError(f"Expected a directory: {self.root}")

            if self.splits is None:
                search_roots = [(None, self.root)]
            else:
                search_roots = []
                for split in self.splits:
                    split_root = self.root / split
                    if not split_root.exists():
                        raise FileNotFoundError(f"Split directory does not exist: {split_root}")
                    if not split_root.is_dir():
                        raise NotADirectoryError(f"Expected a directory: {split_root}")
                    search_roots.append((split, split_root))

            file_formats = self.file_formats if self.file_formats is not None else self.VALID_FORMATS
            rows = []
            for split, search_root in search_roots:
                for p in search_root.rglob(self.pattern):
                    if not p.is_file():
                        continue
                    if self._is_excluded(p):
                        continue
                    if p.suffix.lower().lstrip(".") not in file_formats:
                        continue
                    rows.append(
                        MetadataSample(
                            utt_id=self.get_utt_id(p),
                            path=p,
                            split=split,
                        )
                    )

        self.sort_key = sort_key
        self.rows = sorted(rows, key=lambda row: TemplateFormatter.format_str(sort_key, row=row))
        if segmentation is not None:
            self.rows = segmentation.build(self.rows)

    @classmethod
    def _normalize_and_validate_format(cls, file_format: str | Iterable[str] | None) -> set[str] | None:
        if file_format is None:
            return None

        if isinstance(file_format, str):
            formats = [file_format]
        else:
            formats = list(file_format)

        normalized = set()
        for fmt in formats:
            fmt = fmt.lower().strip().lstrip(".")
            if fmt not in cls.VALID_FORMATS:
                valid = ", ".join(sorted(cls.VALID_FORMATS))
                raise ValueError(f"Invalid audio format: {fmt!r}. Valid formats are: {valid}")
            normalized.add(fmt)

        return normalized

    def _normalize_load(self, load: bool | list[str] | Literal["all"] | None) -> bool | set[str]:
        if load is None or load is False:
            return []

        if load is True or load == "all":
            return {"audio"}.union({provider.name for provider in self.resource_providers})

        if isinstance(load, str):
            return {load}

        return set(load)

    def _should_load(self, ref: ResourceRef | Literal["audio"]) -> bool:
        if getattr(ref, "value", None) is not None:
            return False
        if self.load_all_resources:
            return True
        name = "audio" if ref == "audio" else ref.name
        return name in self.load

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> AudioSample:
        sample = self.rows[idx]

        if self._should_load("audio"):
            sample = self.load_sample(sample)

        resource_refs = list(sample.resources) + [provider(sample) for provider in self.resource_providers]
        resources = ResourceCollection.from_refs(
            load_resource(ref) if self._should_load(ref) else ref for ref in resource_refs
        )

        return replace(sample, resources=resources)

    def _is_excluded(self, path: Path) -> bool:
        return any(fnmatch(path.name, pattern) or fnmatch(str(path), pattern) for pattern in self.exclude_patterns)

    def get_utt_id(self, path: Path) -> str:
        """Derive an utterance ID for ``path`` using the configured strategy."""
        if self.get_utt_id_fn is not None:
            return self.get_utt_id_fn(path)

        elif self.utt_id_template is not None:
            return TemplateFormatter.format_str(
                self.utt_id_template,
                path=path,
            )
        else:
            raise RuntimeError(
                f"No method for determining utt_id. Please provide either `utt_id_template` or `get_utt_id_fn` when initializing {type(self).__name__}."
            )

    def load_sample(self, sample: MetadataSample) -> AudioSample:
        """Return ``sample`` with audio loaded under this dataset's settings."""
        return AudioSample(
            utt_id=sample.utt_id,
            path=sample.path,
            split=sample.split,
            resources=sample.resources,
            start=sample.start,
            end=sample.end,
            parent_utt_id=sample.parent_utt_id,
        ).load_audio(target_sr=self.target_sr, mono=self.convert_to_mono)

    def _collate_dicts(self, batch: list[AudioSample], property="resources") -> dict[str, list[Any]]:
        return {
            key: [d.get(key) for d in (getattr(item, property) or {} for item in batch)]
            for key in {k for item in batch for k in (getattr(item, property) or {})}
        }

    def collate_fn(self, batch: list[AudioSample]) -> MetadataBatch | AudioBatch:
        """Collate samples, padding audio and sequential resources in time."""
        return AudioBatch.from_samples(batch, max_length=self.max_length)

    def make_dataloader(
        self,
        batch_size: int = 1,
        shuffle: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
        batch_sampler=None,
        sampling: SamplingPolicy | None = None,
        distributed: tuple[int, int] | None = None,
        **kwargs,
    ) -> DataLoader:
        """Build a PyTorch dataloader using this dataset's collation contract."""
        collate_fn = self.collate_fn
        if sampling is not None:
            if batch_sampler is not None or kwargs.get("sampler") is not None:
                raise ValueError("sampling cannot be combined with another sampler.")
            batch_sampler = sampling.build(self, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
            build_collate = getattr(sampling, "build_collate_fn", None)
            if build_collate is not None:
                collate_fn = build_collate(self)
        if distributed is not None:
            rank, world_size = distributed
            if batch_sampler is not None:
                batch_sampler = DistributedBatchSampler(batch_sampler, rank=rank, world_size=world_size)
            else:
                if kwargs.get("sampler") is not None:
                    raise ValueError("Cannot automatically shard an explicit sampler.")
                from torch.utils.data import DistributedSampler

                kwargs["sampler"] = DistributedSampler(self, num_replicas=world_size, rank=rank, shuffle=shuffle)
                shuffle = False
        if batch_sampler is not None:
            return DataLoader(
                self,
                batch_sampler=batch_sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=collate_fn,
                **kwargs,
            )
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            collate_fn=collate_fn,
            **kwargs,
        )
