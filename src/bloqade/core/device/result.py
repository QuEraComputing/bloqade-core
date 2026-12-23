import json
import reprlib
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Self, TypeVar

import numpy as np

from .local_storage import ShotFilter, ShotResult, StorageBackend, StorageFilter

ResultType = TypeVar("ResultType", bound="Result")
ShotValue = TypeVar("ShotValue")


def _default_shot_filter() -> ShotFilter:
    return ShotFilter(frame_type="DETECTED")


def _shot_sorting_key(shot: ShotResult) -> tuple[str, int, str]:
    """Return the key by which shots should be sorted when returned from a Result."""
    return (
        shot.task_id,
        shot.shot_index,
        shot.frame_type,
    )


def _metadata_values(
    subtask: dict, metadata_keys: Sequence[str]
) -> tuple[Hashable, ...]:
    """Extract the requested user metadata and identify invalid subtasks."""
    subtask_ref = f"{subtask['task_id']!r}/{subtask['subtask_index']}"
    metadata = subtask["metadata"]
    user_metadata_text = None if metadata is None else metadata.get("user_metadata")
    if user_metadata_text is None:
        raise ValueError(f"Subtask {subtask_ref} has no user metadata.")

    try:
        user_metadata = json.loads(user_metadata_text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Subtask {subtask_ref} has invalid JSON user metadata."
        ) from exc

    if not isinstance(user_metadata, dict):
        raise TypeError(f"Subtask {subtask_ref} user metadata must be a JSON object.")

    missing_keys = [key for key in metadata_keys if key not in user_metadata]
    if missing_keys:
        raise ValueError(
            f"Subtask {subtask_ref} is missing metadata keys: {missing_keys!r}."
        )

    key = tuple(user_metadata[name] for name in metadata_keys)
    try:
        hash(key)
    except TypeError as exc:
        raise ValueError(
            f"Subtask {subtask_ref} metadata values for {metadata_keys!r} "
            "must be hashable."
        ) from exc
    return key


class GroupedResult(Mapping[Hashable, ResultType]):
    """Read-only mapping from metadata values to views of the original result type."""

    def __init__(self, groups: dict[Hashable, ResultType]):
        self._groups = groups

    def __getitem__(self, key: Hashable) -> ResultType:
        return self._groups[key]

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self._groups)

    def __len__(self) -> int:
        return len(self._groups)

    def __repr__(self) -> str:
        return f"GroupedResult(keys={reprlib.repr(list(self))})"


@dataclass(kw_only=True)
class Result:
    """Result view over stored shots.

    Merge-oriented methods assume each selected task ID has the same subtask
    structure.

    Attributes:
        storage (StorageBackend): Storage backend that holds shots and task
            metadata.
        shot_filter (ShotFilter): Filter used when reading shots and deriving
            subtask scope. Defaults to the DETECTED frame type.
    """

    storage: StorageBackend
    shot_filter: ShotFilter = field(default_factory=_default_shot_filter)

    _is_valid: bool = field(init=False, default=False)

    @property
    def storage_filter(self) -> StorageFilter:
        """Return the subtask-level portion of `shot_filter`.

        Returns:
            StorageFilter: Filter containing task IDs, subtask indices, and
                task-subtask pairs from `shot_filter`.
        """
        return StorageFilter(
            task_ids=self.shot_filter.task_ids,
            subtask_indices=self.shot_filter.subtask_indices,
            task_subtask_pairs=self.shot_filter.task_subtask_pairs,
        )

    def validate(self) -> None:
        """Validate that selected task IDs can be merged by subtask index.

        Compatible task IDs have the same `program_index` and equal arguments
        for each shared `subtask_index`. Different shot counts are allowed, and
        None and empty dictionaries are treated as equivalent arguments.

        Raises:
            ValueError: If selected task IDs disagree on `program_index` or
                arguments for the same `subtask_index`.
        """

        if self._is_valid:
            return

        if self.shot_filter.task_ids is None:
            task_ids = self.storage.task_ids()
        else:
            task_ids = self.shot_filter.task_ids

        if len(task_ids) == 1:
            # Just a single task, we're safe
            self._is_valid = True
            return

        full_subtasks = self.full_subtasks()

        subtask_index_groups: dict[int, list[dict]] = {}
        for subtask in full_subtasks:
            subtask_index_groups.setdefault(subtask["subtask_index"], []).append(
                subtask
            )

        _VERIFY_HINT = "Pass verify=False to skip this check."

        for idx, group in subtask_index_groups.items():
            if len(group) <= 1:
                continue
            ref_subtask = group[0]
            for other_subtask in group[1:]:
                if other_subtask["program_index"] != ref_subtask["program_index"]:
                    raise ValueError(
                        f"task_ids disagree on program_index for subtask_index={idx}: "
                        f"{ref_subtask['task_id']!r} -> {ref_subtask['program_index']}, "
                        f"{other_subtask['task_id']!r} -> {other_subtask['program_index']}. "
                        + _VERIFY_HINT
                    )
                ref_arguments = ref_subtask["arguments"]
                other_arguments = other_subtask["arguments"]
                if not ref_arguments and not other_arguments:
                    # NOTE: treat empty dict and None as equal
                    continue
                if other_subtask["arguments"] != ref_subtask["arguments"]:
                    raise ValueError(
                        f"task_ids disagree on arguments for subtask_index={idx}: "
                        f"{ref_subtask['task_id']!r} -> {ref_subtask['arguments']!r}, "
                        f"{other_subtask['task_id']!r} -> {other_subtask['arguments']!r}. "
                        + _VERIFY_HINT
                    )

        self._is_valid = True

    def _shot_results_for_subtasks(self, subtasks: list[dict]) -> list[np.ndarray]:
        shot_results = self._raw_shot_results_for_subtasks(subtasks)

        return [
            np.array([shot_result.bitstring for shot_result in subtask_shots])
            for subtask_shots in shot_results
        ]

    def _raw_shot_results_for_subtasks(
        self, subtasks: list[dict]
    ) -> list[list[ShotResult]]:
        """Return raw storage rows grouped by an already-selected subtask list.

        Each group uses the corresponding merged ``subtask_index``. Rows are
        sorted by ``(task_id, shot_index, frame_type)``.
        """
        shot_results: list[list[ShotResult]] = []
        for subtask in subtasks:
            shot_filter = replace(
                self.shot_filter, subtask_indices=(subtask["subtask_index"],)
            )
            storage_shots = self.storage.get_shots(shot_filter=shot_filter)
            shot_results.append(sorted(storage_shots, key=_shot_sorting_key))

        return shot_results

    def shot_results(self, verify: bool = True) -> list[np.ndarray]:
        """Return physical shot bitstrings grouped by merged subtask.

        Args:
            verify (bool): Whether to validate that selected task IDs can be
                merged before reading shots. Defaults to True.

        Returns:
            list[np.ndarray]: One two-dimensional boolean array per merged
                subtask, ordered by subtask index.

        Raises:
            ValueError: If `verify` is True and selected task IDs cannot be
                merged.
        """
        subtasks = self.subtasks(verify=verify)
        return self._shot_results_for_subtasks(subtasks)

    def raw_shot_results(self, verify: bool = True) -> list[list[ShotResult]]:
        """Return raw :class:`ShotResult` objects grouped by merged subtask.

        Unlike :meth:`shot_results`, this preserves each row's task ID, shot
        indexes, frame type, and bitstring. A group contains all selected task
        IDs that contribute to its merged ``subtask_index``. Rows within each
        group are sorted by ``(task_id, shot_index, frame_type)``.

        Args:
            verify: Whether to validate that selected task IDs can be merged
                before reading shots. Defaults to True.

        Returns:
            One list of raw shot rows per merged subtask, ordered by subtask
            index. Rows within each list are ordered by
            ``(task_id, shot_index, frame_type)``.

        Raises:
            ValueError: If ``verify`` is True and selected task IDs cannot be
                merged.
        """
        subtasks = self.subtasks(verify=verify)
        return self._raw_shot_results_for_subtasks(subtasks)

    def arguments(self, verify: bool = True) -> list[dict | None]:
        """Return subtask arguments after merging selected task IDs.

        Args:
            verify (bool): Whether to validate that selected task IDs can be
                merged before reading arguments. Defaults to True.

        Returns:
            list[dict | None]: One arguments entry per merged subtask, ordered
                by subtask index.

        Raises:
            ValueError: If `verify` is True and selected task IDs cannot be
                merged.
        """
        subtasks = self.subtasks(verify=verify)
        return [subtask["arguments"] for subtask in subtasks]

    def full_arguments(self) -> list[dict | None]:
        """Return all stored subtask arguments without merging task IDs.

        Returns:
            list[dict | None]: Arguments for every selected stored subtask row,
                including `None` for rows without arguments.
        """
        return self.storage.get_arguments(storage_filter=self.storage_filter)

    def subtasks(self, verify: bool = True) -> list[dict]:
        """Return subtasks merged across selected task IDs.

        The merged view is ordered by `subtask_index`, removes ambiguous
        per-task fields (`task_id` and `metadata`), and aggregates `num_shots`.
        Use `full_subtasks` when task IDs or metadata must be preserved.

        Args:
            verify (bool): Whether to validate that selected task IDs can be
                merged before returning subtasks. Defaults to True.

        Returns:
            list[dict]: Merged subtask dictionaries ordered by subtask index.

        Raises:
            ValueError: If `verify` is True and selected task IDs cannot be
                merged.
        """
        if verify:
            self.validate()

        subtasks = self.storage.get_subtasks(storage_filter=self.storage_filter)
        subtasks_by_index: dict[int, dict] = {}
        for subtask in subtasks:
            # NOTE: remove task_id and metadata since we're merging multiple ones
            subtask.pop("task_id")
            subtask.pop("metadata")
            idx = subtask["subtask_index"]
            if idx in subtasks_by_index:
                subtasks_by_index[idx]["num_shots"] += subtask["num_shots"]
            else:
                subtasks_by_index[idx] = subtask
        return [subtasks_by_index[i] for i in sorted(subtasks_by_index)]

    def full_subtasks(self) -> list[dict]:
        """Return selected stored subtasks without merging task IDs.

        If selected task IDs share the same subtask structure, this view
        contains one row per task and subtask.

        Returns:
            list[dict]: Full subtask dictionaries selected by `storage_filter`.
        """
        return self.storage.get_subtasks(storage_filter=self.storage_filter)

    def groupby(self, metadata_keys: str | Sequence[str]) -> GroupedResult[Self]:
        """Group selected subtasks by user metadata without reading shots.

        Group membership is determined before merging task IDs. Each view
        shares storage, keeps the current shot filters, and applies the usual
        merge checks when its results are read.

        Args:
            metadata_keys: One metadata name or a nonempty sequence of names.

        Returns:
            A mapping to views of the same result type. A single name gives
            scalar keys, as in ``result.groupby("circuit")["pi"]``. Multiple
            names give tuples in the requested order.

        Raises:
            ValueError: If no names are supplied, a subtask has missing or
                invalid JSON metadata, or a value is missing or unhashable.
            TypeError: If a name is not a string or the decoded user metadata
                is not a JSON object.
        """
        keys = (
            (metadata_keys,) if isinstance(metadata_keys, str) else tuple(metadata_keys)
        )
        if not keys:
            raise ValueError("groupby requires at least one metadata key.")
        if not all(isinstance(key, str) for key in keys):
            raise TypeError("Metadata keys must be strings.")

        members: dict[Hashable, list[tuple[str, int]]] = {}
        for subtask in self.full_subtasks():
            values = _metadata_values(subtask, keys)
            key = values[0] if len(values) == 1 else values
            members.setdefault(key, []).append(
                (subtask["task_id"], subtask["subtask_index"])
            )

        groups: dict[Hashable, Self] = {}
        for key, pairs in members.items():
            shot_filter = replace(
                self.shot_filter,
                task_ids=tuple(dict.fromkeys(task_id for task_id, _ in pairs)),
                task_subtask_pairs=tuple(pairs),
            )
            groups[key] = replace(self, shot_filter=shot_filter)
        return GroupedResult(groups)

    def group_shots_by_metadata(
        self,
        shots: Sequence[Sequence[ShotValue]],
        metadata_keys: Sequence[str],
    ) -> dict[tuple[Hashable, ...], list[ShotValue]]:
        """Aggregate per-subtask shots by selected user-metadata values.

        ``shots`` must contain one sequence per entry of :meth:`subtasks`, in
        that same order. For a result merged from multiple task IDs, every full
        subtask contributing to one merged subtask must agree on the requested
        metadata values.

        Args:
            shots: Per-subtask shot sequences to aggregate.
            metadata_keys: User-metadata keys whose values form each group key.

        Returns:
            A dictionary mapping metadata-value tuples to flattened shot lists.
            The order within each list follows ``subtasks()`` order, then the
            order supplied within each corresponding shot sequence.

        Raises:
            ValueError: If ``shots`` does not align with the selected merged
                subtasks, a full subtask has invalid/missing user metadata, a
                requested key is missing, metadata disagrees across merged
                task IDs, or a key value is unhashable.
        """
        subtasks = self.subtasks()
        if len(shots) != len(subtasks):
            raise ValueError(
                "shots must contain one sequence per selected merged subtask: "
                f"got {len(shots)} sequences for {len(subtasks)} subtasks."
            )

        metadata_keys_by_subtask_index: dict[int, tuple[Hashable, ...]] = {}
        for subtask in self.full_subtasks():
            key = _metadata_values(subtask, metadata_keys)
            subtask_index = subtask["subtask_index"]
            existing_key = metadata_keys_by_subtask_index.setdefault(subtask_index, key)
            if existing_key != key:
                raise ValueError(
                    "Selected task IDs disagree on metadata values for "
                    f"subtask_index={subtask_index}: {existing_key!r} != {key!r}."
                )

        grouped: dict[tuple[Hashable, ...], list[ShotValue]] = {}
        for subtask, subtask_shots in zip(subtasks, shots, strict=True):
            key = metadata_keys_by_subtask_index[subtask["subtask_index"]]
            grouped.setdefault(key, []).extend(subtask_shots)

        return grouped

    def task_ids(self) -> set[str]:
        """Return task IDs selected by this result view.

        Returns:
            set[str]: Task IDs from `shot_filter.task_ids` when set; otherwise
                all task IDs known to storage.
        """
        if self.shot_filter.task_ids is not None:
            return set(self.shot_filter.task_ids)

        return self.storage.task_ids()

    def _from_where_filters(
        self,
        where_filter: StorageFilter,
    ) -> Self:
        """Build a narrowed result by overlaying `where_filter`'s `task_subtask_pairs`
        onto `self.shot_filter`. All other scoping on `self` is preserved.
        """
        shot_filter = replace(
            self.shot_filter,
            task_subtask_pairs=where_filter.task_subtask_pairs,
        )
        return type(self)(
            storage=self.storage,
            shot_filter=shot_filter,
        )

    def where_subtasks(
        self,
        predicate: Callable[[dict], bool],
    ) -> Self:
        """Return a result narrowed to subtasks matching a predicate.

        The predicate sees only subtasks in the scope of `self.shot_filter`; the
        returned result inherits that scope intersected with the matches.

        Args:
            predicate (Callable[[dict], bool]): Predicate applied to each
                selected subtask dictionary.

        Returns:
            Self: A narrowed result view.
        """
        where_filter = self.storage.filter_by_subtasks(
            predicate, storage_filter=self.storage_filter
        )
        return self._from_where_filters(
            where_filter=where_filter,
        )

    def where_arguments(
        self,
        predicate: Callable[[dict | None], bool],
    ) -> Self:
        """Return a result narrowed by subtask arguments.

        The predicate sees only subtasks in the scope of `self.shot_filter`; the
        returned result inherits that scope intersected with the matches.

        NOTE: the Subtask model coerces bool values in `arguments` to float
        (True -> 1.0, False -> 0.0). Predicates that rely on identity
        (`is True`) or strict types will silently match nothing for bool-valued
        arguments. Use `== 1` or `> 0` instead, or store non-bool
        discriminators.

        Args:
            predicate (Callable[[dict | None], bool]): Predicate applied to each
                selected subtask's arguments.

        Returns:
            Self: A narrowed result view.
        """
        where_filter = self.storage.filter_by_arguments(
            predicate=predicate, storage_filter=self.storage_filter
        )
        return self._from_where_filters(
            where_filter=where_filter,
        )

    def where_metadata(
        self,
        predicate: Callable[[dict | None], bool],
    ) -> Self:
        """Return a result narrowed by JSON-decoded user metadata.

        Expects user_metadata to be a JSON-serialized dict; non-JSON values raise. To
        filter on raw strings instead, use `where_subtasks` and parse manually. The
        predicate sees only subtasks in the scope of `self.shot_filter`; the returned
        result inherits that scope intersected with the matches.

        Args:
            predicate (Callable[[dict | None], bool]): Predicate applied to each
                selected subtask's decoded `user_metadata`.

        Returns:
            Self: A narrowed result view.
        """
        where_filter = self.storage.filter_by_metadata(
            predicate=predicate, storage_filter=self.storage_filter
        )
        return self._from_where_filters(
            where_filter=where_filter,
        )

    def where_shots(
        self,
        predicate: Callable[[ShotResult], bool],
        predicate_filter: ShotFilter | None = None,
    ) -> Self:
        """Return a result narrowed by shot-level predicate.

        `predicate_filter` selects the shots the predicate evaluates against;
        defaults to `self.shot_filter` (predicate sees the same shots the
        current result fetches). The returned result inherits
        `self.shot_filter`'s scope (notably `frame_type`) intersected with the
        matching shot pairs.

        To precondition on one frame and return another, such as
        SORTED-was-all-1 -> DETECTED, pass
        `predicate_filter=replace(self.shot_filter, frame_type='SORTED')`.

        Args:
            predicate (Callable[[ShotResult], bool]): Predicate applied to each
                shot selected by `predicate_filter`.
            predicate_filter (ShotFilter | None): Filter used only for predicate
                evaluation. When None, `self.shot_filter` is used. Defaults to
                None.

        Returns:
            Self: A narrowed result view.
        """
        if predicate_filter is None:
            predicate_filter = self.shot_filter

        where_filter = self.storage.filter_by_shots(
            predicate, shot_filter=predicate_filter
        )
        shot_filter = replace(
            self.shot_filter,
            task_shot_pairs=where_filter.task_shot_pairs,
        )
        return type(self)(
            storage=self.storage,
            shot_filter=shot_filter,
        )
