import warnings
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, cast, overload
from uuid import UUID

from kirin import ir
from kirin.serialization import JSONSerializer
from kirin.validation import ValidationSuite
from qlam_core.plugins.groups import GroupsClient
from qlam_core.plugins.tasks import TasksClient
from qlam_core.plugins.tasks.api import TaskCreationRequest
from qlam_core.plugins.tasks.api.tasks_models import TaskDefinition

from .future import DEFAULT_FETCH_OPTIONS, ApiFetchOptions, Future, FutureType
from .local_storage import DictStorage, StorageBackend
from .log_info import logger
from .mixins import AuthMixin
from .task import (
    KernelBatchTask,
    KernelSerializer,
    ParameterScanTask,
    SingleKernelTask,
)
from .task_builder import FinalizeContext, TaskBuilder


# NOTE: 'Device' is like the 'master class' for communicating with the server.
@dataclass(kw_only=True)
class Device(AuthMixin, Generic[FutureType]):
    """Finalize and submit task builders to a backend.

    The canonical submission flow constructs a ``TaskBuilder``, then passes it
    to ``run_async()``. The device supplies serialization and
    validation context and owns dry-run and submission. The ``task()``,
    ``batch_task()``, and ``parameter_scan()`` factories are deprecated and
    remain available for backwards compatibility.

    Attributes:
        qpu_mode (str | None): Explicit qlam QPU mode used by tasks created
            from this device. When None, qlam-core resolves it from
            configuration.
        program_language (str): Language name placed on builder-generated task
            definitions. Defaults to ``"squin"``.
        language_version (str): Language version used when serializing builder
            kernels. Defaults to ``"0.1.0"``.
        future_cls (type[FutureType]): Future class used by tasks created from
            this device. Defaults to `Future`.
        kernel_serializer (KernelSerializer): Default serializer passed to
            created tasks. The serializer is used by
            `TaskABC.serialize_kernel`; it should provide an `encode` method
            for Kirin serialization modules.
            Defaults to `kirin.serialization.JSONSerializer`.
    """

    # NOTE: for python 3.10, we need the future_cls to be Future, not Future[Result]
    # in order to keep the typing correct, we use cast and set a default on the
    # FutureType TypeVar
    # TODO: need to add impl of GeminiLogicalDevice w/ these fields in bloqade-lanes.
    # NOTE: adding defaults here just in case for backwards compatibility
    program_language: str = "squin"
    language_version: str = "0.1.0"
    future_cls: type[FutureType] = Future  # type: ignore[assignment]
    kernel_serializer: KernelSerializer = field(default_factory=JSONSerializer)
    validation_suite: ValidationSuite | None = None
    dialect_group: ir.DialectGroup | None = None

    # legacy
    # NOTE: we also need to cast these, otherwise the return type annotations
    # give type errors in the task creating methods below
    single_kernel_task_cls: type[SingleKernelTask[FutureType]] = field(
        default=cast(type[SingleKernelTask[FutureType]], SingleKernelTask),
        init=False,
    )
    kernel_batch_task_cls: type[KernelBatchTask[FutureType]] = field(
        default=cast(type[KernelBatchTask[FutureType]], KernelBatchTask),
        init=False,
    )
    parameter_scan_task_cls: type[ParameterScanTask[FutureType]] = field(
        default=cast(type[ParameterScanTask[FutureType]], ParameterScanTask),
        init=False,
    )

    def _finalize_context(self) -> FinalizeContext:
        """Return the device-owned inputs needed to finalize a builder."""
        return FinalizeContext(
            program_language=self.program_language,
            language_version=self.language_version,
            # TODO: what if you need to "override" a kernel serializer? just create a new Device class with the field?
            kernel_serializer=self.kernel_serializer,
            dialect_group=self.dialect_group,
            validation_suite=self.validation_suite,
        )

    @overload
    def run_async(
        self,
        task_builder: TaskBuilder,
        *,
        dry_run: Literal[True],
        group: str | None = None,
        profile_id: str | UUID | None = None,
        storage: StorageBackend | None = None,
        fetch_options: ApiFetchOptions = DEFAULT_FETCH_OPTIONS,
    ) -> None: ...

    @overload
    def run_async(
        self,
        task_builder: TaskBuilder,
        *,
        dry_run: Literal[False],
        group: str | None = None,
        profile_id: str | UUID | None = None,
        storage: StorageBackend | None = None,
        fetch_options: ApiFetchOptions = DEFAULT_FETCH_OPTIONS,
    ) -> FutureType: ...

    def run_async(
        self,
        task_builder: TaskBuilder,
        *,
        dry_run: bool,
        group: str | None = None,
        profile_id: str | UUID | None = None,
        storage: StorageBackend | None = None,
        fetch_options: ApiFetchOptions = DEFAULT_FETCH_OPTIONS,
    ) -> FutureType | None:
        """Validate and finalize a builder, optionally submitting it.

        This is the canonical task-submission entry point. A dry run performs
        the same kernel validation and serialization as a submission, prints
        ``task_builder.short_summary()``, and returns ``None`` without
        authenticating, writing storage, or calling QLAM. Call
        ``task_builder.print_detailed()`` to inspect kernel IR and per-subtask
        details. Finalization does not mutate the builder, so it remains
        editable after a dry run.

        Args:
            task_builder (TaskBuilder): Incrementally assembled task to
                finalize.

        Keyword Args:
            dry_run (bool): When true, print a preview without submitting.
                When false, submit and return a future.
            group (str | None): Optional QLAM group name or UUID string for
                this submission. Defaults to configured group precedence.
            profile_id (str | UUID | None): Optional task profile UUID. Used
                when the finalized task definition does not already specify a
                profile. Defaults to None.
            storage (StorageBackend | None): Storage for the submitted task
                definition. Ignored during a dry run.
            fetch_options (ApiFetchOptions): Fetch configuration attached to
                the returned future. Ignored during a dry run.

        Returns:
            FutureType | None: ``None`` for a dry run; otherwise the future
                associated with the submitted QLAM task.
        """
        task_definition = self.create_task_definition(task_builder)
        if dry_run:
            print(task_builder.short_summary(), end="")
            return
        return self.submit_task_definition(
            task_definition=task_definition,
            storage=storage,
            fetch_options=fetch_options,
            group=group,
            profile_id=profile_id,
        )

    def _configured_group(self, group: str | None = None) -> str | None:
        """Return the configured group reference for submissions, if set.

        Mirrors the qsh CLI precedence for submission commands:
        `plugins.tasks.group` first, then `defaults.group`.

        Returns:
            str | None: The configured group name or UUID string, or None
                when the config does not set a group.
        """
        if group is not None:
            return group
        config = self.app_context.config
        plugin_config = config.get_plugin_config("tasks")
        group = plugin_config.group if plugin_config is not None else None
        if group is None:
            defaults = config.current_context.defaults
            group = defaults.group if defaults is not None else None
        return group

    def _resolve_group_id(self, group: str) -> UUID:
        """Resolve a configured or task-level group name to its UUID."""
        with GroupsClient(self.app_context) as groups_client:
            return self.call_with_auth_refresh(lambda: groups_client.resolve_id(group))

    def create_task_definition(self, task_builder: TaskBuilder) -> TaskDefinition:
        """Validate and serialize a builder without submitting it.

        Uses this device's program language, language version, serializer,
        supported dialects, and validation suite. No authentication, QLAM
        requests, storage writes, or summary printing are performed. The
        builder remains editable and can be finalized again.

        Args:
            task_builder (TaskBuilder): Builder containing the kernel
                invocations to validate and serialize.

        Returns:
            TaskDefinition: Definition suitable for inspection, export, or
                passing to ``submit_task_definition()``. Group and profile
                selection are deferred to submission.

        Raises:
            TaskFinalizeError: If a kernel fails the device's dialect or
                validation checks.
            TypeError: If the serializer returns neither ``str`` nor ``bytes``.
        """
        finalize_ctx = self._finalize_context()
        task_definition = task_builder._finalize(finalize_ctx)
        return task_definition

    def submit_task_definition(
        self,
        *,
        task_definition: TaskDefinition,
        storage: StorageBackend | None = None,
        fetch_options: ApiFetchOptions = DEFAULT_FETCH_OPTIONS,
        group: str | None = None,
        profile_id: str | UUID | None = None,
    ) -> FutureType:
        """Submit a prepared task definition and return a future.

        When the definition does not set a group ID, a task-level group name
        takes precedence over the `~/.qsh` config group (`plugins.tasks.group`,
        then `defaults.group`). The selected name is resolved before
        submission. When neither is set, the group is omitted and QLAM selects
        the backend default group.

        An existing `task_definition.profile_id` takes precedence over the
        `profile_id` keyword argument. The keyword argument fills the profile
        only when the definition does not already specify one. After
        submission, the profile returned by QLAM is stored as the effective
        profile for the task.

        Keyword Args:
            task_definition (TaskDefinition): Task definition to submit.
            storage (StorageBackend | None): Storage backend that will receive
                the task definition. When None, a fresh `DictStorage` is used
                (in-memory; not persisted across processes). Defaults to None.
            fetch_options (ApiFetchOptions): Pagination and polling options
                attached to the returned future. Defaults to
                `ApiFetchOptions()`.
            group (str | None): Optional QLAM group name or UUID string. Used
                when `task_definition.group_id` is None. Defaults to configured
                group precedence.
            profile_id (str | UUID | None): Optional task profile UUID. Used
                only when `task_definition.profile_id` is None. Defaults to
                None.

        Returns:
            FutureType: Future attached to the created task ID.

        Raises:
            ValueError: If the backend response is missing a task ID.
        """
        if storage is None:
            storage = DictStorage()

        self.authenticate()

        if task_definition.group_id is None:
            group = self._configured_group(group)
            if group is not None:
                task_definition = task_definition.model_copy(
                    update={"group_id": self._resolve_group_id(group)}
                )

        if task_definition.profile_id is None and profile_id is not None:
            profile_id = UUID(profile_id) if isinstance(profile_id, str) else profile_id
            task_definition = task_definition.model_copy(
                update={"profile_id": profile_id}
            )

        task_request = TaskCreationRequest(root=task_definition)
        with TasksClient(self.app_context) as tasks_client:
            created_task = self.call_with_auth_refresh(
                lambda: tasks_client.create(body=task_request, qpu_mode=self.qpu_mode)
            )

        task_id = created_task.id

        if not task_id:
            raise ValueError(
                f"Couldn't get id of created task {created_task}. Please report this issue!"
            )

        logger.info(f"Submitted task with ID: {task_id}")

        # copy the profile_id set on the backend into task_definition
        task_definition = task_definition.model_copy(
            update={"profile_id": created_task.profile_id}
        )
        storage.add_task_definition(task_id, task_definition, created_task.created_date)

        return self.future_cls(
            task_id=task_id,
            fetch_options=fetch_options,
            storage=storage,
            context_name=self.context_name,
            qpu_mode=self.qpu_mode,
        )

    def _resolve_kernel_serializer(
        self, kernel_serializer: KernelSerializer | None
    ) -> KernelSerializer:
        if kernel_serializer is None:
            return self.kernel_serializer

        return kernel_serializer

    # Legacy methods
    def task(
        self,
        kernel: ir.Method,
        num_shots: int = 1,
        arguments: dict | None = None,
        metadata: dict | None = None,
        program_language: str = "squin",
        language_version: str = "0.1.0",
        kernel_serializer: KernelSerializer | None = None,
        group: str | None = None,
        profile_id: str | UUID | None = None,
    ) -> SingleKernelTask[FutureType]:
        """Create a deprecated legacy task object for one kernel.

        Deprecated:
            Use ``TaskBuilder``, call ``add_subtask()`` once, and submit it with
            ``run_async()``. This factory remains available for backwards
            compatibility.

        Args:
            kernel (ir.Method): The kernel to execute.
            num_shots (int): Number of shots to run for the kernel. Defaults to 1.
            arguments (dict | None): Argument dictionary for the kernel.
                Defaults to None.
            metadata (dict | None): Metadata for the single subtask. When
                provided, it is wrapped in a one-element list to match the
                task API. Defaults to None.
            program_language (str): Program language to store in the task
                definition. Defaults to "squin".
            language_version (str): Semantic version of the program language to
                store in the task definition. Defaults to "0.1.0".
            kernel_serializer (KernelSerializer | None): Serializer for this
                task's kernel. When None, the device's `kernel_serializer` is
                used. Defaults to None.
            group (str | None): Name of the QLAM group for this task
                definition. When None, the configured group is used at
                submission time.
            profile_id (str | UUID | None): Task profile UUID for this task
                definition. String values are converted to `UUID`. Defaults to
                None, allowing QLAM to select the effective profile.

        Returns:
            SingleKernelTask[FutureType]: A task object ready for dry-run or submission.
        """
        warnings.warn(
            "Device.task() is deprecated; use TaskBuilder.add_subtask() and "
            "Device.run_async() instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        return self.single_kernel_task_cls(
            context_name=self.context_name,
            qpu_mode=self.qpu_mode,
            kernel=kernel,
            num_shots=num_shots,
            arguments=arguments,
            metadata=metadata,
            program_language=program_language,
            language_version=language_version,
            future_cls=self.future_cls,
            kernel_serializer=self._resolve_kernel_serializer(kernel_serializer),
            group=group,
            profile_id=profile_id,
        )

    def batch_task(
        self,
        kernels: list[ir.Method],
        arguments: list[dict] | None = None,
        metadata: list[dict[str, Any]] | None = None,
        num_shots: list[int] | int = 1,
        program_language: str = "squin",
        language_version: str = "0.1.0",
        kernel_serializer: KernelSerializer | None = None,
        group: str | None = None,
        profile_id: str | UUID | None = None,
    ) -> KernelBatchTask[FutureType]:
        """Create a deprecated legacy task containing one subtask per kernel.

        Deprecated:
            Use ``TaskBuilder``, call ``add_subtask()`` for each kernel, and
            submit it with ``run_async()``. This factory remains available
            for backwards compatibility.

        Args:
            kernels (list[ir.Method]): Kernels to execute.
            arguments (list[dict] | None): Per-kernel argument dictionaries.
                Defaults to None.
            metadata (list[dict[str, Any]] | None): Per-kernel metadata
                dictionaries. Defaults to None.
            num_shots (list[int] | int): Shot count for each kernel, or one
                value to broadcast to every kernel. Defaults to 1.
            program_language (str): Program language to store in the task
                definition. Defaults to "squin".
            language_version (str): Semantic version of the program language to
                store in the task definition. Defaults to "0.1.0".
            kernel_serializer (KernelSerializer | None): Serializer for this
                task's kernels. When None, the device's `kernel_serializer` is
                used. Defaults to None.
            group (str | None): Name of the QLAM group for this task
                definition. When None, the configured group is used at
                submission time.
            profile_id (str | UUID | None): Task profile UUID for this task
                definition. String values are converted to `UUID`. Defaults to
                None, allowing QLAM to select the effective profile.

        Returns:
            KernelBatchTask[FutureType]: A batch task object ready for dry-run or
                submission.
        """
        warnings.warn(
            "Device.batch_task() is deprecated; use TaskBuilder.add_subtask() and "
            "Device.run_async() instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        return self.kernel_batch_task_cls(
            context_name=self.context_name,
            qpu_mode=self.qpu_mode,
            kernels=kernels,
            arguments=arguments,
            num_shots=num_shots,
            metadata=metadata,
            program_language=program_language,
            language_version=language_version,
            future_cls=self.future_cls,
            kernel_serializer=self._resolve_kernel_serializer(kernel_serializer),
            group=group,
            profile_id=profile_id,
        )

    def parameter_scan(
        self,
        kernel: ir.Method,
        arguments: list[dict],
        metadata: list[dict] | None = None,
        num_shots: list[int] | int = 1,
        program_language: str = "squin",
        language_version: str = "0.1.0",
        kernel_serializer: KernelSerializer | None = None,
        group: str | None = None,
        profile_id: str | UUID | None = None,
    ) -> ParameterScanTask[FutureType]:
        """Create a deprecated legacy parameter-scan task for one kernel.

        Deprecated:
            Use ``TaskBuilder``, call ``add_subtask()`` once per argument set
            with the same kernel, and submit it with ``run_async()``. This
            factory remains available for backwards compatibility.

        Args:
            kernel (ir.Method): Kernel to execute for each parameter set.
            arguments (list[dict]): Argument dictionaries, one per subtask.
            metadata (list[dict] | None): Metadata dictionaries, one per
                subtask. Defaults to None.
            num_shots (list[int] | int): Shot count for each parameter set, or
                one value to broadcast to every subtask. Defaults to 1.
            program_language (str): Program language to store in the task
                definition. Defaults to "squin".
            language_version (str): Semantic version of the program language to
                store in the task definition. Defaults to "0.1.0".
            kernel_serializer (KernelSerializer | None): Serializer for the
                scanned kernel. When None, the device's `kernel_serializer` is
                used. Defaults to None.
            group (str | None): Name of the QLAM group for this task
                definition. When None, the configured group is used at
                submission time.
            profile_id (str | UUID | None): Task profile UUID for this task
                definition. String values are converted to `UUID`. Defaults to
                None, allowing QLAM to select the effective profile.

        Returns:
            ParameterScanTask[FutureType]: A parameter-scan task object ready for
                dry-run or submission.
        """
        warnings.warn(
            "Device.parameter_scan() is deprecated; use "
            "TaskBuilder.add_subtask() and Device.run_async() instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        return self.parameter_scan_task_cls(
            context_name=self.context_name,
            qpu_mode=self.qpu_mode,
            kernel=kernel,
            num_shots=num_shots,
            arguments=arguments,
            metadata=metadata,
            program_language=program_language,
            language_version=language_version,
            future_cls=self.future_cls,
            kernel_serializer=self._resolve_kernel_serializer(kernel_serializer),
            group=group,
            profile_id=profile_id,
        )
