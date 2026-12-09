import importlib
from uuid import UUID

import pytest
from kirin import ir
from kirin.ir.exception import ValidationError
from kirin.prelude import basic_no_opt
from kirin.validation import ValidationSuite
from kirin.validation.validationpass import ValidationResult
from qlam_core.plugins.tasks.api.tasks_models import TaskStatus

from bloqade.core.device.device import Device
from bloqade.core.device.future import ApiFetchOptions
from bloqade.core.device.local_storage import DictStorage
from bloqade.core.device.task_builder import TaskBuilder, TaskFinalizeError

from .fixtures import local, remote

device_mod = importlib.import_module("bloqade.core.device.device")


@basic_no_opt
def builder_kernel(value: float):
    return


class RecordingSerializer:
    def encode(self, encoded_module):
        return f"serialized:{encoded_module.version}"


class RecordingFuture:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def make_builder() -> TaskBuilder:
    builder = TaskBuilder()
    builder.add_subtask(builder_kernel, 11, {"kind": "test"}, value=1.25)
    return builder


def test_create_task_definition_uses_device_settings_without_submission(
    monkeypatch, capsys
):
    device = Device(
        context_name="ctx",
        program_language="custom",
        language_version="3",
        kernel_serializer=RecordingSerializer(),
        dialect_group=builder_kernel.dialects,
    )
    builder = make_builder()
    before_finalize = builder.copy()

    def fail_if_called(*args, **kwargs):
        raise AssertionError("creating a definition must not authenticate or submit")

    monkeypatch.setattr(device, "authenticate", fail_if_called)
    monkeypatch.setattr(device, "submit_task_definition", fail_if_called)

    definition = device.create_task_definition(builder)

    assert definition.program_language == "custom.v3"
    assert definition.programs[0].content == "serialized:3"
    assert definition.subtasks[0].program_index == 0
    assert definition.subtasks[0].num_shots == 11
    assert definition.subtasks[0].arguments == {"value": 1.25}
    assert definition.subtasks[0].subtask_metadata is not None
    assert definition.subtasks[0].subtask_metadata.user_metadata == '{"kind": "test"}'
    assert definition.group_id is None
    assert definition.profile_id is None
    assert capsys.readouterr().out == ""
    assert builder == before_finalize
    assert device.create_task_definition(builder) == definition
    builder.add_subtask(builder_kernel, 3, value=2.5)
    assert len(device.create_task_definition(builder).subtasks) == 2
    assert len(definition.subtasks) == 1


@pytest.mark.parametrize("validation_kind", ["dialects", "suite"])
def test_create_task_definition_rejects_invalid_kernels_before_serializing(
    monkeypatch, validation_kind
):
    device = Device(context_name="ctx", kernel_serializer=RecordingSerializer())
    if validation_kind == "dialects":
        device.dialect_group = ir.DialectGroup([])
        expected_error = "dialect.*not supported"
    else:
        device.validation_suite = ValidationSuite([])
        monkeypatch.setattr(
            device.validation_suite,
            "validate",
            lambda kernel: ValidationResult(
                {"device-check": [ValidationError(kernel.code, "invalid operation")]}
            ),
        )
        expected_error = "invalid operation"

    def fail_if_serialized(*args, **kwargs):
        raise AssertionError("invalid kernels must not be serialized")

    monkeypatch.setattr(device.kernel_serializer, "encode", fail_if_serialized)

    with pytest.raises(TaskFinalizeError, match=expected_error):
        device.create_task_definition(make_builder())


def test_device_dry_run_prints_without_submission_and_keeps_builder_editable(
    monkeypatch, capsys
):
    device = Device(
        context_name="ctx",
        program_language="squin",
        language_version="3",
        kernel_serializer=RecordingSerializer(),
    )
    builder = make_builder()
    before_dry_run = builder.copy()

    def fail_if_submitted(**kwargs):
        raise AssertionError("a dry run must not submit")

    monkeypatch.setattr(device, "submit_task_definition", fail_if_submitted)

    assert device.run_async(builder, dry_run=True) is None
    output = capsys.readouterr().out
    assert output == builder.short_summary()
    assert "0. builder_kernel" in output
    assert "Subtasks: 1" in output
    assert "DRY RUN -- NO PROGRAM WAS ACTUALLY SUBMITTED FOR EXECUTION" in output
    assert "Args" not in output
    assert "Metadata" not in output
    assert builder == before_dry_run
    assert builder.add_subtask(builder_kernel, 3, value=2.5) == 1


def test_device_run_async_passes_finalized_definition_to_submitter(monkeypatch):
    device = Device(
        context_name="ctx",
        program_language="squin",
        language_version="3",
        kernel_serializer=RecordingSerializer(),
    )
    storage = DictStorage()
    fetch_options = ApiFetchOptions(shots_per_fetch=4)
    submitted = {}
    sentinel = object()

    def record_submission(**kwargs):
        submitted.update(kwargs)
        return sentinel

    monkeypatch.setattr(device, "submit_task_definition", record_submission)

    result = device.run_async(
        make_builder(),
        dry_run=False,
        group="research",
        storage=storage,
        fetch_options=fetch_options,
    )

    assert result is sentinel
    assert submitted["task_definition"].program_language == "squin.v3"
    assert submitted["task_definition"].subtasks[0].num_shots == 11
    assert submitted["group"] == "research"
    assert submitted["storage"] is storage
    assert submitted["fetch_options"] is fetch_options


def test_device_submit_resolves_group_stores_definition_and_returns_future(
    monkeypatch,
):
    group_id = UUID("11111111-1111-1111-1111-111111111111")
    created_task = remote.make_task(
        id="builder-task",
        task_status=TaskStatus.CREATED,
        created_date=local.CREATION_TIME,
    )
    tasks_client = remote.FakeTasksClient(create_return=created_task)
    groups_client = remote.FakeGroupsClient(resolve_id_return=group_id)
    device = Device(
        context_name="ctx",
        program_language="squin",
        kernel_serializer=RecordingSerializer(),
        future_cls=RecordingFuture,  # type: ignore[arg-type]
    )
    fetch_options = ApiFetchOptions(subtasks_per_fetch=2)

    monkeypatch.setattr(device, "authenticate", lambda: None)
    monkeypatch.setattr(device_mod, "TasksClient", lambda app_context: tasks_client)
    monkeypatch.setattr(device_mod, "GroupsClient", lambda app_context: groups_client)

    future = device.run_async(
        make_builder(),
        dry_run=False,
        group="research",
        fetch_options=fetch_options,
    )

    assert future.task_id == "builder-task"
    assert future.context_name == "ctx"
    assert future.fetch_options is fetch_options
    assert isinstance(future.storage, DictStorage)
    stored = future.storage.get_task_definition("builder-task")
    assert stored.group_id == group_id
    assert future.storage.get_task_creation_time("builder-task") == (
        local.CREATION_TIME
    )
    assert groups_client.calls == [("resolve_id", {"group": "research"})]
    assert tasks_client.calls[0][1]["body"].root.group_id == group_id


def test_device_submit_task_definition_passes_explicit_qpu_mode(monkeypatch):
    created_task = remote.make_task(
        id="builder-task",
        task_status=TaskStatus.CREATED,
        created_date=local.CREATION_TIME,
    )
    tasks_client = remote.FakeTasksClient(create_return=created_task)
    device = Device(
        context_name="ctx",
        qpu_mode="squin-256q",
        program_language="squin",
        kernel_serializer=RecordingSerializer(),
        future_cls=RecordingFuture,  # type: ignore[arg-type]
    )
    task_definition = remote.make_task_definition(
        group_id=UUID("33333333-3333-3333-3333-333333333333")
    )

    monkeypatch.setattr(device, "authenticate", lambda: None)
    monkeypatch.setattr(device_mod, "TasksClient", lambda app_context: tasks_client)

    future = device.submit_task_definition(task_definition=task_definition)

    assert len(tasks_client.calls) == 1
    name, kwargs = tasks_client.calls[0]
    assert name == "create"
    assert kwargs["qpu_mode"] == "squin-256q"
    assert kwargs["body"].root == task_definition
    assert future.qpu_mode == "squin-256q"


def test_device_configured_group_uses_task_plugin_before_defaults(
    write_qsh_config,
):
    write_qsh_config(
        defaults_group="default-group",
        tasks_plugin_group="tasks-group",
    )
    device = Device(context_name="ctx")

    assert device._configured_group() == "tasks-group"
    assert device._configured_group("explicit-group") == "explicit-group"


def test_device_configured_group_falls_back_to_context_default(write_qsh_config):
    write_qsh_config(defaults_group="default-group")

    assert Device(context_name="ctx")._configured_group() == "default-group"


def test_device_submit_preserves_definition_group_id(monkeypatch):
    group_id = UUID("22222222-2222-2222-2222-222222222222")
    created_task = remote.make_task(id="existing-group-task")
    tasks_client = remote.FakeTasksClient(create_return=created_task)
    device = Device(
        context_name="ctx",
        future_cls=RecordingFuture,  # type: ignore[arg-type]
    )
    definition = remote.make_task_definition(group_id=group_id)

    monkeypatch.setattr(device, "authenticate", lambda: None)
    monkeypatch.setattr(device_mod, "TasksClient", lambda app_context: tasks_client)
    monkeypatch.setattr(
        device,
        "_resolve_group_id",
        lambda group: pytest.fail("an existing group ID must not be replaced"),
    )

    future = device.submit_task_definition(
        task_definition=definition,
        group="ignored-group",
    )

    assert future.storage.get_task_definition("existing-group-task").group_id == (
        group_id
    )


def test_device_submit_rejects_missing_task_id(monkeypatch):
    created_task = remote.make_task(id=None)
    tasks_client = remote.FakeTasksClient(create_return=created_task)
    device = Device(context_name="ctx")

    monkeypatch.setattr(device, "authenticate", lambda: None)
    monkeypatch.setattr(device_mod, "TasksClient", lambda app_context: tasks_client)

    with pytest.raises(ValueError, match="Couldn't get id of created task"):
        device.submit_task_definition(
            task_definition=remote.make_task_definition(
                group_id=UUID("33333333-3333-3333-3333-333333333333")
            )
        )


def _submitting_device(monkeypatch, create_return):
    tasks_client = remote.FakeTasksClient(create_return=create_return)
    device = Device(
        context_name="ctx",
        program_language="squin",
        kernel_serializer=RecordingSerializer(),
        future_cls=RecordingFuture,  # type: ignore[arg-type]
    )
    monkeypatch.setattr(device, "authenticate", lambda: None)
    monkeypatch.setattr(device_mod, "TasksClient", lambda app_context: tasks_client)
    return device, tasks_client


def _task_with_profile(profile_id):
    def create_return(body):
        return remote.make_task(
            id="builder-task",
            task_status=TaskStatus.CREATED,
            created_date=local.CREATION_TIME,
            profile_id=profile_id,
        )

    return create_return


def test_device_run_async_forwards_profile_id_to_submit(monkeypatch):
    submitted = {}
    device = Device(context_name="ctx", program_language="squin")

    def submit_task_definition(**kwargs):
        submitted.update(kwargs)
        return "future"

    monkeypatch.setattr(device, "submit_task_definition", submit_task_definition)

    device.run_async(make_builder(), dry_run=False, profile_id="profile-x")

    assert submitted["profile_id"] == "profile-x"


def test_device_submit_fills_profile_id_kwarg_when_definition_has_none(monkeypatch):
    profile_id = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    device, tasks_client = _submitting_device(
        monkeypatch, _task_with_profile(profile_id)
    )

    device.submit_task_definition(
        task_definition=remote.make_task_definition(
            group_id=UUID("99999999-9999-9999-9999-999999999999")
        ),
        profile_id=str(profile_id),  # string form is accepted and converted
    )

    sent = tasks_client.calls[0][1]["body"].root
    assert sent.profile_id == profile_id
    assert isinstance(sent.profile_id, UUID)


def test_device_submit_keeps_definition_profile_over_kwarg(monkeypatch):
    definition_profile = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
    device, tasks_client = _submitting_device(
        monkeypatch, _task_with_profile(definition_profile)
    )

    device.submit_task_definition(
        task_definition=remote.make_task_definition(
            group_id=UUID("99999999-9999-9999-9999-999999999999"),
            profile_id=definition_profile,
        ),
        profile_id=UUID("cccccccc-cccc-cccc-cccc-cccccccccccc"),
    )

    assert tasks_client.calls[0][1]["body"].root.profile_id == definition_profile


def test_device_submit_stores_backend_profile(monkeypatch):
    """Storage reflects the profile the backend reported, not the one requested."""
    requested = UUID("11111111-1111-1111-1111-111111111111")
    backend_profile = UUID("22222222-2222-2222-2222-222222222222")
    device, tasks_client = _submitting_device(
        monkeypatch, _task_with_profile(backend_profile)
    )
    storage = DictStorage()

    device.submit_task_definition(
        task_definition=remote.make_task_definition(
            group_id=UUID("99999999-9999-9999-9999-999999999999")
        ),
        profile_id=requested,
        storage=storage,
    )

    assert tasks_client.calls[0][1]["body"].root.profile_id == requested
    assert storage.get_task_definition("builder-task").profile_id == backend_profile
