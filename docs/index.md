# Welcome to Bloqade-Core

Bloqade Core provides tools for defining atom layouts and submitting kernel workloads to a device.

- [Geometry API](https://bloqade.quera.com/docs/reference/bloqade/stable/generated/bloqade/geometry/)
  and [kernel decorator](https://bloqade.quera.com/docs/reference/bloqade/stable/generated/bloqade/geometry/prelude/)
- [Build and preview a task](https://bloqade.quera.com/docs/reference/bloqade/stable/hardware/)
  and [device API](https://bloqade.quera.com/docs/reference/bloqade/stable/generated/bloqade/core/device/)

To construct and submit kernel workloads, start with
[Building tasks with `TaskBuilder`](task_builder.md), the canonical submission
workflow. The older task-object factories are deprecated and remain available
only for backwards compatibility.

## Installation

```bash
uv add bloqade-core
```

See [Installation](install.md) for more details.

## Related tools

See the [Bloqade Lanes compilation guide](https://bloqade.quera.com/docs/compile/)
for atom movement. The earlier [Bloqade Shuttle project](https://github.com/QuEraComputing/bloqade-shuttle)
is deprecated.
