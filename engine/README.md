# engine/

The inference engine and its OpenAI/Anthropic-compatible server, derived from [Project Maya](https://github.com/mw00/project-maya) v1.2.17 (MIT).

- `src/ds4/`: `maya-ds4`, the DeepSeek-V4.1-Flash engine (C++/CUDA, CPU expert lane). This is where most of voltaseek's work lives.
- `serve/`: the Python server (prompt format, prompt memo, restore points, loop guard).
- Everything else (other model engines, tools, tests) is kept as in upstream so the build system stays intact.

See the [top-level README](../README.md) and [docs/](../docs) for what voltaseek changed and why. The original Project Maya README is in [docs/maya/README.md](docs/maya/README.md).
