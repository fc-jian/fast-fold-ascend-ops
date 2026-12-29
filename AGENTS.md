# Working on the kernels

- Read [the contracts](docs/operators.md) first. Keep the C ABI, device source, optional Python binding and numerical tests in sync. Use `ff_` for public symbols and bump the ABI for incompatible changes.
- Run `python3 -B -m unittest discover -s tests -v` on a CPU. For device changes, also follow the [build and verification steps](README.md#build) on one assigned NPU.
- Use synthetic inputs. Keep model adapters, checkpoints, build products and machine-specific settings outside this library.
