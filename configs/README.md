# Experiment configurations

Store one human-readable configuration per reproducible run here. Each configuration should record at least:

- experiment name and collection;
- data split and preprocessing version;
- model and feature settings;
- random seed;
- training budget; and
- expected output directory under `outputs/runs/`.

Add concrete configuration files when the corresponding training runner is implemented; avoid configuration files
that are not consumed by code.

