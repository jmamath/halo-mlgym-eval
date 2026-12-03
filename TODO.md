# TODO

- Expanding the evaluation to other MLGym tasks: restore what they need from upstream commit `9d40c1b` (task configs and `data/` folders, `mlgym/evaluation/`, tools, full Dockerfile), e.g. `git checkout 9d40c1b -- <paths>`.
- Reproducible runs: `mlgym-heldout:slim` is built for arm64 (Mac) and used for development only. When moving to a Hugging Face server, pick the image to use: its architecture (`docker buildx build --platform linux/amd64 ...` for x86_64) and how the MLGym task container fits with the public Halo image.
