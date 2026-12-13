# Inference

- You are running inside a `bwrap` sandbox, for information about what hardware capabilities the container exposes, check `/nixos-config/`
- For reusable research resources, you may pull them in `./refs/`
- Avoid untracked dynamic memory allocation
- Be wary of growing test complexity, both in code complexity (LOC) and time it takes to run all the tests
