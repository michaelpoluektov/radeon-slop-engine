# Engine

- Get rid of `ROCm`
- Investigate RAM usage improvements
- Wire in harness
- Wire in caching (cache default `pi` tools and system prompt)
- Steering vectors?
- Fully explicit caching
- Another research pass to optimize everything? `B=2` for example

# Harness

- Create harness
- Sandbox: full read access, restricted write access
- Compaction

# System

- Reduce 4GB display limit thingy?
- OS memory contention

# Model

- Quantize model manually to fill out 20GiB budget
- Investigate quant scheme that works better for prefill?
- Fine tune to match harness
- Long term research: "sleep"?
