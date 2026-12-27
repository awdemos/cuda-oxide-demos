# cuda-oxide Demos

<!-- product-intro-video -->
<a href="https://github.com/awdemos/cuda-oxide-demos/releases/download/intro-video/awdemos-cuda-oxide-demos-intro.mp4"><img src="https://github.com/awdemos/cuda-oxide-demos/releases/download/intro-video/awdemos-cuda-oxide-demos-preview.gif" alt="CUDA Oxide Demos intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/cuda-oxide-demos/releases/download/intro-video/awdemos-cuda-oxide-demos-intro.mp4">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/cuda-oxide-demos/releases/download/intro-video/awdemos-cuda-oxide-demos-poster.jpg">Poster image</a></p>
<!-- /product-intro-video -->


A Cargo workspace of small Rust examples that write GPU kernels with the [cuda-oxide](https://github.com/NVlabs/cuda-oxide) toolchain. Each example lives in its own numbered directory, from a basic vector addition through ported CUDA samples, machine learning inference, scientific computing, GPU data structures, multi-GPU work, and integrations with common Rust crates.

## Prerequisites

- **A `cuda-oxide` checkout next to this repository.** The workspace manifest declares path dependencies on `cuda-device`, `cuda-host`, `cuda-core`, and `cuda-async`, all pointing at `../cuda-oxide/crates/...`. Nothing in this repository vendors those crates, so nothing builds until that sibling directory exists. Clone cuda-oxide so the layout looks like this:

  ```
  parent/
    cuda-oxide/
    cuda-oxide-demos/
  ```

- **A Rust toolchain new enough for edition 2024** with resolver version 3, which is what the workspace declares. Whatever extra toolchain setup cuda-oxide itself needs (including its `cargo-oxide` command) is documented in the [cuda-oxide README](https://github.com/NVlabs/cuda-oxide).
- **An NVIDIA GPU and driver**, plus whatever CUDA setup cuda-oxide requires. Check the cuda-oxide docs for supported GPU architectures rather than assuming a specific compute capability.
- **Multiple GPUs** for the `06-*` demos in the Multi-GPU section.

## Building and running

From the repository root, with the sibling `cuda-oxide` checkout in place:

```bash
cargo build --workspace
```

To run one demo, build it and then run the binary Cargo produces for that package, for example:

```bash
cargo run --manifest-path 01-hello-world/01a-basic-vecadd/Cargo.toml
```

If cuda-oxide provides its own subcommand for launching GPU targets, follow the instructions in the cuda-oxide README instead; the exact command is not documented in this repository.

## Demo categories

### 01: Hello World (onboarding)

| Demo | Description |
|------|-------------|
| `01a-basic-vecadd` | Vector addition, the smallest end-to-end kernel launch |
| `01b-closure-params` | Passing closure arguments into a kernel |
| `01c-generic-kernel` | A generic kernel instantiated for more than one type |
| `01d-cross-crate` | Kernel defined in a library crate and used from a binary crate; this is the one demo split into `lib` and `bin` workspace members |

### 02: Ported CUDA samples

| Demo | Description |
|------|-------------|
| `02a-matrix-transpose` | Matrix transpose |
| `02b-reduction` | Parallel reduction |
| `02c-parallel-prefix-sum` | Prefix sum (scan) |
| `02d-convolution-2d` | Two-dimensional convolution |
| `02e-nbody` | N-body simulation with pairwise forces |

### 03: Machine learning inference

| Demo | Description |
|------|-------------|
| `03a-mnist-mlp` | Forward pass of a multilayer perceptron (MLP) on MNIST |
| `03b-transformer-attention` | Transformer self-attention |
| `03c-conv2d-im2col` | 2D convolution expressed as image-to-column (im2col) plus matrix multiply |
| `03d-llm-kv-cache` | Key-value (KV) cache handling for large language model (LLM) inference |

### 04: Scientific computing

| Demo | Description |
|------|-------------|
| `04a-heat-diffusion` | Two-dimensional heat diffusion |
| `04b-wave-equation` | Two-dimensional wave equation |
| `04c-monte-carlo-pi` | Monte Carlo estimate of pi |
| `04d-spmv` | Sparse matrix-vector multiply |
| `04e-conjugate-gradient` | Conjugate gradient iterative solver |

### 05: GPU data structures

| Demo | Description |
|------|-------------|
| `05a-prefix-tree` | Prefix tree (trie) |
| `05b-bvh-raytracer` | Ray tracing over a bounding volume hierarchy (BVH) |
| `05c-graph-traversal` | Graph traversal |
| `05d-sorting-networks` | Sorting networks |

### 06: Multi-GPU

These examples need more than one GPU.

| Demo | Description |
|------|-------------|
| `06a-peer-access` | Peer-to-peer (P2P) memory access between GPUs |
| `06b-nccl-wrapper` | Wrapping NCCL, NVIDIA's collective communication library, for all-reduce |
| `06c-pipeline-parallel` | Pipeline parallelism across GPUs |

### 07: Rust ecosystem integration

| Demo | Description |
|------|-------------|
| `07a-ndarray-bridge` | Working with the `ndarray` crate |
| `07b-image-processing` | Image filters using the `image` crate |
| `07c-random-numbers` | Random number generation with the `rand` crate |
| `07d-serde-kernels` | Serialized configuration with the `serde` crate |

## Notes

- The four cuda-oxide dependencies are path dependencies. Switching to published or git sources is not a single-line change: each of `cuda-device`, `cuda-host`, `cuda-core`, and `cuda-async` would need its own source, and you should confirm in the cuda-oxide repository which of them are available that way.
- Each demo's source is in `src/main.rs` (or `src/lib.rs` for `01d-cross-crate/lib`), which is the place to look for what a given example actually does.
- `AGENTS.md` at the repository root contains guidance intended for coding agents working in this tree.
- Licensed under Apache-2.0, as declared in `Cargo.toml` and `LICENSE`.


---

## Related book

**[CUDA Rust in Practice](https://leanpub.com/cuda-rust-in-practice)** by Andrew White: 32 chapters plus 7 appendices on writing SIMT and tensor-core GPU kernels in Rust with cuda-oxide and cuTile-rs: ownership, warps, tiling, GEMM, and fused attention.

Read the free sample and details on [Leanpub](https://leanpub.com/cuda-rust-in-practice). Launch coupon link ($15, 100 copies): https://leanpub.com/cuda-rust-in-practice/c/CR15

All 5 of Andrew White's technical books are also available together in the [Systems and AI Engineering Bundle](https://leanpub.com/b/andrew-white-systems-ai-library) ($45, free samples on each book page).
