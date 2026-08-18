# tensora

A neural network library written from scratch in modern C++20: reverse-mode automatic
differentiation, an n-dimensional tensor with views and broadcasting, a pluggable BLAS-shaped
backend with a hand-written blocked GEMM, and enough layers to train an MLP or a decoder-only
Transformer. No third-party dependency — the library links against libc++ and libSystem only.

```
$ otool -L build/examples/xor
	/usr/lib/libc++.1.dylib
	/usr/lib/libSystem.B.dylib
```

## Why it exists

Every abstraction here is built rather than imported, so the gradient of a `matmul` and the
packing of a GEMM panel are both readable in one place. The architecture is layered so that a new
operator or layer plugs in without touching the engine underneath it — a claim measured, not
asserted (see *Extensibility*).

## Architecture

The dependency graph is strictly one-directional; each layer knows only about the ones above it.

```
core/       Scalar, Shape, Dims, broadcasting rules, Storage, diagnostics
tensor/     Tensor (shape + strides + shared storage), factories, init, random, print
backend/    Backend interface: reference, blocked (NEON + threads), Accelerate
autograd/   Tape (Wengert list) + Variable; type-erased backward closures
ops/        Differentiable operators; every VJP lives beside its forward
nn/         Module tree, Linear, activations, LayerNorm, Embedding, Attention, Transformer
loss/       MSE, cross-entropy, reduction policy
optim/      SGD, Adam, gradient clipping, LR schedules
data/       Dataset/DataLoader, MNIST and text corpora
serialize/  Versioned binary state_dict
```

**Tensor** is a view: shape, strides and offset over a reference-counted `Storage`. `reshape`,
`permute`, `transpose`, `slice` and `broadcast_to` are all zero-copy; `contiguous()` materialises
only when it must, and its copy walks whole contiguous runs rather than decoding strides per
element.

**Autograd** records onto a global tape. Each node stores a backward closure in a 512-byte inline
buffer, so a training step allocates nothing for the graph. Broadcasting is handled once: every
binary VJP funnels through a single `reduce_to_shape`, so no operator can get it wrong
individually.

**Backend** is the only place that touches raw memory in bulk. `ReferenceBackend` is the oracle
the tests compare against; `BlockedBackend` is what you train on; `AccelerateBackend` is compiled
in only when `TENSORA_USE_ACCELERATE=ON`. Swapping it is one call:

```cpp
backend::set(std::make_unique<backend::BlockedBackend>());
```

**Modules** own their parameters and sub-modules by name, so `named_parameters()` yields
`"blocks.0.attention.query.weight"` and a checkpoint is just that map on disk.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| Option | Default | Effect |
| ------ | ------- | ------ |
| `TENSORA_USE_DOUBLE` | `OFF` | `Scalar` becomes `double`; used to run gradchecks at `1e-6` |
| `TENSORA_USE_ACCELERATE` | `OFF` | Compiles the Accelerate backend and makes it the default |
| `TENSORA_BUILD_TESTS` | `ON` | Test suite |
| `TENSORA_BUILD_BENCHMARKS` | `OFF` | `gemm_bench`, `train_step_bench` |
| `TENSORA_BUILD_EXAMPLES` | `ON` | `xor`, `mnist_mlp`, `mini_transformer` |
| `TENSORA_WARNINGS_AS_ERRORS` | `OFF` | `-Werror` with the strict warning set |

Tests run against every backend built: `ctest` registers each suite once for the default backend,
once with `TENSORA_BACKEND=reference`, and once more for `blocked` when Accelerate is enabled.

## Usage

```cpp
#include "tensora/tensora.hpp"

using namespace tensora;

Rng rng(42);

nn::Sequential model;
model.emplace<nn::Linear>(784, 256, rng);
model.emplace<nn::ReLU>();
model.emplace<nn::Linear>(256, 10, rng);

optim::Adam optimizer(model.parameters(), {.learning_rate = 1e-3f});

for (const auto& batch : loader) {
    autograd::tape().clear();

    const Variable logits = model.forward(Variable(batch.inputs));
    const Variable loss   = loss::cross_entropy(logits, batch.targets);

    loss.backward();
    optimizer.step();
    optimizer.zero_grad();
}

serialize::save(model, "model.tnsr");
```

## Correctness

Every differentiable operator and every parameterised module has a gradcheck against central
finite differences, run in a `TENSORA_USE_DOUBLE=ON` build where the tolerance is `1e-6`. Beyond
that: the blocked GEMM is compared bitwise between 1 and 8 threads and elementwise against the
reference on deliberately ragged shapes (`{200,3,300}`, `{1,257,511}`, …); attention is checked
against a directly written softmax(QKᵀ/√d)V; causality is tested by editing a token and requiring
every earlier output to be unchanged; and the whole suite runs clean under AddressSanitizer,
UndefinedBehaviorSanitizer and ThreadSanitizer.

## Measured results

Apple M1, single socket, `RelWithDebInfo`, `Scalar = float`.

### GEMM (`benchmarks/gemm_bench`)

Square `C = A·B`, GFLOP/s, median of 5 runs.

| Size | Reference | Blocked ×1 | Blocked ×8 | Accelerate |
| ---- | --------- | ---------- | ---------- | ---------- |
| 128³ | 1.78 | 55.2 | 63.4 | 1027 |
| 256³ | 1.70 | 75.2 | 91.9 | 1209 |
| 512³ | 1.62 | 79.5 | 180.3 | 2033 |
| 1024³ | 1.51 | 79.7 | **283.4** | 2063 |

The blocked kernel is **188× the reference** at 1024³. It is *not* within 2× of Accelerate, and it
cannot be: Accelerate dispatches to the AMX coprocessor, which has no public instruction encoding.
Against what is reachable — one P-core's NEON fp32 peak — the single-threaded kernel runs at about
78% of the ceiling. The three increments that got it there were cache blocking with packed panels
(1.5 → 79.5), the 8×8 NEON micro-kernel, and threading over row blocks (79.5 → 283).

### Training step (`benchmarks/train_step_bench`)

| Model | Backend | Forward | Full step |
| ----- | ------- | ------- | --------- |
| MLP 784-256-10, batch 128 | reference | 32.1 ms | 59.9 ms |
| MLP 784-256-10, batch 128 | blocked | 0.77 ms | **2.05 ms** |
| Transformer d128 L4 ctx64, batch 16 | reference | 995 ms | 2715 ms |
| Transformer d128 L4 ctx64, batch 16 | blocked | 81.8 ms | **194.5 ms** |

Profiling after the GEMM work showed the cost had moved entirely out of GEMM and into strided
walks — `clone` 28%, `sum_over` 19%, stride decoding 10%. Both now detect the trailing contiguous
run and move whole blocks, which halved the Transformer step.

### Examples

| Example | Result |
| ------- | ------ |
| `xor` | converges at step 87, final loss `9.80e-04`; 12 tape nodes, 24 allocations per step |
| `mnist_mlp` | **97.84%** test accuracy |
| `mini_transformer` | tiny-Shakespeare validation loss 2.457 → 1.994 over 3000 steps; samples reproduce speaker headers, line breaks and mostly-English words |

## Extensibility

The layering claim was tested rather than assumed. A `Conv2d` (im2col + one `matmul`, with col2im
as the VJP of `unfold`) was drafted on a throwaway branch and had to touch only `ops/` and `nn/` —
five new files, two lines of CMake, and **zero modifications** to core, tensor, autograd or
backend. It passed a gradcheck on its parameters on the first run. The draft was then discarded;
the record is in `specs/plans/2026-08-17_tensora-nn-library-v1/plano.md`.

## Layout

```
include/tensora/   Public headers, one directory per layer
src/               Implementation, mirroring include/
tests/             Suite + test framework + gradcheck harness
examples/          xor, mnist_mlp, mini_transformer
benchmarks/        gemm_bench, train_step_bench
specs/plans/       Specification and execution plan for the library
```
