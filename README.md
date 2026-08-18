# tensora

A neural network library written from scratch in modern C++23: reverse-mode automatic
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

## Quickstart

Requirements: a C++23 compiler (Apple Clang 15+, Clang 16+, GCC 13+) and CMake 3.20+. Nothing else
— there is no dependency to fetch.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
ctest --test-dir build --output-on-failure
```

That is the whole setup. The third command should end with `100% tests passed, 0 tests failed out
of 56`. To see the library actually learn something, run the smallest example — it needs no data:

```bash
./build/examples/xor
# converged at step 87 with loss 9.802e-04
# final loss 9.802e-04 (tape nodes 12, allocations 24)
```

In-source builds are rejected on purpose; always build into a separate directory.

## Running the tests

`ctest` is the entry point. Each suite is also a standalone binary you can run directly.

```bash
ctest --test-dir build --output-on-failure   # everything
ctest --test-dir build -R attention          # only suites matching a regex
ctest --test-dir build -N                    # list without running
./build/tests/nn_attention_test              # one suite, verbose by default
```

Every suite is registered once per backend built, so `nn_attention_test` and
`nn_attention_test_reference` are the same tests pinned to different kernels — that is how the fast
GEMM stays honest.

To run the gradchecks at their strict tolerance, configure a second directory in double precision:

```bash
cmake -S . -B build-double -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTENSORA_USE_DOUBLE=ON
cmake --build build-double -j && ctest --test-dir build-double
```

Sanitizers need nothing but a flag:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
cmake --build build-asan -j && ctest --test-dir build-asan
```

## Running the examples

| Example | Data | Command |
| ------- | ---- | ------- |
| `xor` | none | `./build/examples/xor` |
| `mnist_mlp` | `examples/mnist_mlp/download.sh` | `./build/examples/mnist_mlp` |
| `mini_transformer` | `examples/mini_transformer/download.sh` | `./build/examples/mini_transformer` |

The download scripts fetch into `~/.cache/tensora/` — outside the repository — and are idempotent.
Both programs also accept the data path as their first argument, or read `TENSORA_MNIST_DIR` /
`TENSORA_TEXT_DIR`.

```bash
./examples/mnist_mlp/download.sh
./build/examples/mnist_mlp                    # ~30 s/epoch, ends at 97.84%

./examples/mini_transformer/download.sh
./build/examples/mini_transformer             # 3000 steps, then prints a sample
```

`mnist_mlp` reports loss, test accuracy and epoch time per epoch; `mini_transformer` prints train
and validation loss every 100 steps and generates text at the end.

## Benchmarks

Off by default, since they only mean anything in an optimised build:

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTENSORA_BUILD_BENCHMARKS=ON
cmake --build build-release -j
./build-release/benchmarks/gemm_bench         # GFLOP/s per backend and size
./build-release/benchmarks/train_step_bench   # forward vs full step, per backend
```

Add `-DTENSORA_USE_ACCELERATE=ON` to include Accelerate in the comparison.

## Build options

| Option | Default | Effect |
| ------ | ------- | ------ |
| `TENSORA_USE_DOUBLE` | `OFF` | `Scalar` becomes `double`; used to run gradchecks at `1e-6` |
| `TENSORA_USE_ACCELERATE` | `OFF` | Compiles the Accelerate backend and makes it the default |
| `TENSORA_BUILD_TESTS` | `ON` | Test suite |
| `TENSORA_BUILD_BENCHMARKS` | `OFF` | `gemm_bench`, `train_step_bench` |
| `TENSORA_BUILD_EXAMPLES` | `ON` | `xor`, `mnist_mlp`, `mini_transformer` |
| `TENSORA_WARNINGS_AS_ERRORS` | `OFF` | `-Werror` with the strict warning set |

## Using it in your own project

There is no install step; add the source tree and link the target.

```cmake
set(TENSORA_BUILD_TESTS OFF)
set(TENSORA_BUILD_EXAMPLES OFF)
add_subdirectory(third_party/tensora)

target_link_libraries(my_app PRIVATE tensora::tensora)
```

One header exposes the whole surface:

```cpp
#include "tensora/tensora.hpp"

using namespace tensora;

Rng rng(42);

nn::Sequential model;
model.emplace<nn::Linear>(784, 256, rng);
model.emplace<nn::ReLU>();
model.emplace<nn::Linear>(256, 10, rng);

optim::Adam optimizer(model.parameters(), {.learning_rate = 1e-3f});

for (const data::Batch& batch : loader) {
    autograd::tape().clear();

    const Variable logits = model.forward(Variable(batch.inputs));
    const Variable loss   = loss::cross_entropy(logits, batch.targets);

    loss.backward();
    optimizer.step();
    optimizer.zero_grad();
}

serialize::save(model, "model.tnsr");
```

## How a training step works

The four lines at the bottom of that loop are the entire engine, in order:

1. `tape().clear()` drops the graph from the previous step. The tape is a Wengert list: nodes are
   appended in execution order and never revisited until the backward pass.
2. `model.forward(...)` runs the ops. Each one computes its output *and* appends a node holding a
   backward closure that captures exactly what its VJP needs — nothing more, so a step allocates
   almost nothing.
3. `loss.backward()` seeds the output gradient with 1 and walks the tape in reverse, accumulating
   into each parameter's `grad()`. Broadcasting is undone in one shared place, so shapes always
   come back matching.
4. `optimizer.step()` reads those gradients and updates the parameters in place;
   `zero_grad()` clears them for the next iteration.

Anything that skips the tape — evaluation, metrics, a manual update — goes inside
`autograd::NoGradGuard`, which stops recording and makes inference allocation-free.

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
