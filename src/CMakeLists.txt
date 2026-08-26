# =============================================================================
# src/CMakeLists.txt — each phase appends its own sources to the core target.
# =============================================================================

target_sources(tensora PRIVATE
    # F01 Core
    core/diagnostics.cpp
    core/shape.cpp
    core/broadcast.cpp
    core/storage.cpp

    # F02 Tensor
    tensor/tensor.cpp
    tensor/factory.cpp
    tensor/random.cpp
    tensor/init.cpp
    tensor/print.cpp

    # F03 Backend
    backend/backend.cpp
    backend/reference.cpp

    # F11 Performance backends
    backend/thread_pool.cpp
    backend/blocked.cpp
    backend/accelerate.cpp

    # F04 Autograd
    autograd/tape.cpp
    autograd/variable.cpp

    # F05 Ops
    ops/common.cpp
    ops/arith.cpp
    ops/elementwise.cpp
    ops/reduce.cpp
    ops/matmul.cpp
    ops/shape.cpp
    ops/activation.cpp
    ops/indexing.cpp

    # F13 Convolution
    ops/conv.cpp
    nn/conv2d.cpp
    nn/pooling.cpp

    # F06 Modules
    nn/module.cpp
    nn/linear.cpp
    nn/activation.cpp
    nn/sequential.cpp
    nn/layer_norm.cpp
    nn/embedding.cpp
    nn/dropout.cpp
    nn/attention.cpp
    nn/transformer.cpp
    nn/language_model.cpp

    # F07 Losses and optimisers
    loss/reduction.cpp
    loss/mse.cpp
    loss/cross_entropy.cpp
    optim/optimizer.cpp
    optim/sgd.cpp
    optim/adam.cpp
    optim/scheduler.cpp
    optim/clip.cpp

    # F12 Serialisation
    serialize/state_dict.cpp

    # F08 Data
    data/dataset.cpp
    data/dataloader.cpp
    data/mnist.cpp
    data/text.cpp
)
