#pragma once

// The public surface of the library, in dependency order. Including this header
// is the supported way to use Tensora; the individual headers stay available for
// translation units that want to include only what they touch.

#include "tensora/version.hpp"

#include "tensora/core/broadcast.hpp"
#include "tensora/core/diagnostics.hpp"
#include "tensora/core/scalar.hpp"
#include "tensora/core/shape.hpp"
#include "tensora/core/storage.hpp"

#include "tensora/tensor/factory.hpp"
#include "tensora/tensor/init.hpp"
#include "tensora/tensor/print.hpp"
#include "tensora/tensor/random.hpp"
#include "tensora/tensor/tensor.hpp"

#include "tensora/backend/accelerate.hpp"
#include "tensora/backend/backend.hpp"
#include "tensora/backend/blocked.hpp"
#include "tensora/backend/reference.hpp"
#include "tensora/backend/thread_pool.hpp"

#include "tensora/autograd/tape.hpp"
#include "tensora/autograd/variable.hpp"

#include "tensora/ops/activation.hpp"
#include "tensora/ops/arith.hpp"
#include "tensora/ops/elementwise.hpp"
#include "tensora/ops/indexing.hpp"
#include "tensora/ops/matmul.hpp"
#include "tensora/ops/reduce.hpp"
#include "tensora/ops/shape.hpp"

#include "tensora/nn/activation.hpp"
#include "tensora/nn/attention.hpp"
#include "tensora/nn/dropout.hpp"
#include "tensora/nn/embedding.hpp"
#include "tensora/nn/language_model.hpp"
#include "tensora/nn/layer_norm.hpp"
#include "tensora/nn/linear.hpp"
#include "tensora/nn/module.hpp"
#include "tensora/nn/sequential.hpp"
#include "tensora/nn/transformer.hpp"

#include "tensora/loss/cross_entropy.hpp"
#include "tensora/loss/mse.hpp"
#include "tensora/loss/reduction.hpp"

#include "tensora/optim/adam.hpp"
#include "tensora/optim/clip.hpp"
#include "tensora/optim/optimizer.hpp"
#include "tensora/optim/scheduler.hpp"
#include "tensora/optim/sgd.hpp"

#include "tensora/data/dataloader.hpp"
#include "tensora/data/dataset.hpp"
#include "tensora/data/mnist.hpp"
#include "tensora/data/text.hpp"

#include "tensora/serialize/state_dict.hpp"
