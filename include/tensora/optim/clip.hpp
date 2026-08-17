#pragma once

#include "tensora/optim/optimizer.hpp"

namespace tensora::optim {

// Rescales every gradient by one shared factor so the L2 norm over all
// parameters lands on max_norm. Clipping per parameter instead would change the
// direction of the update, not just its length. Returns the norm before clipping.
Scalar clip_grad_norm(std::span<Parameter* const> parameters, Scalar max_norm);

} // namespace tensora::optim
