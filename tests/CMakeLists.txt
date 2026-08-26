# =============================================================================
# tests/CMakeLists.txt — one suite per module; each phase adds its own.
# =============================================================================

# F00 Bootstrap
tensora_add_test(smoke_test smoke/smoke_test.cpp)

# F01 Core
tensora_add_test(core_shape_test core/shape_test.cpp)
tensora_add_test(core_broadcast_test core/broadcast_test.cpp)
tensora_add_test(core_storage_test core/storage_test.cpp)

# F02 Tensor
tensora_add_test(tensor_tensor_test tensor/tensor_test.cpp)
tensora_add_test(tensor_view_test tensor/view_test.cpp)
tensora_add_test(tensor_random_test tensor/random_test.cpp)
tensora_add_test(tensor_init_test tensor/init_test.cpp)

# F03 Backend
tensora_add_test(backend_reference_test backend/reference_test.cpp)

# F04 Autograd
tensora_add_test(autograd_tape_test autograd/tape_test.cpp)

# F05 Ops
tensora_add_test(ops_forward_test ops/forward_test.cpp)
tensora_add_test(ops_gradcheck_test ops/gradcheck_test.cpp)

# F06 Modules
tensora_add_test(nn_module_test nn/module_test.cpp)
tensora_add_test(nn_linear_test nn/linear_test.cpp)

# F07 Losses and optimisers
tensora_add_test(loss_cross_entropy_test loss/cross_entropy_test.cpp)
tensora_add_test(optim_optim_test optim/optim_test.cpp)

# F08 Data
tensora_add_test(data_dataloader_test data/dataloader_test.cpp)
tensora_add_test(data_mnist_test data/mnist_test.cpp)

# F09 Transformer layers
tensora_add_test(nn_layer_norm_test nn/layer_norm_test.cpp)
tensora_add_test(nn_embedding_test nn/embedding_test.cpp)
tensora_add_test(nn_attention_test nn/attention_test.cpp)
tensora_add_test(nn_transformer_test nn/transformer_test.cpp)

# F10 Mini-Transformer
tensora_add_test(data_text_test data/text_test.cpp)
tensora_add_test(e2e_transformer_overfit_test e2e/transformer_overfit_test.cpp)

# F11 Performance
tensora_add_test(backend_thread_pool_test backend/thread_pool_test.cpp)
tensora_add_test(backend_blocked_test backend/blocked_test.cpp)
tensora_add_test(backend_accelerate_test backend/accelerate_test.cpp)

# F12 Serialisation
tensora_add_test(serialize_state_dict_test serialize/state_dict_test.cpp)

# F13 Convolution
tensora_add_test(ops_conv_test ops/conv_test.cpp)
tensora_add_test(nn_conv2d_test nn/conv2d_test.cpp)
tensora_add_test(nn_pooling_test nn/pooling_test.cpp)
