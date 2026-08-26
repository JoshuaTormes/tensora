#include "tensora/nn/conv2d.hpp"

#include "tensora/ops/reduce.hpp"
#include "tensora/tensor/factory.hpp"

#include "gradcheck/gradcheck.hpp"
#include "tensora_test.hpp"

using namespace tensora;
using tensora::ops::Window;
using tensora::test::gradcheck_parameters;
using tensora::test::gradcheck_tolerance;

namespace {

// The oracle: convolution written the way the definition reads, with every loop
// spelled out. Conv2d takes the im2col shortcut, so this is what keeps it
// honest — the same role ReferenceBackend plays for the blocked GEMM.
Tensor convolve_directly(const Tensor& input, const Tensor& weight, const Tensor& bias,
                         const Window& window) {
    const Index batch      = input.extent(0);
    const Index in_channels = input.extent(1);
    const Index height     = input.extent(2);
    const Index width      = input.extent(3);
    const Index out_channels = weight.extent(1);

    const Index out_h = (height + 2 * window.padding - window.kernel_h) / window.stride + 1;
    const Index out_w = (width + 2 * window.padding - window.kernel_w) / window.stride + 1;

    Tensor out(Shape{batch, out_channels, out_h, out_w});
    out.fill(0);

    for (Index n = 0; n < batch; ++n) {
        for (Index oc = 0; oc < out_channels; ++oc) {
            for (Index oh = 0; oh < out_h; ++oh) {
                for (Index ow = 0; ow < out_w; ++ow) {
                    Scalar total = bias.defined() ? bias.flat(oc) : 0;
                    for (Index ic = 0; ic < in_channels; ++ic) {
                        for (Index ki = 0; ki < window.kernel_h; ++ki) {
                            for (Index kj = 0; kj < window.kernel_w; ++kj) {
                                const Index ih = oh * window.stride - window.padding + ki;
                                const Index iw = ow * window.stride - window.padding + kj;
                                if (ih < 0 || ih >= height || iw < 0 || iw >= width) {
                                    continue;
                                }
                                const Index row =
                                    (ic * window.kernel_h + ki) * window.kernel_w + kj;
                                total += input.flat(((n * in_channels + ic) * height + ih) * width + iw) *
                                         weight.flat(row * out_channels + oc);
                            }
                        }
                    }
                    out.flat(((n * out_channels + oc) * out_h + oh) * out_w + ow) = total;
                }
            }
        }
    }
    return out;
}

} // namespace

TENSORA_TEST(conv2d_output_shape_is_the_window_geometry) {
    Rng          rng(1);
    nn::Conv2d   layer(3, 5, Window{3, 3, 2, 1}, rng);
    const Tensor input = normal(Shape{2, 3, 13, 17}, 0, 1, rng);

    const Variable out = layer.forward(Variable(input));
    TT_REQUIRE(out.shape().rank() == 4);
    TT_CHECK_EQ(out.shape()[0], 2);
    TT_CHECK_EQ(out.shape()[1], 5);
    TT_CHECK_EQ(out.shape()[2], 7);  // (13 + 2 - 3) / 2 + 1
    TT_CHECK_EQ(out.shape()[3], 9);  // (17 + 2 - 3) / 2 + 1
}

TENSORA_TEST(conv2d_matches_a_directly_written_convolution) {
    Rng rng(2);

    // Deliberately ragged: asymmetric channels, non-square input, stride and
    // padding both engaged, so no accidental symmetry can hide a wrong index.
    const Window window{3, 3, 2, 1};
    nn::Conv2d   layer(3, 5, window, rng);
    const Tensor input = normal(Shape{2, 3, 13, 17}, 0, 1, rng);

    const Tensor actual = layer.forward(Variable(input)).value();
    const Tensor oracle = convolve_directly(input, layer.weight().value(),
                                            layer.bias()->value(), window);

    TT_REQUIRE(actual.size() == oracle.size());
    for (Index i = 0; i < actual.size(); ++i) {
        TT_CHECK_NEAR(actual.flat(i), oracle.flat(i), 1e-4);
    }
}

TENSORA_TEST(conv2d_without_bias_omits_the_parameter) {
    Rng        rng(3);
    nn::Conv2d layer(2, 4, Window{3, 3}, rng, false);

    TT_CHECK(layer.bias() == nullptr);
    TT_CHECK_EQ(layer.parameters().size(), 1u);
    TT_CHECK_EQ(layer.named_parameters()[0].name, std::string("weight"));
}

TENSORA_TEST(conv2d_rejects_mismatched_channels) {
    Rng        rng(4);
    nn::Conv2d layer(3, 4, Window{3, 3}, rng);

    TT_REQUIRE_THROWS(layer.forward(Variable(normal(Shape{1, 2, 8, 8}, 0, 1, rng))), ShapeError);
    TT_REQUIRE_THROWS(layer.forward(Variable(normal(Shape{3, 8, 8}, 0, 1, rng))), ShapeError);
}

TENSORA_TEST(conv2d_gradcheck_on_weight_and_bias) {
    Rng          rng(5);
    nn::Conv2d   layer(2, 3, Window{3, 3, 2, 1}, rng);
    const Tensor input = normal(Shape{2, 2, 6, 7}, 0, 1, rng);

    const Scalar worst = gradcheck_parameters(layer.parameters(), [&layer, &input] {
        return ops::sum(layer.forward(Variable(input)));
    });
    TT_CHECK_NEAR(worst, 0, gradcheck_tolerance);
}
