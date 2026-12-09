/****************************************************************************
*
*    Copyright (c) 2020-2023 Vivante Corporation
*
*    Permission is hereby granted, free of charge, to any person obtaining a
*    copy of this software and associated documentation files (the "Software"),
*    to deal in the Software without restriction, including without limitation
*    the rights to use, copy, modify, merge, publish, distribute, sublicense,
*    and/or sell copies of the Software, and to permit persons to whom the
*    Software is furnished to do so, subject to the following conditions:
*
*    The above copyright notice and this permission notice shall be included in
*    all copies or substantial portions of the Software.
*
*    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
*    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
*    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
*    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
*    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
*    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
*    DEALINGS IN THE SOFTWARE.
*
*****************************************************************************/
#include <cmath>
#include <map>

#include "tim/vx/context.h"
#include "tim/vx/graph.h"
#include "tim/vx/ops.h"
#include "tim/transform/layout_inference.h"
#include "tim/transform/mean_stddev_normalize_fusion.h"
#include "op_impl.h"
#include "vsi_nn_pub.h"
#include "test_utils.h"
#include "third_party/half/half.hpp"
#include "gtest/gtest.h"

// The graphs below are built the way the TFLite VX delegate builds a
// decomposed LayerNorm (MEAN, SQUARED_DIFFERENCE, MEAN, ADD, RSQRT, MUL, MUL,
// SUB, MUL, ADD): parameters of lower rank than the input go through a
// Reshape, and a float16 parameter goes through a DataConvert (DEQUANTIZE).
namespace {
using tim::vx::DataType;
using tim::vx::ShapeType;
using tim::vx::Tensor;
using tim::vx::TensorAttribute;
using tim::vx::TensorSpec;
using GraphPtr = std::shared_ptr<tim::vx::Graph>;
using TensorPtr = std::shared_ptr<Tensor>;

TensorPtr Transient(const GraphPtr& graph, const ShapeType& shape) {
  return graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::TRANSIENT));
}

TensorPtr ConstF32(const GraphPtr& graph, const ShapeType& shape,
                   const std::vector<float>& data) {
  return graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::CONSTANT),
      data.data());
}

// A float16 constant converted to float32 by a DataConvert op.
TensorPtr DequantizedF16(const GraphPtr& graph, const ShapeType& shape,
                         const std::vector<float>& data) {
  std::vector<half_float::half> half_data(data.begin(), data.end());
  auto constant = graph->CreateTensor(
      TensorSpec(DataType::FLOAT16, shape, TensorAttribute::CONSTANT),
      half_data.data());
  auto output = Transient(graph, shape);
  graph->CreateOperation<tim::vx::ops::DataConvert>()
      ->BindInput(constant)
      .BindOutput(output);
  return output;
}

TensorPtr ReshapeTo(const GraphPtr& graph, const TensorPtr& input,
                  const ShapeType& shape) {
  auto output = Transient(graph, shape);
  graph->CreateOperation<tim::vx::ops::Reshape>(shape)
      ->BindInput(input)
      .BindOutput(output);
  return output;
}

template <typename T>
TensorPtr Binary(const GraphPtr& graph, const TensorPtr& a, const TensorPtr& b,
                 const ShapeType& shape) {
  auto output = Transient(graph, shape);
  graph->CreateOperation<T>()->BindInputs({a, b}).BindOutput(output);
  return output;
}

// Decomposed normalization of |x| over tim-vx axes |axes| into |y|, with
// gamma and beta per index of |param_axis|. eps, gamma and beta are reshaped
// to the rank of |x| when their rank is lower.
void BuildDecomposedNorm(const GraphPtr& graph, const TensorPtr& x,
                         const TensorPtr& y, const std::vector<int32_t>& axes,
                         int32_t param_axis, const TensorPtr& eps,
                         const TensorPtr& gamma, const TensorPtr& beta) {
  using namespace tim::vx::ops;
  const ShapeType shape = x->GetShape();
  ShapeType reduced = shape;
  for (int32_t axis : axes) reduced[axis] = 1;
  ShapeType param_shape(shape.size(), 1);
  param_shape[param_axis] = shape[param_axis];
  auto reshaped = [&graph, &shape](const TensorPtr& t, const ShapeType& s) {
    return t->GetShape().size() < shape.size() ? ReshapeTo(graph, t, s) : t;
  };

  auto mean0 = Transient(graph, reduced);
  graph->CreateOperation<ReduceMean>(axes, true)->BindInput(x).BindOutput(
      mean0);
  auto diff = Binary<Sub>(graph, x, mean0, shape);
  auto two = ConstF32(graph, {1}, {2.0f});
  auto square = Binary<Pow>(graph, diff, two, shape);
  auto mean1 = Transient(graph, reduced);
  graph->CreateOperation<ReduceMean>(axes, true)->BindInput(square).BindOutput(
      mean1);
  auto var = Binary<Add>(graph, mean1,
                         reshaped(eps, ShapeType(shape.size(), 1)), reduced);
  auto rstd = Transient(graph, reduced);
  graph->CreateOperation<Rsqrt>()->BindInput(var).BindOutput(rstd);
  auto scale =
      Binary<Multiply>(graph, rstd, reshaped(gamma, param_shape), shape);
  auto mean_scale = Binary<Multiply>(graph, mean0, scale, shape);
  auto shift =
      Binary<Sub>(graph, reshaped(beta, param_shape), mean_scale, shape);
  auto x_scale = Binary<Multiply>(graph, x, scale, shape);
  graph->CreateOperation<Add>()->BindInputs({x_scale, shift}).BindOutput(y);
}

void BuildDecomposedLayerNorm(const GraphPtr& graph, const TensorPtr& x,
                              const TensorPtr& y, int32_t axis,
                              const TensorPtr& eps, const TensorPtr& gamma,
                              const TensorPtr& beta) {
  BuildDecomposedNorm(graph, x, y, {axis}, axis, eps, gamma, beta);
}

std::vector<float> ReferenceLayerNorm(const std::vector<float>& x,
                                      const ShapeType& shape, int32_t axis,
                                      float eps,
                                      const std::vector<float>& gamma,
                                      const std::vector<float>& beta) {
  uint32_t inner = 1, outer = 1, n = shape[axis];
  for (int32_t i = 0; i < axis; i++) inner *= shape[i];
  for (size_t i = axis + 1; i < shape.size(); i++) outer *= shape[i];
  std::vector<float> y(x.size());
  for (uint32_t o = 0; o < outer; o++) {
    for (uint32_t i = 0; i < inner; i++) {
      auto at = [&](uint32_t k) { return (o * n + k) * inner + i; };
      double mean = 0, var = 0;
      for (uint32_t k = 0; k < n; k++) mean += x[at(k)] / n;
      for (uint32_t k = 0; k < n; k++)
        var += (x[at(k)] - mean) * (x[at(k)] - mean) / n;
      for (uint32_t k = 0; k < n; k++)
        y[at(k)] = static_cast<float>((x[at(k)] - mean) / std::sqrt(var + eps) *
                                          gamma[k] + beta[k]);
    }
  }
  return y;
}

// InstanceNorm of |x| of tim-vx shape {C, W, H, N} over W and H.
std::vector<float> ReferenceInstanceNorm(const std::vector<float>& x,
                                         const ShapeType& shape, float eps,
                                         const std::vector<float>& gamma,
                                         const std::vector<float>& beta) {
  const uint32_t c_num = shape[0], hw = shape[1] * shape[2], n_num = shape[3];
  std::vector<float> y(x.size());
  for (uint32_t n = 0; n < n_num; n++) {
    for (uint32_t c = 0; c < c_num; c++) {
      auto at = [&](uint32_t k) { return (n * hw + k) * c_num + c; };
      double mean = 0, var = 0;
      for (uint32_t k = 0; k < hw; k++) mean += x[at(k)] / hw;
      for (uint32_t k = 0; k < hw; k++)
        var += (x[at(k)] - mean) * (x[at(k)] - mean) / hw;
      for (uint32_t k = 0; k < hw; k++)
        y[at(k)] = static_cast<float>((x[at(k)] - mean) / std::sqrt(var + eps) *
                                          gamma[c] + beta[c]);
    }
  }
  return y;
}

std::vector<float> Ramp(size_t size, float start, float step) {
  std::vector<float> data(size);
  for (size_t i = 0; i < size; i++) data[i] = start + step * i;
  return data;
}

std::vector<float> Wave(size_t size) {
  std::vector<float> data(size);
  for (size_t i = 0; i < size; i++)
    data[i] = 3.0f * std::sin(0.37f * i) + 0.1f * (i % 7);
  return data;
}

std::vector<float> RoundToHalf(const std::vector<float>& data) {
  std::vector<float> rounded;
  for (float x : data) rounded.push_back(half_float::half(x));
  return rounded;
}

size_t CountOps(const GraphPtr& graph, int32_t kind) {
  size_t count = 0;
  for (const auto& op : graph->OpVector())
    count += op->impl()->kind_ == kind ? 1 : 0;
  return count;
}

// Run |graph| after layout inference, as the VX delegate does.
std::vector<float> RunInferred(
    std::shared_ptr<tim::vx::Context>& ctx, const GraphPtr& graph,
    const std::map<TensorPtr, std::vector<float>>& inputs,
    const TensorPtr& output) {
  auto transform = tim::transform::LayoutInference(graph, ctx);
  EXPECT_TRUE(transform.first->Compile());
  for (const auto& input : inputs) {
    EXPECT_TRUE(transform.second[input.first]->CopyDataToTensor(
        input.second.data(), input.second.size() * sizeof(float)));
  }
  EXPECT_TRUE(transform.first->Run());
  std::vector<float> result(output->GetSpec().GetElementNum());
  EXPECT_TRUE(transform.second[output]->CopyDataFromTensor(result.data()));
  return result;
}

const float kTolerance = 1e-3f;
}  // namespace

// fp32 TFLite LayerNorm over the innermost axis, [1, 5, 8] in TFLite order.
TEST(MeanStdDevNormalization, layernorm_fp32_delegate_style) {
  auto ctx = tim::vx::Context::Create();
  auto graph = ctx->CreateGraph();
  const ShapeType shape({8, 5, 1});
  const float eps = 1e-5f;
  const auto gamma = Ramp(8, 0.5f, 0.25f), beta = Ramp(8, -0.3f, 0.1f);
  auto x = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::INPUT));
  auto y = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::OUTPUT));
  BuildDecomposedLayerNorm(graph, x, y, 0, ConstF32(graph, {1}, {eps}),
                           ConstF32(graph, {8}, gamma),
                           ConstF32(graph, {8}, beta));

  tim::transform::MeanStdDevNormalization(graph);
  EXPECT_EQ(graph->OpVector().size(), 1u);
  EXPECT_EQ(CountOps(graph, VSI_NN_OP_LAYER_NORM), 1u);

  const auto x_data = Wave(40);
  auto output = RunInferred(ctx, graph, {{x, x_data}}, y);
  auto golden = ReferenceLayerNorm(x_data, shape, 0, eps, gamma, beta);
  EXPECT_TRUE(ArraysMatch(golden, output, kTolerance));
}

// fp32 LayerNorm over a middle axis: TFLite [1, 8, 5], axis 1, gamma [8, 1].
TEST(MeanStdDevNormalization, layernorm_fp32_middle_axis) {
  auto ctx = tim::vx::Context::Create();
  auto graph = ctx->CreateGraph();
  const ShapeType shape({5, 8, 1});
  const float eps = 1e-5f;
  const auto gamma = Ramp(8, 0.5f, 0.25f), beta = Ramp(8, -0.3f, 0.1f);
  auto x = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::INPUT));
  auto y = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::OUTPUT));
  BuildDecomposedLayerNorm(graph, x, y, 1, ConstF32(graph, {1}, {eps}),
                           ConstF32(graph, {1, 8}, gamma),
                           ConstF32(graph, {1, 8}, beta));

  tim::transform::MeanStdDevNormalization(graph);
  EXPECT_EQ(graph->OpVector().size(), 1u);
  EXPECT_EQ(CountOps(graph, VSI_NN_OP_LAYER_NORM), 1u);

  const auto x_data = Wave(40);
  auto output = RunInferred(ctx, graph, {{x, x_data}}, y);
  auto golden = ReferenceLayerNorm(x_data, shape, 1, eps, gamma, beta);
  EXPECT_TRUE(ArraysMatch(golden, output, kTolerance));
}

// fp16 TFLite: two LayerNorms share one dequantized eps. Both are fused and
// every DataConvert and Reshape in front of the parameters is removed.
TEST(MeanStdDevNormalization, layernorm_fp16_shared_eps) {
  auto ctx = tim::vx::Context::Create();
  auto graph = ctx->CreateGraph();
  const ShapeType shape({8, 5, 1});
  const float eps = 1e-5f;
  const auto gamma = Ramp(8, 0.5f, 0.25f), beta = Ramp(8, -0.3f, 0.1f);
  auto x = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::INPUT));
  auto y = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::OUTPUT));
  auto hidden = Transient(graph, shape);
  auto eps_f32 = DequantizedF16(graph, {1}, {eps});
  BuildDecomposedLayerNorm(graph, x, hidden, 0, eps_f32,
                           DequantizedF16(graph, {8}, gamma),
                           DequantizedF16(graph, {8}, beta));
  BuildDecomposedLayerNorm(graph, hidden, y, 0, eps_f32,
                           DequantizedF16(graph, {8}, beta),
                           DequantizedF16(graph, {8}, gamma));

  tim::transform::MeanStdDevNormalization(graph);
  EXPECT_EQ(graph->OpVector().size(), 2u);
  EXPECT_EQ(CountOps(graph, VSI_NN_OP_LAYER_NORM), 2u);

  const auto x_data = Wave(40);
  auto output = RunInferred(ctx, graph, {{x, x_data}}, y);
  const float eps16 = half_float::half(eps);
  const auto gamma16 = RoundToHalf(gamma), beta16 = RoundToHalf(beta);
  auto golden = ReferenceLayerNorm(
      ReferenceLayerNorm(x_data, shape, 0, eps16, gamma16, beta16), shape, 0,
      eps16, beta16, gamma16);
  EXPECT_TRUE(ArraysMatch(golden, output, kTolerance));
}

// Only the first of two LayerNorms sharing a dequantized eps is fused: the
// gamma of the second is a graph input. The shared DataConvert must stay and
// the unfused LayerNorm must still compute correctly.
TEST(MeanStdDevNormalization, layernorm_fp16_partial_fusion) {
  auto ctx = tim::vx::Context::Create();
  auto graph = ctx->CreateGraph();
  const ShapeType shape({8, 5, 1});
  const float eps = 1e-5f;
  const auto gamma = Ramp(8, 0.5f, 0.25f), beta = Ramp(8, -0.3f, 0.1f);
  auto x = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::INPUT));
  auto gamma_in = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, {8}, TensorAttribute::INPUT));
  auto y = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::OUTPUT));
  auto hidden = Transient(graph, shape);
  auto eps_f32 = DequantizedF16(graph, {1}, {eps});
  BuildDecomposedLayerNorm(graph, x, hidden, 0, eps_f32,
                           DequantizedF16(graph, {8}, gamma),
                           DequantizedF16(graph, {8}, beta));
  BuildDecomposedLayerNorm(graph, hidden, y, 0, eps_f32, gamma_in,
                           DequantizedF16(graph, {8}, beta));

  tim::transform::MeanStdDevNormalization(graph);
  EXPECT_EQ(CountOps(graph, VSI_NN_OP_LAYER_NORM), 1u);
  EXPECT_EQ(CountOps(graph, VSI_NN_OP_DATACONVERT), 2u);  // eps, beta of 2nd

  const auto x_data = Wave(40);
  auto output = RunInferred(ctx, graph, {{x, x_data}, {gamma_in, gamma}}, y);
  const float eps16 = half_float::half(eps);
  const auto gamma16 = RoundToHalf(gamma), beta16 = RoundToHalf(beta);
  auto golden = ReferenceLayerNorm(
      ReferenceLayerNorm(x_data, shape, 0, eps16, gamma16, beta16), shape, 0,
      eps16, gamma, beta16);
  EXPECT_TRUE(ArraysMatch(golden, output, kTolerance));
}

// fp32 TFLite InstanceNorm: [1, 5, 3, 4] NHWC, MEAN over H and W, gamma [4].
TEST(MeanStdDevNormalization, instancenorm_fp32_delegate_style) {
  auto ctx = tim::vx::Context::Create();
  auto graph = ctx->CreateGraph();
  const ShapeType shape({4, 3, 5, 1});
  const float eps = 1e-5f;
  const auto gamma = Ramp(4, 0.5f, 0.25f), beta = Ramp(4, -0.3f, 0.1f);
  auto x = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::INPUT));
  auto y = graph->CreateTensor(
      TensorSpec(DataType::FLOAT32, shape, TensorAttribute::OUTPUT));
  BuildDecomposedNorm(graph, x, y, {1, 2}, 0, ConstF32(graph, {1}, {eps}),
                      ConstF32(graph, {4}, gamma), ConstF32(graph, {4}, beta));

  tim::transform::MeanStdDevNormalization(graph);
  EXPECT_EQ(graph->OpVector().size(), 1u);
  EXPECT_EQ(CountOps(graph, VSI_NN_OP_INSTANCE_NORM), 1u);

  const auto x_data = Wave(60);
  auto output = RunInferred(ctx, graph, {{x, x_data}}, y);
  auto golden = ReferenceInstanceNorm(x_data, shape, eps, gamma, beta);
  EXPECT_TRUE(ArraysMatch(golden, output, kTolerance));
}
