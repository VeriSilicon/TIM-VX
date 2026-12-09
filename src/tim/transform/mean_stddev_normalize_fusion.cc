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
#include <algorithm>
#include <stdarg.h>
#include "tim/transform/mean_stddev_normalize_fusion.h"
#include "tim/vx/context.h"
#include "tim/vx/graph.h"
#include "tim/vx/operation.h"
#include "tim/vx/ops/layernormalization.h"
#include "tim/vx/ops/instancenormalization.h"
#include "builtin_op_impl.h"

namespace tim {
namespace transform {
enum {
  NORMALIZATION_INDEX_MEAN_0 = 0,
  NORMALIZATION_INDEX_SUB_0 = 1,
  NORMALIZATION_INDEX_MUL_2 = 2,
  NORMALIZATION_INDEX_POW = 3,
  NORMALIZATION_INDEX_MEAN_1 = 4,
  NORMALIZATION_INDEX_ADD_0 = 5,
  NORMALIZATION_INDEX_RSQRT = 6,
  NORMALIZATION_INDEX_MUL_0 = 7,
  NORMALIZATION_INDEX_MUL_1 = 8,
  NORMALIZATION_INDEX_ADD_1 = 9,
  NORMALIZATION_INDEX_SUB_1 = 10
};

//Determine whether the needed opkind is in given consumer op list
bool OpkindInConsumers(std::vector<std::shared_ptr<vx::Operation>> consumers,
                       int32_t op_id) {
  if (consumers.size() == 1 && consumers[0]->impl()->kind_ != op_id) {
    return false;
  }
  auto op_iter = std::find_if(consumers.begin(), consumers.end(),
                              [op_id](std::shared_ptr<vx::Operation> oper) {
                                return oper.get()->impl()->kind_ == op_id;
                              });
  return op_iter != consumers.end();
}

// Check if one of op's consumers has already in list.
// Only if the consumer is same to the compared one with given index
// can be considered as pattern matched.
bool OpInConsumer(const std::shared_ptr<vx::Graph>& graph,
                  const std::shared_ptr<vx::Operation>& current,
                  const std::shared_ptr<vx::Operation>& compared) {
  auto output_tensor = current->impl()->OutputsTensor()[0];
  auto ops = graph->GetConsumersOp(output_tensor);
  for (auto op : ops) {
    if (op == compared) {
      return true;
    }
  }
  return false;
}

// Determine whether the current op is suitable for pattern matching with specified
// consumers. The possible ops will be stored in a temporary vector created during
// each Pattern Matching. Special situation that the consumer has already in list will
// NOT be concerned in this function.
bool UpdateTempVector(std::vector<std::shared_ptr<vx::Operation>>& temp,
                      int32_t curr_index,
                      const std::shared_ptr<vx::Graph>& graph,
                      std::vector<int32_t> op_kind) {
  auto outputs = temp[curr_index]->impl()->OutputsTensor();
  auto ops = graph->GetConsumersOp(outputs[0]);
  if (outputs.size() > 1 || ops.size() != op_kind.size() || op_kind.size() > 2)
    return false;
  else {
    for (int32_t op_k : op_kind) {
      if (!OpkindInConsumers(ops, op_k)) return false;
    }
    if (op_kind.size() == 2) {
      int32_t first_index = ops[0]->impl()->kind_ == op_kind[0] ? 0 : 1;
      //push back ops as same order as need
      temp.push_back(graph->GetConsumersOp(outputs[0])[first_index]);
      temp.push_back(graph->GetConsumersOp(outputs[0])[1 - first_index]);
    } else {
      temp.push_back(ops[0]);
    }
    return true;
  }
}

// Remove ops and tensors in each matched normlization patten
void RemoveTensorsAndOps(
    std::shared_ptr<vx::Graph>& graph,
    const std::vector<std::shared_ptr<vx::Operation>>& norm_ops) {
  for (uint32_t i = 0; i < norm_ops.size(); i++) {
   auto it =
        std::remove_if(graph->OpVector().begin(), graph->OpVector().end(),
                       [norm_ops, i](std::shared_ptr<vx::Operation> oper) {
                         return oper == norm_ops[i];
                       });
    if (it != graph->OpVector().end()) {
      graph->OpVector().erase(it);
    }  // Remove current op from op_vector_
    auto input_tensors = norm_ops[i]->impl()->InputsTensor();
    auto output_tensors = norm_ops[i]->impl()->OutputsTensor();

    switch (i) {
      case NORMALIZATION_INDEX_MEAN_0:
      case NORMALIZATION_INDEX_SUB_0:
      case NORMALIZATION_INDEX_MUL_1:
        for (auto tensor : input_tensors) {
          if (tensor->GetSpec().attr_ == vx::TensorAttribute::CONSTANT)
            graph->TensorConsumer().erase(tensor);
          else {
            it = std::find_if(
                graph->TensorConsumer()[tensor].begin(),
                graph->TensorConsumer()[tensor].end(),
                [i, norm_ops](std::shared_ptr<vx::Operation> oper) {
                  return oper == norm_ops[i];
                });
            if (it != graph->TensorConsumer()[tensor].end())
              graph->TensorConsumer()[tensor].erase(it);
            if (graph->TensorConsumer()[tensor].empty())
              graph->TensorConsumer().erase(tensor);
          }
          graph->TensorProducer().erase(output_tensors[0]);
        }
        break;
      case NORMALIZATION_INDEX_ADD_1:
        break;
      default:
        for (auto tensor : input_tensors) {
          if (tensor->GetSpec().attr_ != vx::TensorAttribute::CONSTANT) {
            if (graph->TensorProducer()[tensor] != nullptr) {
              auto it =
                  std::find(graph->OpVector().begin(), graph->OpVector().end(),
                            graph->GetProducerOp(tensor));
              graph->OpVector().erase(it);
              graph->TensorProducer().erase(tensor);
            }
          }
          graph->TensorConsumer().erase(tensor);
          for (auto tensor : output_tensors)
            graph->TensorProducer().erase(tensor);
        }
        break;
    }
  }
}

bool CheckMul0(const std::shared_ptr<vx::Graph>& graph,
               std::vector<std::shared_ptr<vx::Operation>>& norm_ops) {
  auto mul0_output_tensor =
      norm_ops[NORMALIZATION_INDEX_MUL_0]->impl()->OutputsTensor();
  auto mul0_consumers = graph->GetConsumersOp(mul0_output_tensor[0]);
  if (mul0_output_tensor.size() > 1 || mul0_consumers.size() != 2 ||
      mul0_consumers[0]->impl()->kind_ != 1 ||
      mul0_consumers[1]->impl()->kind_ != 1)
    return false;
  if (!OpInConsumer(graph, norm_ops[NORMALIZATION_INDEX_MUL_0],
                    norm_ops[NORMALIZATION_INDEX_MUL_2]))
    return false;
  int32_t mul1_index = graph->GetConsumersOp(mul0_output_tensor[0])[0] ==
                               norm_ops[NORMALIZATION_INDEX_MUL_2]
                           ? 1
                           : 0;
  norm_ops.push_back(mul0_consumers[mul1_index]);
  return true;
}

bool CheckMean0Sub0Mul1SameInput(
    std::vector<std::shared_ptr<vx::Operation>>& norm_ops) {
  auto mean0_inputs_tensors =
      norm_ops[NORMALIZATION_INDEX_MEAN_0]->impl()->InputsTensor();
  auto sub0_inputs_tensors =
      norm_ops[NORMALIZATION_INDEX_SUB_0]->impl()->InputsTensor();
  auto mul1_inputs_tensors =
      norm_ops[NORMALIZATION_INDEX_MUL_1]->impl()->InputsTensor();
  std::sort(mean0_inputs_tensors.begin(), mean0_inputs_tensors.end());
  std::sort(sub0_inputs_tensors.begin(), sub0_inputs_tensors.end());
  std::sort(mul1_inputs_tensors.begin(), mul1_inputs_tensors.end());
  std::vector<std::shared_ptr<vx::Tensor>> intersect1, intersect2;
  std::set_intersection(mean0_inputs_tensors.begin(),
                        mean0_inputs_tensors.end(), sub0_inputs_tensors.begin(),
                        sub0_inputs_tensors.end(),
                        std::back_inserter(intersect1));
  std::set_intersection(sub0_inputs_tensors.begin(), sub0_inputs_tensors.end(),
                        mul1_inputs_tensors.begin(), mul1_inputs_tensors.end(),
                        std::back_inserter(intersect2));
  if (intersect2.empty())
    return false;
  else
    return true;
}

// eps, gamma and beta of a matched pattern, converted to float32, and the ops
// between each of them and the norm op (see FindParamConstant).
// The buffers are allocated by ovxlib and released with vsi_nn_Free.
struct NormParams {
  float* eps = nullptr;
  float* gamma = nullptr;
  float* beta = nullptr;
  std::vector<std::vector<std::shared_ptr<vx::Operation>>> chains;
};

void FreeNormParams(NormParams& params) {
  vsi_nn_Free(params.eps);
  vsi_nn_Free(params.gamma);
  vsi_nn_Free(params.beta);
  params = NormParams();
}

// The eps, gamma, beta and Pow exponent operands of a matched pattern.
struct NormOperands {
  std::shared_ptr<vx::Tensor> eps;
  std::shared_ptr<vx::Tensor> gamma;
  std::shared_ptr<vx::Tensor> beta;
  std::shared_ptr<vx::Tensor> exponent;
};

// Find the operands of a matched pattern and check what the structural match
// does not: both reductions are means over the same axes with kept dims, and
// every op takes the pattern tensors in LayerNorm order (Sub1 = beta - Mul2).
bool FindNormOperands(
    const std::shared_ptr<vx::Graph>& graph,
    const std::vector<std::shared_ptr<vx::Operation>>& norm_ops,
    NormOperands& operands) {
  const auto& mean0 =
      norm_ops[NORMALIZATION_INDEX_MEAN_0]->impl()->node()->nn_param.reduce;
  const auto& mean1 =
      norm_ops[NORMALIZATION_INDEX_MEAN_1]->impl()->node()->nn_param.reduce;
  if (mean0.type != VSI_NN_REDUCE_MEAN || mean1.type != VSI_NN_REDUCE_MEAN ||
      !mean0.keep_dim || !mean1.keep_dim || mean0.axis_num != mean1.axis_num ||
      !std::equal(mean0.axis, mean0.axis + mean0.axis_num, mean1.axis)) {
    VSILOGW("Skip mean-stddev normalization fusion: reductions are not means "
            "over the same axes.");
    return false;
  }

  auto inputs = [&norm_ops](int32_t index) {
    return norm_ops[index]->impl()->InputsTensor();
  };
  auto produced_by = [&graph, &norm_ops](const std::shared_ptr<vx::Tensor>& t,
                                         int32_t index) {
    return graph->GetProducerOp(t) == norm_ops[index];
  };
  auto src = inputs(NORMALIZATION_INDEX_MEAN_0)[0];
  auto sub0 = inputs(NORMALIZATION_INDEX_SUB_0);
  auto pow = inputs(NORMALIZATION_INDEX_POW);
  auto add0 = inputs(NORMALIZATION_INDEX_ADD_0);
  auto mul0 = inputs(NORMALIZATION_INDEX_MUL_0);
  auto mul1 = inputs(NORMALIZATION_INDEX_MUL_1);
  auto sub1 = inputs(NORMALIZATION_INDEX_SUB_1);
  if (sub0.size() != 2 || pow.size() != 2 || add0.size() != 2 ||
      mul0.size() != 2 || mul1.size() != 2 || sub1.size() != 2) {
    VSILOGW("Skip mean-stddev normalization fusion: unexpected input count.");
    return false;
  }
  int32_t eps_index = produced_by(add0[0], NORMALIZATION_INDEX_MEAN_1) ? 1 : 0;
  int32_t gamma_index = produced_by(mul0[0], NORMALIZATION_INDEX_RSQRT) ? 1 : 0;
  if (std::find(sub0.begin(), sub0.end(), src) == sub0.end() ||
      std::find(mul1.begin(), mul1.end(), src) == mul1.end() ||
      !produced_by(pow[0], NORMALIZATION_INDEX_SUB_0) ||
      !produced_by(add0[1 - eps_index], NORMALIZATION_INDEX_MEAN_1) ||
      !produced_by(mul0[1 - gamma_index], NORMALIZATION_INDEX_RSQRT) ||
      !produced_by(sub1[1], NORMALIZATION_INDEX_MUL_2)) {
    VSILOGW("Skip mean-stddev normalization fusion: operands are not in "
            "LayerNorm order.");
    return false;
  }
  operands.eps = add0[eps_index];
  operands.gamma = mul0[gamma_index];
  operands.beta = sub1[0];
  operands.exponent = pow[1];
  return true;
}

// True if a parameter of shape |shape| has one value per index of |axis| of
// the normalized input of shape |src_shape| and broadcasts over all other
// dimensions. For axis < 0, true if it is a single broadcast value.
bool IsAxisParamShape(const std::vector<uint32_t>& shape,
                      const std::vector<uint32_t>& src_shape, int32_t axis) {
  if (shape.size() > src_shape.size()) return false;
  for (size_t i = 0; i < shape.size(); i++) {
    uint32_t expected = static_cast<int32_t>(i) == axis ? src_shape[i] : 1;
    if (shape[i] != expected) return false;
  }
  return axis < 0 || static_cast<size_t>(axis) < shape.size() ||
         src_shape[axis] == 1;
}

// Upper bound of ops between a parameter operand and its constant.
constexpr int32_t kMaxParamHops = 4;

// Follow a parameter operand back to the constant tensor that holds its
// values, through the ops the VX delegate puts in front of constants: Reshape
// for rank broadcasting and DataConvert for a float16 DEQUANTIZE. Appends the
// followed ops to |chain|, nearest first. Returns nullptr if there is no such
// constant, or if an intermediate tensor is not plain float32, so that the
// constant read as float32 equals the operand.
std::shared_ptr<vx::Tensor> FindParamConstant(
    const std::shared_ptr<vx::Graph>& graph, std::shared_ptr<vx::Tensor> tensor,
    std::vector<std::shared_ptr<vx::Operation>>& chain) {
  for (int32_t hop = 0; hop <= kMaxParamHops; hop++) {
    if (tensor->IsConstTensor()) return tensor;
    if (tensor->GetDataType() != vx::DataType::FLOAT32 ||
        tensor->GetQuantization().Type() != vx::QuantType::NONE)
      return nullptr;
    auto producer = graph->GetProducerOp(tensor);
    if (!producer || producer->impl()->InputsTensor().size() != 1)
      return nullptr;
    int32_t kind = producer->impl()->kind_;
    if (kind != VSI_NN_OP_RESHAPE && kind != VSI_NN_OP_RESHAPE2 &&
        kind != VSI_NN_OP_DATACONVERT)
      return nullptr;
    chain.push_back(producer);
    tensor = producer->impl()->InputsTensor()[0];
  }
  return nullptr;
}

// Read the values of a parameter operand as float32 from its constant (see
// FindParamConstant). The followed ops are appended to |chain|. Returns
// nullptr, with a warning, if the values are not reliably available.
float* ReadParam(const std::shared_ptr<vx::Graph>& graph,
                 const std::shared_ptr<vx::Tensor>& operand,
                 std::vector<std::shared_ptr<vx::Operation>>& chain) {
  // RemoveTensorsAndOps() removes the producer of a non-constant operand.
  if (!operand->IsConstTensor() && graph->GetConsumersOp(operand).size() != 1) {
    VSILOGW("Skip mean-stddev normalization fusion: a parameter is also used "
            "by other ops.");
    return nullptr;
  }
  auto constant = FindParamConstant(graph, operand, chain);
  // ConvertTensorToFloat32Data() reads only constants reliably: other tensors
  // have no vx_tensor before the graph is compiled.
  if (!constant || constant->GetShape().empty() ||
      constant->GetSpec().GetElementNum() !=
          operand->GetSpec().GetElementNum()) {
    VSILOGW("Skip mean-stddev normalization fusion: a parameter is not a "
            "constant tensor.");
    return nullptr;
  }
  float* data = constant->ConvertTensorToFloat32Data();
  if (!data) {
    VSILOGW("Skip mean-stddev normalization fusion: a parameter is not "
            "readable as constant data.");
  }
  return data;
}

// Read eps, gamma and beta of a matched pattern before the graph is modified.
// gamma and beta must hold one value per index of |axis| of the input. Returns
// false, with nothing allocated, when any check fails or a value is not
// reliably available. The caller must then keep the decomposed ops.
bool ReadNormParams(const std::shared_ptr<vx::Graph>& graph,
                    const std::vector<std::shared_ptr<vx::Operation>>& norm_ops,
                    int32_t axis, NormParams& params) {
  NormOperands operands;
  if (!FindNormOperands(graph, norm_ops, operands)) return false;
  auto src_shape =
      norm_ops[NORMALIZATION_INDEX_MEAN_0]->impl()->InputsTensor()[0]->GetShape();
  if (!IsAxisParamShape(operands.eps->GetShape(), src_shape, -1) ||
      !IsAxisParamShape(operands.exponent->GetShape(), src_shape, -1) ||
      !IsAxisParamShape(operands.gamma->GetShape(), src_shape, axis) ||
      !IsAxisParamShape(operands.beta->GetShape(), src_shape, axis)) {
    VSILOGW("Skip mean-stddev normalization fusion: eps, gamma or beta does "
            "not broadcast along axis %d.", axis);
    return false;
  }

  params.chains.resize(4);
  float* exponent = ReadParam(graph, operands.exponent, params.chains[3]);
  bool is_square = exponent && *exponent == 2.0f;
  vsi_nn_Free(exponent);
  if (!is_square) {
    VSILOGW("Skip mean-stddev normalization fusion: Pow is not a square.");
    FreeNormParams(params);
    return false;
  }
  params.eps = ReadParam(graph, operands.eps, params.chains[0]);
  params.gamma = ReadParam(graph, operands.gamma, params.chains[1]);
  params.beta = ReadParam(graph, operands.beta, params.chains[2]);
  if (params.eps && params.gamma && params.beta) return true;

  FreeNormParams(params);
  return false;
}

// Remove the ops ReadNormParams() followed from the operands to their
// constants, after RemoveTensorsAndOps(). The first op of a chain feeds only
// the removed norm op; a later op is removed only once its output has no
// consumer left, so that e.g. a DEQUANTIZE shared with other ops stays.
// A removed op must not stay listed as a consumer: LayoutInference visits the
// consumers of every live constant and expects them in the op vector.
void RemoveParamChains(std::shared_ptr<vx::Graph>& graph,
                       const NormParams& params) {
  auto& ops = graph->OpVector();
  for (const auto& chain : params.chains) {
    for (const auto& op : chain) {
      ops.erase(std::remove(ops.begin(), ops.end(), op), ops.end());
      graph->TensorProducer().erase(op->impl()->OutputsTensor()[0]);
      auto input = op->impl()->InputsTensor()[0];
      auto& consumers = graph->TensorConsumer()[input];
      consumers.erase(std::remove(consumers.begin(), consumers.end(), op),
                      consumers.end());
      if (!consumers.empty()) break;  // still used: keep its producer
      graph->TensorConsumer().erase(input);
    }
  }
}

void LayernormConnection(std::shared_ptr<vx::Graph>& graph,
                         std::vector<std::shared_ptr<vx::Operation>> norm_ops) {
  auto src_tensor =
      norm_ops[NORMALIZATION_INDEX_MEAN_0]->impl()->InputsTensor()[0];
  auto final_tensor =
      norm_ops[NORMALIZATION_INDEX_ADD_1]->impl()->OutputsTensor()[0];
  int32_t axis = *norm_ops[NORMALIZATION_INDEX_MEAN_0]
                      ->impl()
                      ->node()
                      ->nn_param.reduce.axis;
  // The reduce axis is in tim-vx order already (e.g. the VX delegate converts
  // it from TFLite order), which is what LayerNormalization expects.
  int32_t rank = static_cast<int32_t>(src_tensor->GetShape().size());
  if (axis < 0 || axis >= rank) {
    VSILOGW("Skip layernorm fusion: axis %d out of range for rank %d.", axis,
            rank);
    return;
  }

  // Get eps, gamma,beta;
  // Do datatype convert due to Layernorm op requirements
  NormParams params;
  if (!ReadNormParams(graph, norm_ops, axis, params))
    return;  // Keep the decomposed ops; the graph is unchanged.

  RemoveTensorsAndOps(graph, norm_ops);
  RemoveParamChains(graph, params);
  std::vector<uint32_t> shape(src_tensor->GetShape().size(), 1);
  shape[axis] = src_tensor->GetShape()[axis];
  vx::TensorSpec param_spec(vx::DataType::FLOAT32, shape,
                            vx::TensorAttribute::CONSTANT);

  auto beta = graph->CreateTensor(param_spec, params.beta);
  auto gamma = graph->CreateTensor(param_spec, params.gamma);
  float eps = *params.eps;
  beta->CopyDataToTensor(params.beta);
  gamma->CopyDataToTensor(params.gamma);
  FreeNormParams(params);

  auto layernorm =
      graph->CreateOperation<vx::ops::LayerNormalization>(axis, eps);

  graph->TensorConsumer()[src_tensor].push_back(layernorm);
  layernorm->BindInputs({src_tensor, beta, gamma});
  layernorm->BindOutputs({final_tensor});
}

void InstancenormConnection(
    std::shared_ptr<vx::Graph>& graph,
    const std::vector<std::shared_ptr<vx::Operation>>& norm_ops) {
  auto src_tensor =
      norm_ops[NORMALIZATION_INDEX_MEAN_0]->impl()->InputsTensor()[0];
  auto final_tensor =
      norm_ops[NORMALIZATION_INDEX_ADD_1]->impl()->OutputsTensor()[0];

  // Get eps, gamma,beta from graph.
  // Do datatype convert due to InstanceNormlization op requirements
  // InstanceNormalization with CWHN layout normalizes over W and H.
  const auto& mean0 =
      norm_ops[NORMALIZATION_INDEX_MEAN_0]->impl()->node()->nn_param.reduce;
  std::vector<int32_t> axes(mean0.axis, mean0.axis + mean0.axis_num);
  std::sort(axes.begin(), axes.end());
  if (src_tensor->GetShape().size() != 4 ||
      axes != std::vector<int32_t>({1, 2})) {
    VSILOGW("Skip instancenorm fusion: not a reduction over W and H of a "
            "rank 4 tensor.");
    return;
  }
  NormParams params;
  if (!ReadNormParams(graph, norm_ops, 0, params))
    return;  // Keep the decomposed ops; the graph is unchanged.
  RemoveTensorsAndOps(graph, norm_ops);
  RemoveParamChains(graph, params);

  std::vector<uint32_t> shape(src_tensor->GetShape().size(), 1);
  shape[0] = src_tensor->GetShape()[0];
  vx::TensorSpec param_spec(vx::DataType::FLOAT32, shape,
                            vx::TensorAttribute::CONSTANT);

  auto beta = graph->CreateTensor(param_spec, params.beta);
  auto gamma = graph->CreateTensor(param_spec, params.gamma);
  float eps = *params.eps;
  FreeNormParams(params);

  auto instancenorm = graph->CreateOperation<vx::ops::InstanceNormalization>(
      eps, vx::DataLayout::CWHN);
  graph->TensorConsumer()[src_tensor].push_back(instancenorm);
  instancenorm->BindInputs({src_tensor, beta, gamma});
  instancenorm->BindOutputs({final_tensor});
}

/* Checking Mean StdDev Normalization structure:
         input
        /  |  \
       /   |   Mean0
      |    |   / |
      |   Sub0   |
      |    |     |
      |   Pow    |
      |    |     |
      |   Mean1  |
      |    |     |
      |   Add0   |
      |    |     |
      |   Rsqrt  |
      |    |     |
      |   Mul0   |
      |  /    \  |
     Mul1      Mul2
      |         |
      |       Sub1
       \      /
         Add1
          |
        output
*/
void MeanStdDevNormalization(std::shared_ptr<vx::Graph>& graph) {
  std::vector<std::shared_ptr<vx::Operation>>& op_vector = graph->OpVector();
  // Iterate over a copy: a fusion erases ops from op_vector.
  const std::vector<std::shared_ptr<vx::Operation>> candidates = op_vector;

  for (const auto& op : candidates) {
    if (std::find(op_vector.begin(), op_vector.end(), op) == op_vector.end())
      continue;  //Avoid read deleted data in op_vector
    if (op->impl()->kind_ != VSI_NN_OP_REDUCE) continue;

    std::vector<std::shared_ptr<vx::Operation>> temp;
    temp.push_back(op);

    if (!UpdateTempVector(temp, NORMALIZATION_INDEX_MEAN_0, graph,
                          {VSI_NN_OP_SUBTRACT, VSI_NN_OP_MULTIPLY}))
      continue;

    if (!UpdateTempVector(temp, NORMALIZATION_INDEX_SUB_0, graph,
                          {VSI_NN_OP_POW}))
      continue;

    if (!UpdateTempVector(temp, NORMALIZATION_INDEX_POW, graph,
                          {VSI_NN_OP_REDUCE}))
      continue;  //Mean1
    if (!UpdateTempVector(temp, NORMALIZATION_INDEX_MEAN_1, graph,
                          {VSI_NN_OP_ADD}))
      continue;  //Add0
    if (!UpdateTempVector(temp, NORMALIZATION_INDEX_ADD_0, graph,
                          {VSI_NN_OP_RSQRT}))
      continue;  //Rsqrt
    if (!UpdateTempVector(temp, NORMALIZATION_INDEX_RSQRT, graph,
                          {VSI_NN_OP_MULTIPLY}))
      continue;  //Mul0

    if (!CheckMul0(graph, temp)) continue;
    if (!CheckMean0Sub0Mul1SameInput(temp)) continue;

    if (!UpdateTempVector(temp, NORMALIZATION_INDEX_MUL_1, graph,
                          {VSI_NN_OP_ADD}))
      continue;  //Add1
    if (!UpdateTempVector(temp, NORMALIZATION_INDEX_MUL_2, graph,
                          {VSI_NN_OP_SUBTRACT}))  //Sub1
      continue;

    auto sub_outputs = temp[NORMALIZATION_INDEX_SUB_1]->impl()->OutputsTensor();
    if (sub_outputs.size() >= 2 ||
        graph->GetConsumersOp(sub_outputs[0]).size() > 1 ||
        graph->GetConsumersOp(sub_outputs[0])[0]->impl()->kind_ != 0)
      continue;
    if (!OpInConsumer(graph, temp[NORMALIZATION_INDEX_SUB_1],
                      temp[NORMALIZATION_INDEX_ADD_1]))
      continue;

    int axis_num = temp[NORMALIZATION_INDEX_MEAN_0]
                       ->impl()
                       ->node()
                       ->nn_param.reduce.axis_num;
    if (axis_num == 1) {
      LayernormConnection(graph, temp);
    } else {
      InstancenormConnection(graph, temp);
    }
  }
}
}  // namespace transform
}  // namespace tim
