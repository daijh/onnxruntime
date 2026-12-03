// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/math/matmul_utils.h"
#include "core/providers/webgpu/nn/fuse_utils.h"

namespace onnxruntime {
namespace webgpu {
class MatMulSmallSplitProgram final : public Program<MatMulSmallSplitProgram> {
 public:
  MatMulSmallSplitProgram(const Activation& activation, bool bias, bool fp32, uint32_t lanes,
                          bool scale = false, bool residual = false, bool input_residual = false)
      : Program{"MatMulSmallSplit"}, activation_(activation), bias_(bias), fp32_(fp32), lanes_(lanes), scale_(scale), residual_(residual), input_residual_(input_residual) {}

  void SetRows(uint32_t rows) { rows_ = rows; }

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& a = shader.AddInput("a", ShaderUsage::UseValueTypeAlias);
    const auto& b = shader.AddInput("b", ShaderUsage::None);
    const ShaderVariableHelper* bias = bias_ ? &shader.AddInput("bias", ShaderUsage::None) : nullptr;
    const ShaderVariableHelper* scale = scale_ ? &shader.AddInput("scale", ShaderUsage::None) : nullptr;
    const ShaderVariableHelper* residual = residual_ ? &shader.AddInput("residual", ShaderUsage::None) : nullptr;
    const ShaderVariableHelper* input_residual = input_residual_ ? &shader.AddInput("input_residual", ShaderUsage::None) : nullptr;
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    const std::string acc = fp32_ ? "vec4<f32>" : "output_value_t";
    shader.AdditionalImplementation() << GetActivationDeclaration(activation_, "output_value_t", "output_element_t");
    auto& body = shader.MainFunctionBody();
    const std::string dim_m = "uniforms.M";
    const std::string dim_n = "uniforms.N";
    const std::string dim_k = "uniforms.K";
    body << "let lane = sg_id % " << lanes_ << "u;\n"
         << "let index = workgroup_idx * (workgroup_size_x / " << lanes_ << "u) + subgroup_index * (sg_size / " << lanes_ << "u) + sg_id / " << lanes_ << "u;\n"
         << "let columns = " << dim_n << " / 4u;\n"
         << "let row = (index / columns) * " << rows_ << "u;\n"
         << "let col = index % columns;\n";
    for (uint32_t r = 0; r < rows_; ++r) body << "var total" << r << " = " << acc << "(0);\n";
    body << "for (var k = lane * 4u; k < " << dim_k << "; k += " << lanes_ * 4 << "u) {\n";
    for (uint32_t r = 0; r < rows_; ++r) {
      const auto offset = "(row + " + std::to_string(r) + "u) * (" + dim_k + " / 4u) + k / 4u";
      body << "var av" << r << " = a_value_t(0);\n"
           << "if (row + " << r << "u < " << dim_m << ") { av" << r << " = " << a.GetByOffset(offset);
      if (scale) body << " * " << scale->GetByOffset("k / 4u");
      if (input_residual) body << " + " << input_residual->GetByOffset(offset);
      body << "; }\n";
    }
    for (uint32_t i = 0; i < 4; ++i) {
      body << "let bv" << i << " = " << acc << "(" << b.GetByOffset("(k + " + std::to_string(i) + "u) * columns + col") << ");\n";
      for (uint32_t r = 0; r < rows_; ++r) {
        body << "total" << r << " = fma(bv" << i << ", " << acc << "(" << (fp32_ ? "f32(" : "")
             << "av" << r << "[" << i << "]" << (fp32_ ? ")" : "") << "), total" << r << ");\n";
      }
    }
    body << "}\n";
    for (uint32_t offset = 1; offset < lanes_; offset *= 2) {
      for (uint32_t r = 0; r < rows_; ++r) {
        body << "total" << r << " += subgroupShuffleXor(total" << r << ", " << offset << "u);\n";
      }
    }
    for (uint32_t r = 0; r < rows_; ++r) {
      const auto offset = "(row + " + std::to_string(r) + "u) * columns + col";
      body << "if (lane == 0u && row + " << r << "u < " << dim_m << ") {\nvar value = output_value_t(total" << r << ");\n";
      if (bias) body << "value += " << bias->GetByOffset("col") << ";\n";
      body << GetActivationSnippet(activation_, "output_value_t", "output_element_t");
      if (residual) body << "value += " << residual->GetByOffset(offset) << ";\n";
      body << output.SetByOffset(offset, "value") << "\n}\n";
    }
    return Status::OK();
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"M", ProgramUniformVariableDataType::Uint32},
                                          {"N", ProgramUniformVariableDataType::Uint32},
                                          {"K", ProgramUniformVariableDataType::Uint32},
                                          WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const Activation activation_;
  bool bias_, fp32_;
  uint32_t lanes_;
  bool scale_, residual_, input_residual_;
  uint32_t rows_ = 1;
};

class MatMulProgram final : public Program<MatMulProgram> {
 public:
  MatMulProgram(const Activation& activation,
                bool bias,
                bool is_vec4,
                const gsl::span<int64_t>& elements_per_thread,
                bool is_channels_last = false,
                uint32_t split_dim_inner = 1,
                uint32_t tile_inner = 32,
                bool use_f32_accumulation = false,
                bool input_scale = false,
                bool residual = false,
                bool input_residual = false)
      : Program{input_scale ? residual ? "MatMulScaledResidual" : "MatMulScaled" : "MatMul"},
        activation_(activation),
        has_bias_{bias},
        is_vec4_{is_vec4},
        elements_per_thread_(elements_per_thread.begin(), elements_per_thread.end()),
        is_channels_last_(is_channels_last),
        split_dim_inner_(split_dim_inner),
        tile_inner_(tile_inner),
        use_f32_accumulation_(use_f32_accumulation),
        input_scale_(input_scale),
        residual_(residual),
        input_residual_(input_residual) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"dim_a_outer", ProgramUniformVariableDataType::Uint32},
                                          {"dim_b_outer", ProgramUniformVariableDataType::Uint32},
                                          {"dim_inner", ProgramUniformVariableDataType::Uint32},
                                          {"logical_dispatch_x", ProgramUniformVariableDataType::Uint32},
                                          {"logical_dispatch_y", ProgramUniformVariableDataType::Uint32},
                                          {"logical_dispatch_z", ProgramUniformVariableDataType::Uint32},
                                          {"splits_per_batch", ProgramUniformVariableDataType::Uint32},
                                          WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

  bool NeedSplitK() const;

 private:
  const Activation activation_;
  const bool has_bias_;
  const bool is_vec4_;
  const InlinedVector<int64_t> elements_per_thread_;
  bool is_channels_last_ = false;
  uint32_t split_dim_inner_ = 1;
  uint32_t tile_inner_ = 32;
  bool use_f32_accumulation_ = false;
  bool input_scale_ = false;
  bool residual_ = false;
  bool input_residual_ = false;
};

// The program to initialize the output with 0 or bias before doing MatMul with Split-K. In Split-K,
// we set the output values with `atomicLoad` and `atomicCompareExchangeWeak` instead of a direct
// assignment (see the function `HandleMatMulWithSplitK()` in `gemm_utils.cc`), so we must initialize
// the output with 0 or bias first to make sure `atomicLoad` won't return garbage data.
class MatMulFillBiasOrZeroBeforeSplitKProgram final : public Program<MatMulFillBiasOrZeroBeforeSplitKProgram> {
 public:
  MatMulFillBiasOrZeroBeforeSplitKProgram(bool is_gemm, bool has_bias, uint32_t output_components, bool bias_is_scalar)
      : Program{"MatMul_Fill_Bias_Or_Zero_Before_Split_K"},
        is_gemm_(is_gemm),
        has_bias_(has_bias),
        output_components_(output_components),
        bias_is_scalar_(bias_is_scalar) {
  }

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"dim_a_outer", ProgramUniformVariableDataType::Uint32},
                                          {"dim_b_outer", ProgramUniformVariableDataType::Uint32},
                                          {"beta", ProgramUniformVariableDataType::Float32},
                                          {"batch_size", ProgramUniformVariableDataType::Uint32});

 private:
  bool is_gemm_ = false;
  bool has_bias_ = false;
  uint32_t output_components_ = 0;
  bool bias_is_scalar_ = false;
};

}  // namespace webgpu
}  // namespace onnxruntime
