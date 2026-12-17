/*
 * Copyright 2026 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_HLS_BACKEND_RVSDG_TO_RHLS_LLVM_TO_HLS_LAMBDA_HPP
#define JLM_HLS_BACKEND_RVSDG_TO_RHLS_LLVM_TO_HLS_LAMBDA_HPP

#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/Transformation.hpp>

namespace jlm::hls
{

/**
 * Pass converting lambda nodes from \ref jlm::llvm::LlvmLambdaOperation to
 * equivalent lambda nodes with a \ref jlm::hls::HlsLambdaOperation.
 *
 * The hls specific operation has more freedom to add parameters and result types that
 * are not supported in regular LlvmLambdaOperation lambda nodes.
 */
class LlvmToHlsLambda final : public rvsdg::Transformation
{
public:
  LlvmToHlsLambda();

  ~LlvmToHlsLambda() noexcept override;

  void
  Run(rvsdg::RvsdgModule & rvsdgModule, util::StatisticsCollector & statisticsCollector) override;

private:
  void
  processInterProceduralRegion(rvsdg::Region & region);

  void
  convertLambda(rvsdg::LambdaNode & lambda);

  /**
   * Creates a copy of the given LlvmLambdaOperation lambda node,
   * in the same region as the original node, but with an HlsLambdaOperation.
   * Diverts all users of the old lambda to the new one, and removes the old lambda node.
   * @param llvmLambda the lambda node whose operation is a LlvmLambdaOperation
   * @param llvmOp the operation instance beloning to the lambda
   */
  void
  convertLlvmLambdaOperation(
      rvsdg::LambdaNode & llvmLambda,
      const llvm::LlvmLambdaOperation & llvmOp);
};

}

#endif
