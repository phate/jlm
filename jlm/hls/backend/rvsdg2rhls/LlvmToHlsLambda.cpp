/*
 * Copyright 2026 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/hls/backend/rvsdg2rhls/LlvmToHlsLambda.hpp>
#include <jlm/hls/ir/hls.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/MatchType.hpp>
#include <jlm/rvsdg/Phi.hpp>
#include <jlm/util/common.hpp>

namespace jlm::hls
{

LlvmToHlsLambda::LlvmToHlsLambda()
    : rvsdg::Transformation("LlvmToHlsLambda"){};

LlvmToHlsLambda::~LlvmToHlsLambda() noexcept = default;

void
LlvmToHlsLambda::Run(rvsdg::RvsdgModule & rvsdgModule, util::StatisticsCollector &)
{
  processInterProceduralRegion(rvsdgModule.Rvsdg().GetRootRegion());
}

void
LlvmToHlsLambda::processInterProceduralRegion(rvsdg::Region & region)
{
  for (auto & node : region.Nodes())
  {
    rvsdg::MatchType(
        node,
        [&](rvsdg::LambdaNode & lambda)
        {
          convertLambda(lambda);
        },
        [&](rvsdg::PhiNode & phi)
        {
          processInterProceduralRegion(*phi.subregion());
        });
  }
}

void
LlvmToHlsLambda::convertLambda(rvsdg::LambdaNode & lambda)
{
  rvsdg::MatchTypeWithDefault(
      lambda.GetOperation(),
      [&](jlm::llvm::LlvmLambdaOperation & llvmOp)
      {
        convertLlvmLambdaOperation(lambda, llvmOp);
      },
      [&](HlsLambdaOperation & hlsOp)
      {
        // The lambda already has an HlsLambdaOperation, do nothing
      },
      [&]()
      {
        throw util::Error("Unknown LambdaOperation");
      });
}

void
LlvmToHlsLambda::convertLlvmLambdaOperation(
    rvsdg::LambdaNode & llvmLambda,
    const llvm::LlvmLambdaOperation & llvmOp)
{
  JLM_ASSERT(&llvmLambda.GetOperation() == &llvmOp);

  auto hlsOp = HlsLambdaOperation::Create(llvmOp.Type(), llvmOp.name());
  auto & hlsLambda = *rvsdg::LambdaNode::Create(*llvmLambda.region(), std::move(hlsOp));

  // substitution map for the lambda subregion
  rvsdg::SubstitutionMap subregionmap;

  // Copy context variables
  for (const auto & cv : llvmLambda.GetContextVars())
  {
    auto newCv = hlsLambda.AddContextVar(*cv.input->origin());
    subregionmap.insert(cv.inner, newCv.inner);
  }

  // Copy arguments
  auto oldArgs = llvmLambda.GetFunctionArguments();
  auto newArgs = hlsLambda.GetFunctionArguments();
  JLM_ASSERT(oldArgs.size() == newArgs.size());
  for (std::size_t n = 0; n < oldArgs.size(); ++n)
  {
    subregionmap.insert(oldArgs[n], newArgs[n]);
  }

  // Copy subregion
  llvmLambda.subregion()->copy(hlsLambda.subregion(), subregionmap);

  // Collect results
  std::vector<jlm::rvsdg::Output *> results;
  for (auto result : llvmLambda.GetFunctionResults())
    results.push_back(&subregionmap.lookup(*result->origin()));

  // finalize lambda
  const auto hlsLambdaOutput = hlsLambda.finalize(results);

  // Divert users and remove the old llvm lambda
  llvmLambda.output()->divert_users(hlsLambdaOutput);
  rvsdg::remove(&llvmLambda);
}

}
