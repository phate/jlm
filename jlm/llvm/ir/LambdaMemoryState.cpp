/*
 * Copyright 2018 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/LambdaMemoryState.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/MemoryStateOperations.hpp>

namespace jlm::llvm
{

rvsdg::SimpleNode *
tryGetMemoryStateExitMerge(const rvsdg::LambdaNode & lambdaNode) noexcept
{
  auto & result = LlvmLambdaOperation::getMemoryStateResult(lambdaNode);

  const auto node = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(*result.origin());
  return is<LambdaExitMemoryStateMergeOperation>(node) ? node : nullptr;
}

rvsdg::SimpleNode *
tryGetMemoryStateEntrySplit(const rvsdg::LambdaNode & lambdaNode) noexcept
{
  auto & argument = LlvmLambdaOperation::getMemoryStateArgument(lambdaNode);

  // If a memory state entry split node is present, then we would expect the node to be the only
  // user of the memory state argument.
  if (argument.nusers() != 1)
    return nullptr;

  const auto node = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(argument.SingleUser());
  return is<LambdaEntryMemoryStateSplitOperation>(node) ? dynamic_cast<rvsdg::SimpleNode *>(node)
                                                        : nullptr;
}

}
