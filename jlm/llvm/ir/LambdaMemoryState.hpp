/*
 * Copyright 2018 Nico Reißmann <nico.reissmann@gmail.com>
 * Copyright 2025 Helge Bahmann <hcb@chaoticmind.net>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_IR_LAMBDAMEMORYSTATE_HPP
#define JLM_LLVM_IR_LAMBDAMEMORYSTATE_HPP

/**
 * \brief Global memory state passed between functions.
 *
 * This file contains various helpers to manage the memory state
 * as it is passed between llvm functions represented as lambda
 * operations, and the chosen memory model for this mapping.
 */

#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/rvsdg/SimpleNode.hpp>

namespace jlm::llvm
{

/**
 * Determines the memory state split node at entry.
 *
 * \param lambdaNode
 *   The lambda node to query the memory state entry split node for.
 *
 * \returns
 *   The LambdaEntryMemoryStateSplitOperation node connected to the memory
 *   state input if present, otherwise nullptr.
 *
 * \pre
 *   The \p lambdaNode must have an operation of type \ref LlvmLambdaOperation
 *
 * \see tryGetMemoryStateExitMerge()
 */
[[nodiscard]] rvsdg::SimpleNode *
tryGetMemoryStateEntrySplit(const rvsdg::LambdaNode & lambdaNode) noexcept;

/**
 * Determines the memory state merge node at exit.
 *
 * \param lambdaNode
 *   The lambda node to query the memory state exit mux node for.
 *
 * \returns
 *   The LambdaEntryMemoryStateMergeOperation node connected to the memory
 *   state input if present, otherwise nullptr.
 *
 * \pre
 *   The \p lambdaNode must have an operation of type \ref LlvmLambdaOperation
 *
 * \see tryGetMemoryStateEntrySplit()
 */
[[nodiscard]] rvsdg::SimpleNode *
tryGetMemoryStateExitMerge(const rvsdg::LambdaNode & lambdaNode) noexcept;

}

#endif
