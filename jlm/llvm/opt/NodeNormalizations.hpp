/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_OPT_NODE_NORMALIZATIONS_HPP
#define JLM_LLVM_OPT_NODE_NORMALIZATIONS_HPP

#include <optional>
#include <vector>

namespace jlm::rvsdg
{
class Output;
}

namespace jlm::llvm
{

class MatchOperation;

class NodeNormalizations final
{
public:
  /**
   * Performs constant folding by statically evaluating the constant operand of a \ref
   * MatchOperation and replacing the operation's result with the resulting constant.
   *
   * @param matchOperation The \ref MatchOperation on which the transformation is performed.
   * @param operands The operands of the \ref MatchOperation node.
   *
   * @return If the normalization could be applied, then the result of the \ref MatchOperation
   * after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  tryFoldMatchConstant(
      const MatchOperation & matchOperation,
      const std::vector<rvsdg::Output *> & operands);
};

}

#endif
