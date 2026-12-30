/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_OPT_DEAD_ARGUMENT_ELIMINATION_HPP
#define JLM_LLVM_OPT_DEAD_ARGUMENT_ELIMINATION_HPP

#include <jlm/rvsdg/Transformation.hpp>

#include <vector>

namespace jlm::rvsdg
{
class LambdaNode;
class Region;
}

namespace jlm::llvm
{

/** \brief Dead Argument Elimination Transformation
 *
 * Removes unused formal value arguments from internal lambdas and updates all direct call sites.
 * Lambdas that are exported, address-taken, or used indirectly are left unchanged. Function values
 * routed through gamma entry variables and invariant theta loop variables are supported; other
 * unsupported uses are skipped conservatively.
 */
class DeadArgumentElimination final : public rvsdg::Transformation
{
public:
  ~DeadArgumentElimination() noexcept override;

  DeadArgumentElimination();

  DeadArgumentElimination(const DeadArgumentElimination &) = delete;

  DeadArgumentElimination(DeadArgumentElimination &&) = delete;

  DeadArgumentElimination &
  operator=(const DeadArgumentElimination &) = delete;

  DeadArgumentElimination &
  operator=(DeadArgumentElimination &&) = delete;

  void
  Run(rvsdg::RvsdgModule & module, util::StatisticsCollector & statisticsCollector) override;

private:
  /**
   * Recursively collects all lambda nodes in the given region and its subregions.
   *
   * @param region the region to search
   * @param lambdas output list of found lambda nodes
   */
  static void
  collectLambdas(rvsdg::Region & region, std::vector<rvsdg::LambdaNode *> & lambdas);

  /**
   * Removes dead value arguments from the given lambda when it has only direct callers and all
   * uses of its function value are supported. The lambda and affected callers/calls are rebuilt.
   *
   * @param lambdaNode the candidate lambda node
   * @return true if the lambda was rewritten, false if skipped or already minimal
   */
  static bool
  eliminateDeadArguments(rvsdg::LambdaNode & lambdaNode);
};

}

#endif
