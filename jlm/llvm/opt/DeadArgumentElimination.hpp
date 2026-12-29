/*
 * Copyright 2026 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_OPT_DEADARGUMENTELIMINATION_HPP
#define JLM_LLVM_OPT_DEADARGUMENTELIMINATION_HPP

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
 * Lambdas that are exported, address-taken, or used indirectly are left unchanged.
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
  static void
  CollectLambdas(rvsdg::Region & region, std::vector<rvsdg::LambdaNode *> & lambdas);

  static bool
  EliminateDeadArguments(rvsdg::LambdaNode & lambdaNode);
};

}

#endif
