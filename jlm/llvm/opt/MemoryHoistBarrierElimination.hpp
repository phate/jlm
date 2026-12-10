/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_OPT_MEMORY_HOIST_BARRIER_ELIMINATION_HPP
#define JLM_LLVM_OPT_MEMORY_HOIST_BARRIER_ELIMINATION_HPP

#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/Transformation.hpp>

namespace jlm::llvm
{

class MemoryHoistBarrierElimination final : public rvsdg::Transformation
{
  class Context;
  class Statistics;

public:
  ~MemoryHoistBarrierElimination() override;

  MemoryHoistBarrierElimination();

  MemoryHoistBarrierElimination(const MemoryHoistBarrierElimination &) = delete;

  MemoryHoistBarrierElimination(MemoryHoistBarrierElimination &&) = delete;

  MemoryHoistBarrierElimination &
  operator=(const MemoryHoistBarrierElimination &) = delete;

  MemoryHoistBarrierElimination &
  operator=(MemoryHoistBarrierElimination &&) = delete;

  void
  Run(rvsdg::RvsdgModule & module, util::StatisticsCollector & statisticsCollector) override;

  static void
  normalizeMemoryHoistBarriers(rvsdg::Region & region);

private:
  void
  markOutputs(rvsdg::Region & region);

  /**
   * Used during the marking phase.
   * When all subregions of a gamma have marked an entry variable as dereferencable,
   * the corresponding gamma input must also be dereferencable.
   */
  size_t
  getMarkedDereferenceableSize(const rvsdg::GammaNode::EntryVar & entryVar) const;

  void
  propagateSize(rvsdg::Graph & graph);

  void
  encodeSize(rvsdg::Graph & graph);

  void
  sweepRegion(rvsdg::Region & region);

  std::unique_ptr<Context> context_{};
};

}

#endif
