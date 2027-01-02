/*
 * Copyright 2026 Andreas Lilleby Hjulstad <andreas.lilleby.hjulstad@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_OPT_LOOP_STRENGTH_REDUCTION_HPP
#define JLM_LLVM_OPT_LOOP_STRENGTH_REDUCTION_HPP

#include <jlm/llvm/ir/types.hpp>
#include <jlm/llvm/opt/ScalarEvolution.hpp>
#include <jlm/rvsdg/Transformation.hpp>
#include <jlm/util/Statistics.hpp>

namespace jlm::llvm
{
class LoopStrengthReduction final : public jlm::rvsdg::Transformation
{
  class Statistics;
  class Context;

public:
  ~LoopStrengthReduction() noexcept override;

  LoopStrengthReduction();

  LoopStrengthReduction(const LoopStrengthReduction &) = delete;

  LoopStrengthReduction(LoopStrengthReduction &&) = delete;

  LoopStrengthReduction &
  operator=(const LoopStrengthReduction &) = delete;

  LoopStrengthReduction &
  operator=(LoopStrengthReduction &&) = delete;

  void
  Run(rvsdg::RvsdgModule & rvsdgModule, util::StatisticsCollector & statisticsCollector) override;

private:
  friend struct LoopStrengthReductionTestAccess;

  void
  ProcessRegion(rvsdg::Region & region);

  void
  ReduceStrength(rvsdg::ThetaNode & thetaNode);

  /**
   * Eliminates scalar induction variables that only drive the loop predicate after their GEP
   * has been strength-reduced to a pointer induction variable.
   *
   * For every scalar/pointer induction variable pair recorded during strength reduction, checks
   * that the scalar counter is dead outside the loop and only feeds its increment and the loop
   * predicate, and that the predicate is a signed strict upper bound. The scalar predicate is
   * then replaced by a pointer comparison against an end pointer derived from the loop bound,
   * and the scalar loop variable is removed.
   *
   * @param thetaNode The loop whose redundant scalar counters are eliminated.
   */
  void
  EliminateRedundantScalarCounters(rvsdg::ThetaNode & thetaNode);

  /**
   * Checks if the RVSDG subtree of the output contains an IntegerMulOperation or
   * IntegerShlOperation (which we treat as multiplication by 2) somewhere in the tree.
   *
   * @param output The output to be checked
   * @return true if the subtree contains a multiplication operation, otherwise false.
   */
  bool
  ContainsMul(const rvsdg::Output & output);

  /**
   * Checks if the operation depends on an induction variable. By induction variable we mean a loop
   * variable that evolves in a predictable way, which is the same as checking if its chrec does not
   * contain any SCEVUnknown or SCEVInit elements.
   *
   * @param output The output to be checked
   * @return true if the output depends on an induction variable, otherwise false.
   */
  bool
  DependsOnInductionVariable(const rvsdg::Output & output);

  bool
  IsValidCandidateOperation(const rvsdg::Output & output, const rvsdg::SimpleOperation & operation);

  void
  ProcessOutput(
      rvsdg::Output & output,
      rvsdg::ThetaNode & thetaNode,
      util::HashSet<rvsdg::Output *> & candidateOperations,
      util::HashSet<rvsdg::Output *> & visited);

  void
  ReplaceCandidateOperation(rvsdg::Output & output, rvsdg::ThetaNode & thetaNode);

  std::optional<rvsdg::Output *>
  HoistChrec(const SCEVChainRecurrence & chrec, const rvsdg::ThetaNode & thetaNode, size_t numBits);

  std::optional<rvsdg::Output *>
  HoistSCEVExpresssion(const SCEV & scev, rvsdg::ThetaNode & thetaNode, size_t numBits);

  std::optional<rvsdg::ThetaNode::LoopVar>
  CreateNewGEPInductionVariable(const SCEVChainRecurrence & chrec, rvsdg::ThetaNode & thetaNode);

  std::optional<rvsdg::ThetaNode::LoopVar>
  CreateNewArithmeticInductionVariable(
      const SCEVChainRecurrence & chrec,
      rvsdg::ThetaNode & thetaNode,
      size_t numBits);

  std::unordered_map<const rvsdg::Output *, std::unique_ptr<SCEVChainRecurrence>> ChrecMap_;
  std::unordered_map<const rvsdg::Output *, std::unique_ptr<SCEV>> SCEVMap_;
  std::unordered_map<const rvsdg::Output *, bool> DependsOnIVMemo_;
  std::unordered_map<const rvsdg::Output *, bool> ContainsMulMemo_;

  std::unique_ptr<Context> Context_;
};

}

#endif
