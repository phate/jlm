/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_OPT_CONSTANTARGUMENTSPECIALIZATION_HPP
#define JLM_LLVM_OPT_CONSTANTARGUMENTSPECIALIZATION_HPP

#include <jlm/rvsdg/Transformation.hpp>

namespace jlm::rvsdg
{
class LambdaNode;
class Region;
}

namespace jlm::llvm
{

/**
 * \brief Constant Argument Specialization
 *
 * Replaces formal scalar integer arguments of internal lambdas with constants when all direct call
 * sites pass the same constant value. Lambdas that are exported or have any non-direct-call usage
 * are left unchanged. Specialization is repeated until a fixed point is reached, allowing
 * constants exposed in one lambda to propagate into its callees.
 */
class ConstantArgumentSpecialization final : public rvsdg::Transformation
{
public:
  ~ConstantArgumentSpecialization() noexcept override;

  ConstantArgumentSpecialization();

  ConstantArgumentSpecialization(const ConstantArgumentSpecialization &) = delete;

  ConstantArgumentSpecialization &
  operator=(const ConstantArgumentSpecialization &) = delete;

  void
  Run(rvsdg::RvsdgModule & module, util::StatisticsCollector & statisticsCollector) override;

private:
  static bool
  specializeRegion(rvsdg::Region & region);

  static bool
  specializeLambda(rvsdg::LambdaNode & lambdaNode);
};

}

#endif
