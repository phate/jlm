/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/CallSummary.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/llvm/ir/Trace.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/llvm/opt/ConstantArgumentSpecialization.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/StructuralNode.hpp>

#include <optional>
#include <vector>

namespace jlm::llvm
{

ConstantArgumentSpecialization::~ConstantArgumentSpecialization() noexcept = default;

ConstantArgumentSpecialization::ConstantArgumentSpecialization()
    : Transformation("ConstantArgumentSpecialization")
{}

void
ConstantArgumentSpecialization::Run(rvsdg::RvsdgModule & module, util::StatisticsCollector &)
{
  auto & rootRegion = module.Rvsdg().GetRootRegion();
  while (specializeRegion(rootRegion))
  {
  }
}

bool
ConstantArgumentSpecialization::specializeRegion(rvsdg::Region & region)
{
  bool changed = false;
  for (auto & node : region.Nodes())
  {
    if (const auto lambdaNode = dynamic_cast<rvsdg::LambdaNode *>(&node))
    {
      changed |= specializeLambda(*lambdaNode);
    }

    if (const auto structuralNode = dynamic_cast<rvsdg::StructuralNode *>(&node))
    {
      for (auto & subregion : structuralNode->Subregions())
      {
        changed |= specializeRegion(subregion);
      }
    }
  }
  return changed;
}

bool
ConstantArgumentSpecialization::specializeLambda(rvsdg::LambdaNode & lambdaNode)
{
  const auto callSummary = ComputeCallSummary(lambdaNode);
  if (!callSummary.HasOnlyDirectCalls())
    return false;

  const auto arguments = lambdaNode.GetFunctionArguments();
  for (auto callNode : callSummary.DirectCalls())
  {
    if (CallOperation::NumArguments(*callNode) != arguments.size())
      return false;
  }

  std::vector<bool> eligible(arguments.size(), false);
  std::vector<std::optional<int64_t>> constantValues(arguments.size());

  for (size_t n = 0; n < arguments.size(); ++n)
  {
    const auto integerType = dynamic_cast<const IntegerType *>(arguments[n]->Type().get());
    if (!integerType || integerType->numBits() == 0 || integerType->numBits() > 64
        || arguments[n]->IsDead())
    {
      continue;
    }

    eligible[n] = true;
  }

  for (auto callNode : callSummary.DirectCalls())
  {
    for (size_t n = 0; n < arguments.size(); ++n)
    {
      if (!eligible[n])
        continue;

      const auto value =
          tryGetConstantSignedInteger(*CallOperation::Argument(*callNode, n)->origin());
      if (!value.has_value())
      {
        eligible[n] = false;
        constantValues[n].reset();
        continue;
      }

      if (!constantValues[n].has_value())
      {
        constantValues[n] = value;
      }
      else if (constantValues[n] != value)
      {
        eligible[n] = false;
        constantValues[n].reset();
      }
    }
  }

  bool changed = false;
  for (size_t n = 0; n < arguments.size(); ++n)
  {
    if (!eligible[n] || !constantValues[n].has_value())
      continue;

    const auto & integerType = static_cast<const IntegerType &>(*arguments[n]->Type());
    const auto & constantNode = IntegerConstantOperation::createNode(
        *lambdaNode.subregion(),
        integerType.numBits(),
        *constantValues[n]);

    arguments[n]->divert_users(constantNode.output(0));
    changed = true;
  }
  return changed;
}

}
