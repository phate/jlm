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
#include <jlm/rvsdg/MatchType.hpp>
#include <jlm/rvsdg/Phi.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/traverser.hpp>
#include <jlm/util/HashSet.hpp>
#include <jlm/util/Statistics.hpp>
#include <jlm/util/time.hpp>

#include <optional>
#include <vector>

namespace jlm::llvm
{

class ConstantArgumentSpecialization::Statistics final : public util::Statistics
{
  static constexpr const char * NumLambdas_ = "#Lambdas";
  static constexpr const char * NumSpecializedLambdas_ = "#SpecializedLambdas";
  static constexpr const char * NumSpecializedArguments_ = "#SpecializedArguments";

public:
  explicit Statistics(const util::FilePath & sourceFile)
      : util::Statistics(Statistics::Id::ConstantArgumentSpecialization, sourceFile)
  {}

  void
  start()
  {
    AddTimer(Label::Timer).start();
  }

  void
  stop()
  {
    GetTimer(Label::Timer).stop();
    AddMeasurement(NumLambdas_, lambdas_.Size());
    AddMeasurement(NumSpecializedLambdas_, specializedLambdas_.Size());
    AddMeasurement(NumSpecializedArguments_, numSpecializedArguments_);
  }

  void
  RecordLambda(const rvsdg::LambdaNode & lambdaNode)
  {
    lambdas_.insert(&lambdaNode);
  }

  void
  RecordSpecializedLambda(const rvsdg::LambdaNode & lambdaNode, size_t numArguments)
  {
    specializedLambdas_.insert(&lambdaNode);
    numSpecializedArguments_ += numArguments;
  }

  static std::unique_ptr<Statistics>
  Create(const util::FilePath & sourceFile)
  {
    return std::make_unique<Statistics>(sourceFile);
  }

private:
  util::HashSet<const rvsdg::LambdaNode *> lambdas_;
  util::HashSet<const rvsdg::LambdaNode *> specializedLambdas_;
  size_t numSpecializedArguments_ = 0;
};

ConstantArgumentSpecialization::~ConstantArgumentSpecialization() noexcept = default;

ConstantArgumentSpecialization::ConstantArgumentSpecialization()
    : Transformation("ConstantArgumentSpecialization")
{}

void
ConstantArgumentSpecialization::Run(
    rvsdg::RvsdgModule & module,
    util::StatisticsCollector & statisticsCollector)
{
  auto statistics = Statistics::Create(module.SourceFilePath().value_or(util::FilePath("")));
  statistics->start();

  auto & rootRegion = module.Rvsdg().GetRootRegion();
  while (specializeInterproceduralRegion(rootRegion, *statistics))
  {
  }

  statistics->stop();
  statisticsCollector.CollectDemandedStatistics(std::move(statistics));
}

bool
ConstantArgumentSpecialization::specializeInterproceduralRegion(
    rvsdg::Region & region,
    Statistics & statistics)
{
  bool changed = false;
  for (auto node : rvsdg::TopDownTraverser(&region))
  {
    rvsdg::MatchType(
        *node,
        [&](rvsdg::PhiNode & phiNode)
        {
          changed |= specializeInterproceduralRegion(*phiNode.subregion(), statistics);
        },
        [&](rvsdg::LambdaNode & lambdaNode)
        {
          statistics.RecordLambda(lambdaNode);
          changed |= specializeLambda(lambdaNode, statistics);
        });
  }
  return changed;
}

bool
ConstantArgumentSpecialization::specializeLambda(
    rvsdg::LambdaNode & lambdaNode,
    Statistics & statistics)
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

  std::vector<rvsdg::Output *> eligibleArguments;
  for (auto argument : arguments)
  {
    const auto integerType = dynamic_cast<const IntegerType *>(argument->Type().get());
    if (integerType && integerType->numBits() != 0 && integerType->numBits() <= 64
        && !argument->IsDead())
    {
      eligibleArguments.push_back(argument);
    }
  }
  if (eligibleArguments.empty())
    return false;

  std::vector<std::optional<int64_t>> constantValues(arguments.size());
  for (auto callNode : callSummary.DirectCalls())
  {
    for (auto it = eligibleArguments.begin(); it != eligibleArguments.end();)
    {
      const auto index = (*it)->index();
      const auto value =
          tryGetConstantSignedInteger(*CallOperation::Argument(*callNode, index)->origin());
      if (!value.has_value()
          || (constantValues[index].has_value() && constantValues[index] != value))
      {
        it = eligibleArguments.erase(it);
        continue;
      }

      constantValues[index] = value;
      ++it;
    }
  }

  size_t numSpecializedArguments = 0;
  for (auto argument : eligibleArguments)
  {
    const auto & constantValue = constantValues[argument->index()];
    if (!constantValue.has_value())
      continue;

    const auto & integerType = static_cast<const IntegerType &>(*argument->Type());
    const auto & constantNode = IntegerConstantOperation::createNode(
        *lambdaNode.subregion(),
        integerType.numBits(),
        *constantValue);

    argument->divert_users(constantNode.output(0));
    numSpecializedArguments++;
  }

  if (numSpecializedArguments > 0)
    statistics.RecordSpecializedLambda(lambdaNode, numSpecializedArguments);

  return numSpecializedArguments > 0;
}

}
