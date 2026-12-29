/*
 * Copyright 2026 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/CallSummary.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/llvm/opt/DeadArgumentElimination.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/RvsdgModule.hpp>
#include <jlm/rvsdg/StructuralNode.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/util/HashSet.hpp>

#include <queue>
#include <vector>

namespace jlm::llvm
{

namespace
{

AttributeList
FilterParameterAttributes(
    const AttributeList & attributeList,
    const util::HashSet<size_t> & removedParameters)
{
  std::vector<AttributeSet> parameterAttributes;
  for (size_t i = 0; i < attributeList.numParametersWithSets(); i++)
  {
    if (!removedParameters.Contains(i))
      parameterAttributes.push_back(attributeList.getParameterAttributes(i));
  }

  return AttributeList(
      attributeList.getFunctionAttributes(),
      attributeList.getReturnAttributes(),
      std::move(parameterAttributes));
}

struct FunctionTypeUsePath
{
  FunctionTypeUsePath(
      const std::shared_ptr<const rvsdg::FunctionType> & oldType,
      const std::shared_ptr<const rvsdg::FunctionType> & newType)
      : OldType(oldType),
        NewType(newType)
  {}

  bool
  AddOutput(rvsdg::Output & output)
  {
    if (*output.Type() != *OldType)
      return false;

    if (Outputs.insert(&output))
      Worklist.push(&output);
    return true;
  }

  bool
  AddInput(rvsdg::Input & input)
  {
    if (*input.Type() != *OldType)
      return false;

    Inputs.insert(&input);
    return true;
  }

  bool
  AddThetaLoopVar(const rvsdg::ThetaNode::LoopVar & loopVar)
  {
    // Only support function values that are unchanged through the loop.
    if (loopVar.post->origin() != loopVar.pre)
      return false;

    if (!AddInput(*loopVar.input) || !AddInput(*loopVar.post) || !AddOutput(*loopVar.pre)
        || !AddOutput(*loopVar.output))
      return false;

    return true;
  }

  bool
  Traverse(rvsdg::Output & lambdaOutput)
  {
    if (!AddOutput(lambdaOutput))
      return false;

    while (!Worklist.empty())
    {
      auto * output = Worklist.front();
      Worklist.pop();

      for (auto & user : output->Users())
      {
        if (user.origin() != output)
          continue;

        if (Inputs.Contains(&user))
          continue;

        if (!AddInput(user))
          return false;

        if (auto simpleNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(user))
        {
          if (is<CallOperation>(simpleNode) && user.index() == 0)
          {
            CallNodes.insert(simpleNode);
            continue;
          }
          return false;
        }

        if (auto lambdaNode = rvsdg::TryGetOwnerNode<rvsdg::LambdaNode>(user))
        {
          auto contextVar = lambdaNode->MapInputContextVar(user);
          if (!AddOutput(*contextVar.inner))
            return false;
          continue;
        }

        if (auto gammaNode = rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(user))
        {
          auto role = gammaNode->MapInput(user);
          auto entryVar = std::get_if<rvsdg::GammaNode::EntryVar>(&role);
          if (!entryVar)
            return false;

          for (auto branchArgument : entryVar->branchArgument)
          {
            if (!AddOutput(*branchArgument))
              return false;
          }
          continue;
        }

        if (rvsdg::TryGetRegionParentNode<rvsdg::GammaNode>(user))
          return false;

        if (auto thetaNode = rvsdg::TryGetOwnerNode<rvsdg::ThetaNode>(user))
        {
          auto loopVar = thetaNode->MapInputLoopVar(user);
          if (!AddThetaLoopVar(loopVar))
            return false;
          continue;
        }

        if (auto thetaNode = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(user))
        {
          auto loopVar = thetaNode->MapPostLoopVar(user);
          if (!AddThetaLoopVar(loopVar))
            return false;
          continue;
        }

        // Function values routed through phis, deltas, or returned from lambdas are not supported.
        return false;
      }
    }

    return true;
  }

  std::shared_ptr<const rvsdg::FunctionType> OldType;
  std::shared_ptr<const rvsdg::FunctionType> NewType;
  util::HashSet<rvsdg::Output *> Outputs;
  util::HashSet<rvsdg::Input *> Inputs;
  util::HashSet<rvsdg::SimpleNode *> CallNodes;
  std::queue<rvsdg::Output *> Worklist;
};

}

DeadArgumentElimination::~DeadArgumentElimination() noexcept = default;

DeadArgumentElimination::DeadArgumentElimination()
    : Transformation("DeadArgumentElimination")
{}

void
DeadArgumentElimination::Run(rvsdg::RvsdgModule & module, util::StatisticsCollector &)
{
  bool changed = false;
  do
  {
    std::vector<rvsdg::LambdaNode *> lambdas;
    CollectLambdas(module.Rvsdg().GetRootRegion(), lambdas);

    changed = false;
    for (auto lambdaNode : lambdas)
      changed |= EliminateDeadArguments(*lambdaNode);
  } while (changed);
}

void
DeadArgumentElimination::CollectLambdas(
    rvsdg::Region & region,
    std::vector<rvsdg::LambdaNode *> & lambdas)
{
  for (auto & node : region.Nodes())
  {
    if (auto lambdaNode = dynamic_cast<rvsdg::LambdaNode *>(&node))
      lambdas.push_back(lambdaNode);

    if (auto structuralNode = dynamic_cast<rvsdg::StructuralNode *>(&node))
    {
      for (auto & subregion : structuralNode->Subregions())
        CollectLambdas(subregion, lambdas);
    }
  }
}

bool
DeadArgumentElimination::EliminateDeadArguments(rvsdg::LambdaNode & lambdaNode)
{
  auto lambdaOperation = dynamic_cast<const LlvmLambdaOperation *>(&lambdaNode.GetOperation());
  if (!lambdaOperation)
    return false;

  if (!isPrivateOrInternal(lambdaOperation->linkage()))
    return false;

  auto callSummary = ComputeCallSummary(lambdaNode);
  if (!callSummary.HasOnlyDirectCalls())
    return false;

  const auto oldType = lambdaOperation->Type();
  const auto functionArguments = lambdaNode.GetFunctionArguments();
  if (functionArguments.size() != oldType->NumArguments())
    return false;

  util::HashSet<size_t> removedArguments;
  for (size_t i = 0; i + 2 < oldType->NumArguments(); i++)
  {
    const auto & argumentType = oldType->ArgumentType(i);
    if (rvsdg::is<VariableArgumentType>(argumentType))
      continue;
    if (argumentType.Kind() != rvsdg::TypeKind::Value)
      continue;

    if (functionArguments[i]->IsDead())
      removedArguments.insert(i);
  }

  if (removedArguments.IsEmpty())
    return false;

  for (auto callNode : callSummary.DirectCalls())
  {
    if (!is<CallOperation>(callNode))
      return false;

    auto * callOperation = util::assertedCast<const CallOperation>(&callNode->GetOperation());
    if (*callOperation->GetFunctionType() != *oldType)
      return false;
    if (CallOperation::NumArguments(*callNode) != oldType->NumArguments())
      return false;
    if (*callNode->input(0)->origin()->Type() != *oldType)
      return false;
  }

  std::vector<std::shared_ptr<const rvsdg::Type>> newArgumentTypes;
  for (size_t i = 0; i < oldType->NumArguments(); i++)
  {
    if (!removedArguments.Contains(i))
      newArgumentTypes.push_back(oldType->Arguments()[i]);
  }

  auto newType = rvsdg::FunctionType::Create(std::move(newArgumentTypes), oldType->Results());

  FunctionTypeUsePath usePath(oldType, newType);
  if (!usePath.Traverse(*lambdaNode.output()))
    return false;

  if (usePath.CallNodes.Size() != callSummary.NumDirectCalls())
    return false;

  for (auto callNode : callSummary.DirectCalls())
  {
    if (!usePath.CallNodes.Contains(callNode))
      return false;
  }

  for (auto output : usePath.Outputs.Items())
    output->SetType(newType);
  for (auto input : usePath.Inputs.Items())
    input->SetType(newType);

  const auto removedCount = lambdaNode.subregion()->RemoveArguments(removedArguments);
  if (removedCount != removedArguments.Size())
    return false;

  const auto newLambdaAttributes =
      FilterParameterAttributes(lambdaOperation->attributeList(), removedArguments);
  auto newLambdaOperation = LlvmLambdaOperation::Create(
      newType,
      lambdaOperation->name(),
      lambdaOperation->linkage(),
      lambdaOperation->callingConvention(),
      newLambdaAttributes);
  lambdaNode.ReplaceOperation(std::move(newLambdaOperation));

  for (auto callNode : usePath.CallNodes.Items())
  {
    auto * callOperation = util::assertedCast<const CallOperation>(&callNode->GetOperation());

    std::vector<rvsdg::Output *> arguments;
    for (size_t i = 0; i < CallOperation::NumArguments(*callNode); i++)
    {
      if (!removedArguments.Contains(i))
        arguments.push_back(CallOperation::Argument(*callNode, i)->origin());
    }

    const auto newCallAttributes =
        FilterParameterAttributes(callOperation->getAttributes(), removedArguments);
    auto & newCallNode = CallOperation::CreateNode(
        callOperation->GetFunctionInput(*callNode).origin(),
        newType,
        callOperation->getCallingConvention(),
        newCallAttributes,
        arguments);

    JLM_ASSERT(newCallNode.noutputs() == callNode->noutputs());
    for (size_t i = 0; i < callNode->noutputs(); i++)
      callNode->output(i)->divert_users(newCallNode.output(i));

    rvsdg::remove(callNode);
  }

  return true;
}

}
