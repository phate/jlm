/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/CallSummary.hpp>
#include <jlm/llvm/ir/Linkage.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/llvm/opt/DeadArgumentElimination.hpp>
#include <jlm/rvsdg/FunctionType.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/node.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/SimpleNode.hpp>
#include <jlm/rvsdg/substitution.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/traverser.hpp>
#include <jlm/rvsdg/type.hpp>
#include <jlm/util/common.hpp>
#include <jlm/util/HashSet.hpp>

#include <queue>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace jlm::llvm
{

namespace
{

// Drops parameter attribute sets for removed parameters; function and return attributes stay
// unchanged.
AttributeList
filterParameterAttributes(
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

struct ArgumentRemovalInfo
{
  std::shared_ptr<const rvsdg::FunctionType> oldType;
  std::shared_ptr<const rvsdg::FunctionType> newType;
  util::HashSet<size_t> removedArguments;
};

// Validates that every use of a function value is a lambda context variable binding, a gamma entry
// variable, an invariant theta loop variable, or a direct call function input.
struct FunctionValueUsePath
{
  explicit FunctionValueUsePath(const std::shared_ptr<const rvsdg::FunctionType> & oldType)
      : oldType(oldType)
  {}

  bool
  analyze(rvsdg::Output & lambdaOutput)
  {
    if (*lambdaOutput.Type() != *oldType)
      return false;

    std::queue<rvsdg::Output *> worklist;
    util::HashSet<rvsdg::Output *> visited;

    auto addOutput = [&](rvsdg::Output & output)
    {
      if (*output.Type() != *oldType)
        return false;
      if (visited.insert(&output))
        worklist.push(&output);
      return true;
    };

    if (!addOutput(lambdaOutput))
      return false;

    while (!worklist.empty())
    {
      auto * output = worklist.front();
      worklist.pop();

      for (auto & user : output->Users())
      {
        if (user.origin() != output)
          continue;

        if (auto lambdaNode = rvsdg::TryGetOwnerNode<rvsdg::LambdaNode>(user))
        {
          if (*user.Type() != *oldType)
            return false;

          auto contextVar = lambdaNode->MapInputContextVar(user);
          if (!addOutput(*contextVar.inner))
            return false;
          continue;
        }

        if (auto gammaNode = rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(user))
        {
          auto role = gammaNode->MapInput(user);
          auto entryVar = std::get_if<rvsdg::GammaNode::EntryVar>(&role);
          if (!entryVar || *user.Type() != *oldType)
            return false;

          for (auto * branchArgument : entryVar->branchArgument)
          {
            if (!addOutput(*branchArgument))
              return false;
          }
          continue;
        }

        if (auto thetaNode = rvsdg::TryGetOwnerNode<rvsdg::ThetaNode>(user))
        {
          auto loopVar = thetaNode->MapInputLoopVar(user);
          if (loopVar.post->origin() != loopVar.pre || *user.Type() != *oldType)
            return false;
          if (!addOutput(*loopVar.pre) || !addOutput(*loopVar.output))
            return false;
          continue;
        }

        if (auto thetaNode = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(user))
        {
          auto loopVar = thetaNode->MapPostLoopVar(user);
          if (loopVar.post->origin() != loopVar.pre || *user.Type() != *oldType)
            return false;
          continue;
        }

        if (auto simpleNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(user))
        {
          if (is<CallOperation>(simpleNode) && user.index() == 0)
          {
            if (*user.Type() != *oldType)
              return false;
            callNodes.insert(simpleNode);
            continue;
          }
        }

        return false;
      }
    }

    return true;
  }

  std::shared_ptr<const rvsdg::FunctionType> oldType;
  util::HashSet<rvsdg::SimpleNode *> callNodes;
};

// Maps function-valued outputs whose type changed to their replacement outputs.
using ChangedOutputs = std::unordered_map<const rvsdg::Output *, rvsdg::Output *>;

std::unique_ptr<rvsdg::LambdaOperation>
copyLambdaOperation(const rvsdg::LambdaNode & lambdaNode)
{
  auto operation = lambdaNode.GetOperation().copy();
  auto * lambdaOperation = dynamic_cast<rvsdg::LambdaOperation *>(operation.release());
  JLM_ASSERT(lambdaOperation);
  return std::unique_ptr<rvsdg::LambdaOperation>(lambdaOperation);
}

rvsdg::Output *
findChangedOrigin(rvsdg::Output & output, const ChangedOutputs & changedOutputs)
{
  if (auto it = changedOutputs.find(&output); it != changedOutputs.end())
    return it->second;
  return &output;
}

rvsdg::Output *
mapOrigin(
    rvsdg::Output & output,
    const rvsdg::SubstitutionMap & smap,
    const ChangedOutputs & changedOutputs)
{
  if (auto it = changedOutputs.find(&output); it != changedOutputs.end())
    return it->second;
  if (smap.contains(output))
    return &smap.lookup(output);
  return &output;
}

void
copyRegionBody(
    const rvsdg::Region & oldRegion,
    rvsdg::Region & newRegion,
    rvsdg::SubstitutionMap & smap,
    ChangedOutputs & changedOutputs,
    const ArgumentRemovalInfo & info);

rvsdg::LambdaNode *
rebuildLambdaWithChangedContextVars(
    const rvsdg::LambdaNode & oldLambda,
    rvsdg::Region & targetRegion,
    ChangedOutputs & changedOutputs,
    const ArgumentRemovalInfo & info);

rvsdg::GammaNode *
rebuildGammaWithChangedEntryVars(
    const rvsdg::GammaNode & oldGamma,
    rvsdg::SubstitutionMap & smap,
    ChangedOutputs & changedOutputs,
    const ArgumentRemovalInfo & info);

rvsdg::ThetaNode *
rebuildThetaWithChangedLoopVars(
    const rvsdg::ThetaNode & oldTheta,
    rvsdg::Region & targetRegion,
    rvsdg::SubstitutionMap & smap,
    ChangedOutputs & changedOutputs,
    const ArgumentRemovalInfo & info);

// Rebuilds a call with the new function type, dropping removed arguments and their attributes.
void
rebuildCallNode(
    const rvsdg::SimpleNode & oldCall,
    rvsdg::SubstitutionMap & smap,
    const ArgumentRemovalInfo & info)
{
  auto & oldOperation = *util::assertedCast<const CallOperation>(&oldCall.GetOperation());
  auto * functionInput = &smap.lookup(*oldCall.input(0)->origin());

  auto functionType = std::dynamic_pointer_cast<const rvsdg::FunctionType>(functionInput->Type());
  JLM_ASSERT(functionType);
  JLM_ASSERT(*functionType == *info.newType);

  std::vector<rvsdg::Output *> arguments;
  for (size_t i = 0; i < CallOperation::NumArguments(oldCall); i++)
  {
    if (!info.removedArguments.Contains(i))
      arguments.push_back(&smap.lookup(*CallOperation::Argument(oldCall, i)->origin()));
  }

  auto newAttributes =
      filterParameterAttributes(oldOperation.getAttributes(), info.removedArguments);
  auto & newCallNode = CallOperation::CreateNode(
      functionInput,
      functionType,
      oldOperation.getCallingConvention(),
      std::move(newAttributes),
      arguments);

  JLM_ASSERT(newCallNode.noutputs() == oldCall.noutputs());
  for (size_t i = 0; i < oldCall.noutputs(); i++)
    smap.insert(oldCall.output(i), newCallNode.output(i));
}

// Creates a replacement gamma with updated function-valued entry variables.
rvsdg::GammaNode *
rebuildGammaWithChangedEntryVars(
    const rvsdg::GammaNode & oldGamma,
    rvsdg::SubstitutionMap & smap,
    ChangedOutputs & changedOutputs,
    const ArgumentRemovalInfo & info)
{
  auto * predicate = mapOrigin(*oldGamma.predicate()->origin(), smap, changedOutputs);

  auto operation = oldGamma.GetOperation().copy();
  auto * gammaOperation = dynamic_cast<rvsdg::GammaOperation *>(operation.release());
  JLM_ASSERT(gammaOperation);
  auto * newGamma =
      &rvsdg::GammaNode::Create(*predicate, std::unique_ptr<rvsdg::GammaOperation>(gammaOperation));

  std::vector<rvsdg::SubstitutionMap> branchMaps(oldGamma.nsubregions());
  for (const auto & entryVar : oldGamma.GetEntryVars())
  {
    auto * newOrigin = mapOrigin(*entryVar.input->origin(), smap, changedOutputs);
    auto newEntryVar = newGamma->AddEntryVar(newOrigin);
    for (size_t n = 0; n < oldGamma.nsubregions(); n++)
    {
      branchMaps[n].insert(entryVar.branchArgument[n], newEntryVar.branchArgument[n]);
      if (*entryVar.branchArgument[n]->Type() != *newEntryVar.branchArgument[n]->Type())
        changedOutputs.emplace(entryVar.branchArgument[n], newEntryVar.branchArgument[n]);
    }
  }

  for (size_t n = 0; n < oldGamma.nsubregions(); n++)
  {
    copyRegionBody(
        *oldGamma.subregion(n),
        *newGamma->subregion(n),
        branchMaps[n],
        changedOutputs,
        info);
  }

  for (const auto & exitVar : oldGamma.GetExitVars())
  {
    std::vector<rvsdg::Output *> operands;
    for (size_t n = 0; n < oldGamma.nsubregions(); n++)
      operands.push_back(&branchMaps[n].lookup(*exitVar.branchResult[n]->origin()));
    auto newExitVar = newGamma->AddExitVar(operands);
    smap.insert(exitVar.output, newExitVar.output);
  }

  return newGamma;
}

// Creates a replacement theta with updated function-valued invariant loop variables.
rvsdg::ThetaNode *
rebuildThetaWithChangedLoopVars(
    const rvsdg::ThetaNode & oldTheta,
    rvsdg::Region & targetRegion,
    rvsdg::SubstitutionMap & smap,
    ChangedOutputs & changedOutputs,
    const ArgumentRemovalInfo & info)
{
  auto * newTheta = rvsdg::ThetaNode::create(&targetRegion);
  auto oldLoopVars = oldTheta.GetLoopVars();
  std::vector<rvsdg::ThetaNode::LoopVar> newLoopVars;
  newLoopVars.reserve(oldLoopVars.size());

  rvsdg::SubstitutionMap bodyMap;
  for (const auto & oldLoopVar : oldLoopVars)
  {
    auto * newOrigin = mapOrigin(*oldLoopVar.input->origin(), smap, changedOutputs);
    auto newLoopVar = newTheta->AddLoopVar(newOrigin);
    newLoopVars.push_back(newLoopVar);
    bodyMap.insert(oldLoopVar.pre, newLoopVar.pre);
    if (*oldLoopVar.pre->Type() != *newLoopVar.pre->Type())
      changedOutputs.emplace(oldLoopVar.pre, newLoopVar.pre);
  }

  copyRegionBody(*oldTheta.subregion(), *newTheta->subregion(), bodyMap, changedOutputs, info);
  newTheta->set_predicate(&bodyMap.lookup(*oldTheta.predicate()->origin()));

  for (size_t i = 0; i < oldLoopVars.size(); i++)
  {
    newLoopVars[i].post->divert_to(&bodyMap.lookup(*oldLoopVars[i].post->origin()));
    smap.insert(oldLoopVars[i].output, newLoopVars[i].output);
    if (*oldLoopVars[i].output->Type() != *newLoopVars[i].output->Type())
      changedOutputs.emplace(oldLoopVars[i].output, newLoopVars[i].output);
  }

  return newTheta;
}

// Copies nodes into newRegion, rebuilding lambdas and calls that consume changed function values.
// The use path has already been validated by FunctionValueUsePath.
void
copyRegionBody(
    const rvsdg::Region & oldRegion,
    rvsdg::Region & newRegion,
    rvsdg::SubstitutionMap & smap,
    ChangedOutputs & changedOutputs,
    const ArgumentRemovalInfo & info)
{
  for (const auto * node : rvsdg::TopDownConstTraverser(&oldRegion))
  {
    if (auto lambdaNode = dynamic_cast<const rvsdg::LambdaNode *>(node))
    {
      bool usesChangedContextVar = false;
      for (const auto & contextVar : lambdaNode->GetContextVars())
      {
        if (changedOutputs.find(contextVar.input->origin()) != changedOutputs.end())
        {
          usesChangedContextVar = true;
          break;
        }
      }

      if (usesChangedContextVar)
      {
        auto * newLambda =
            rebuildLambdaWithChangedContextVars(*lambdaNode, newRegion, changedOutputs, info);
        smap.insert(lambdaNode->output(), newLambda->output());
        continue;
      }
    }

    if (auto gammaNode = dynamic_cast<const rvsdg::GammaNode *>(node))
    {
      bool usesChangedEntryVar = false;
      for (const auto & entryVar : gammaNode->GetEntryVars())
      {
        if (changedOutputs.find(entryVar.input->origin()) != changedOutputs.end())
        {
          usesChangedEntryVar = true;
          break;
        }
      }

      if (usesChangedEntryVar)
      {
        rebuildGammaWithChangedEntryVars(*gammaNode, smap, changedOutputs, info);
        continue;
      }
    }

    if (auto thetaNode = dynamic_cast<const rvsdg::ThetaNode *>(node))
    {
      bool usesChangedLoopVar = false;
      for (const auto & loopVar : thetaNode->GetLoopVars())
      {
        if (changedOutputs.find(loopVar.input->origin()) != changedOutputs.end())
        {
          usesChangedLoopVar = true;
          break;
        }
      }

      if (usesChangedLoopVar)
      {
        rebuildThetaWithChangedLoopVars(*thetaNode, newRegion, smap, changedOutputs, info);
        continue;
      }
    }

    if (auto simpleNode = dynamic_cast<const rvsdg::SimpleNode *>(node))
    {
      if (is<CallOperation>(simpleNode)
          && changedOutputs.find(simpleNode->input(0)->origin()) != changedOutputs.end())
      {
        rebuildCallNode(*simpleNode, smap, info);
        continue;
      }
    }

    node->copy(&newRegion, smap);
  }
}

// Creates a replacement lambda in targetRegion with updated context-variable types.
rvsdg::LambdaNode *
rebuildLambdaWithChangedContextVars(
    const rvsdg::LambdaNode & oldLambda,
    rvsdg::Region & targetRegion,
    ChangedOutputs & changedOutputs,
    const ArgumentRemovalInfo & info)
{
  auto * newLambda = rvsdg::LambdaNode::Create(targetRegion, copyLambdaOperation(oldLambda));

  rvsdg::SubstitutionMap smap;
  for (const auto & contextVar : oldLambda.GetContextVars())
  {
    auto * newOrigin = findChangedOrigin(*contextVar.input->origin(), changedOutputs);
    auto newContextVar = newLambda->AddContextVar(*newOrigin);
    smap.insert(contextVar.inner, newContextVar.inner);
    if (*newContextVar.inner->Type() != *contextVar.inner->Type())
      changedOutputs.emplace(contextVar.inner, newContextVar.inner);
  }

  auto oldArguments = oldLambda.GetFunctionArguments();
  auto newArguments = newLambda->GetFunctionArguments();
  JLM_ASSERT(oldArguments.size() == newArguments.size());
  for (size_t i = 0; i < oldArguments.size(); i++)
    smap.insert(oldArguments[i], newArguments[i]);

  copyRegionBody(*oldLambda.subregion(), *newLambda->subregion(), smap, changedOutputs, info);

  std::vector<rvsdg::Output *> results;
  for (auto result : oldLambda.GetFunctionResults())
    results.push_back(&smap.lookup(*result->origin()));
  newLambda->finalize(results);

  return newLambda;
}

// Creates a replacement lambda with the new signature and a copy of the body using surviving
// arguments.
rvsdg::LambdaNode *
rebuildTargetLambda(
    const rvsdg::LambdaNode & oldLambda,
    std::unique_ptr<LlvmLambdaOperation> newOperation,
    const ArgumentRemovalInfo & info)
{
  auto * newLambda = rvsdg::LambdaNode::Create(*oldLambda.region(), std::move(newOperation));

  rvsdg::SubstitutionMap smap;
  for (const auto & contextVar : oldLambda.GetContextVars())
  {
    auto newContextVar = newLambda->AddContextVar(*contextVar.input->origin());
    smap.insert(contextVar.inner, newContextVar.inner);
  }

  auto oldArguments = oldLambda.GetFunctionArguments();
  auto newArguments = newLambda->GetFunctionArguments();
  size_t newIndex = 0;
  for (size_t i = 0; i < oldArguments.size(); i++)
  {
    if (info.removedArguments.Contains(i))
      continue;
    JLM_ASSERT(newIndex < newArguments.size());
    smap.insert(oldArguments[i], newArguments[newIndex++]);
  }
  JLM_ASSERT(newIndex == newArguments.size());

  oldLambda.subregion()->copy(newLambda->subregion(), smap);

  std::vector<rvsdg::Output *> results;
  for (auto result : oldLambda.GetFunctionResults())
    results.push_back(&smap.lookup(*result->origin()));
  newLambda->finalize(results);

  return newLambda;
}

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
    collectLambdas(module.Rvsdg().GetRootRegion(), lambdas);

    // Rebuilding removes old lambda nodes, so recollect after every successful rewrite.
    changed = false;
    for (auto * lambdaNode : lambdas)
    {
      if (eliminateDeadArguments(*lambdaNode))
      {
        changed = true;
        break;
      }
    }
  } while (changed);
}

void
DeadArgumentElimination::collectLambdas(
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
        collectLambdas(subregion, lambdas);
    }
  }
}

bool
DeadArgumentElimination::eliminateDeadArguments(rvsdg::LambdaNode & lambdaNode)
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

  FunctionValueUsePath usePath(oldType);
  if (!usePath.analyze(*lambdaNode.output()))
    return false;

  if (usePath.callNodes.Size() != callSummary.NumDirectCalls())
    return false;
  for (auto callNode : callSummary.DirectCalls())
  {
    if (!usePath.callNodes.Contains(callNode))
      return false;
  }

  ArgumentRemovalInfo info{ oldType, newType, removedArguments };

  for (auto & user : lambdaNode.output()->Users())
  {
    auto thetaNode = rvsdg::TryGetOwnerNode<rvsdg::ThetaNode>(user);
    if (!thetaNode)
      continue;
    auto loopVar = thetaNode->MapInputLoopVar(user);
    if (loopVar.output->nusers() != 0)
      return false;
  }

  // Rebuild the lambda and its users so every node signature matches the new function type.
  const auto newLambdaAttributes =
      filterParameterAttributes(lambdaOperation->attributeList(), removedArguments);
  auto newLambdaOperation = LlvmLambdaOperation::Create(
      newType,
      lambdaOperation->name(),
      lambdaOperation->linkage(),
      lambdaOperation->callingConvention(),
      newLambdaAttributes);
  auto * newLambda = rebuildTargetLambda(lambdaNode, std::move(newLambdaOperation), info);

  std::vector<rvsdg::LambdaNode *> callers;
  util::HashSet<rvsdg::LambdaNode *> seenCallers;
  std::vector<rvsdg::GammaNode *> gammas;
  util::HashSet<rvsdg::GammaNode *> seenGammas;
  std::vector<rvsdg::ThetaNode *> thetas;
  util::HashSet<rvsdg::ThetaNode *> seenThetas;
  std::vector<rvsdg::SimpleNode *> directCalls;
  for (auto & user : lambdaNode.output()->Users())
  {
    if (auto caller = rvsdg::TryGetOwnerNode<rvsdg::LambdaNode>(user))
    {
      if (seenCallers.insert(caller))
        callers.push_back(caller);
      continue;
    }

    if (auto gammaNode = rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(user))
    {
      if (seenGammas.insert(gammaNode))
        gammas.push_back(gammaNode);
      continue;
    }

    if (auto thetaNode = rvsdg::TryGetOwnerNode<rvsdg::ThetaNode>(user))
    {
      if (seenThetas.insert(thetaNode))
        thetas.push_back(thetaNode);
      continue;
    }

    if (auto simpleNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(user))
    {
      if (is<CallOperation>(simpleNode) && user.index() == 0)
      {
        directCalls.push_back(simpleNode);
        continue;
      }
    }

    JLM_UNREACHABLE("Unsupported function value user after path analysis.");
  }

  for (auto * caller : callers)
  {
    ChangedOutputs changedOutputs{ { lambdaNode.output(), newLambda->output() } };
    auto * newCaller =
        rebuildLambdaWithChangedContextVars(*caller, *caller->region(), changedOutputs, info);
    caller->output()->divert_users(newCaller->output());
    rvsdg::remove(caller);
  }

  for (auto * gammaNode : gammas)
  {
    ChangedOutputs changedOutputs{ { lambdaNode.output(), newLambda->output() } };
    rvsdg::SubstitutionMap smap;
    auto * newGamma = rebuildGammaWithChangedEntryVars(*gammaNode, smap, changedOutputs, info);
    JLM_ASSERT(newGamma->noutputs() == gammaNode->noutputs());
    for (size_t i = 0; i < gammaNode->noutputs(); i++)
      gammaNode->output(i)->divert_users(newGamma->output(i));
    rvsdg::remove(gammaNode);
  }

  for (auto * thetaNode : thetas)
  {
    ChangedOutputs changedOutputs{ { lambdaNode.output(), newLambda->output() } };
    rvsdg::SubstitutionMap smap;
    auto * newTheta = rebuildThetaWithChangedLoopVars(
        *thetaNode,
        *thetaNode->region(),
        smap,
        changedOutputs,
        info);
    JLM_ASSERT(newTheta->noutputs() == thetaNode->noutputs());
    for (size_t i = 0; i < thetaNode->noutputs(); i++)
      thetaNode->output(i)->divert_users(newTheta->output(i));
    rvsdg::remove(thetaNode);
  }

  for (auto * callNode : directCalls)
  {
    auto & oldOperation = *util::assertedCast<const CallOperation>(&callNode->GetOperation());
    std::vector<rvsdg::Output *> arguments;
    for (size_t i = 0; i < CallOperation::NumArguments(*callNode); i++)
    {
      if (!removedArguments.Contains(i))
        arguments.push_back(CallOperation::Argument(*callNode, i)->origin());
    }

    auto newCallAttributes =
        filterParameterAttributes(oldOperation.getAttributes(), removedArguments);
    auto & newCallNode = CallOperation::CreateNode(
        newLambda->output(),
        newType,
        oldOperation.getCallingConvention(),
        std::move(newCallAttributes),
        arguments);

    JLM_ASSERT(newCallNode.noutputs() == callNode->noutputs());
    for (size_t i = 0; i < callNode->noutputs(); i++)
      callNode->output(i)->divert_users(newCallNode.output(i));

    rvsdg::remove(callNode);
  }

  JLM_ASSERT(lambdaNode.output()->nusers() == 0);
  rvsdg::remove(&lambdaNode);

  return true;
}

}
