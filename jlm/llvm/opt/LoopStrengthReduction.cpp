/*
 * Copyright 2026 Andreas Lilleby Hjulstad <andreas.lilleby.hjulstad@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/Trace.hpp>
#include <jlm/llvm/opt/LoopStrengthReduction.hpp>
#include <jlm/llvm/opt/ScalarEvolution.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/RvsdgModule.hpp>
#include <jlm/util/Statistics.hpp>

#include <algorithm>
#include <limits>

namespace jlm::llvm
{
namespace
{
rvsdg::Output &
signExtendToIntegerType(const size_t numBits, rvsdg::Output & output)
{
  const auto integerType = std::dynamic_pointer_cast<const IntegerType>(output.Type());
  JLM_ASSERT(integerType);

  if (integerType->numBits() == numBits)
    return output;

  auto & signExtended =
      rvsdg::CreateOpNode<SExtOperation>({ &output }, integerType, IntegerType::create(numBits));
  return *signExtended.output(0);
}

// Scalar counter elimination: after ReduceStrength replaces a GEP with a pointer induction
// variable, TryEliminateScalarCounter rewrites a scalar loop counter that only feeds the loop
// predicate into a pointer comparison and removes the scalar loop variable.

// Returns true if output is defined outside the theta or computed from loop-invariant operands.
bool
IsLoopInvariantValue(
    const rvsdg::Output & output,
    const rvsdg::ThetaNode & thetaNode,
    util::HashSet<const rvsdg::Output *> & visited)
{
  if (output.region() != thetaNode.subregion())
    return true;

  if (!visited.insert(&output))
    return false;

  if (const auto * argument = dynamic_cast<const rvsdg::RegionArgument *>(&output))
  {
    if (argument->region() != thetaNode.subregion())
      return false;
    return rvsdg::ThetaLoopVarIsInvariant(thetaNode.MapPreLoopVar(output));
  }

  const auto * simpleNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(output);
  if (!simpleNode || simpleNode->region() != thetaNode.subregion())
    return false;

  const auto & operation = simpleNode->GetOperation();
  const bool isSupportedOperation =
      rvsdg::is<GetElementPtrOperation>(operation) || rvsdg::is<IntegerConstantOperation>(operation)
      || rvsdg::is<ConstantPointerNullOperation>(operation)
      || rvsdg::is<IntegerBinaryOperation>(operation) || rvsdg::is<SExtOperation>(operation)
      || rvsdg::is<ZExtOperation>(operation) || rvsdg::is<TruncOperation>(operation);
  if (!isSupportedOperation)
    return false;

  for (auto & input : simpleNode->Inputs())
  {
    if (!IsLoopInvariantValue(*input.origin(), thetaNode, visited))
      return false;
  }
  return true;
}

bool
IsLoopInvariantValue(const rvsdg::Output & output, const rvsdg::ThetaNode & thetaNode)
{
  util::HashSet<const rvsdg::Output *> visited;
  return IsLoopInvariantValue(output, thetaNode, visited);
}

// Returns the scalar loop-variable pre value feeding the only non-constant index of a candidate
// GEP, or nullptr if the GEP does not match the supported pattern. The index must be a 64-bit
// sign extension of an 8..32-bit theta argument, and the GEP base address must be loop-invariant.
rvsdg::Output *
TryGetScalarIndexOperand(const rvsdg::Output & gepOutput, const rvsdg::ThetaNode & thetaNode)
{
  const auto * gepNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(gepOutput);
  if (!gepNode || gepNode->region() != thetaNode.subregion()
      || !rvsdg::is<GetElementPtrOperation>(gepNode->GetOperation()))
    return nullptr;

  rvsdg::Output * scalarPre = nullptr;
  for (size_t i = 1; i < gepNode->ninputs(); i++)
  {
    auto & indexOutput = *gepNode->input(i)->origin();
    if (tryGetConstantSignedInteger(indexOutput).has_value())
      continue;

    if (scalarPre != nullptr)
      return nullptr;

    const auto [extendNode, extendOperation] =
        rvsdg::TryGetSimpleNodeAndOptionalOp<SExtOperation>(indexOutput);
    if (!extendNode || !extendOperation)
      return nullptr;

    const auto * sourceType =
        dynamic_cast<const IntegerType *>(extendNode->input(0)->origin()->Type().get());
    const auto * destinationType = dynamic_cast<const IntegerType *>(indexOutput.Type().get());
    if (!sourceType || !destinationType || sourceType->numBits() < 8 || sourceType->numBits() > 32
        || destinationType->numBits() != 64)
      return nullptr;

    auto & sourceOutput = *extendNode->input(0)->origin();
    const auto * argument = dynamic_cast<const rvsdg::RegionArgument *>(&sourceOutput);
    if (!argument || argument->region() != thetaNode.subregion())
      return nullptr;

    scalarPre = &sourceOutput;
  }

  if (scalarPre == nullptr)
    return nullptr;

  auto * baseOutput = GetElementPtrOperation::getBaseAddressInput(*gepNode).origin();
  if (!IsLoopInvariantValue(*baseOutput, thetaNode))
    return nullptr;

  return scalarPre;
}

// A loop bound in one of the two supported forms: a loop-invariant loop variable whose pre
// value comes from the parent region (OuterOutput), or an integer constant defined inside the
// loop body (ConstantValue). Any other value cannot be used to compute an end pointer before
// the loop.
struct BoundValue
{
  rvsdg::Output * OuterOutput = nullptr;
  std::optional<int64_t> ConstantValue;
};

std::optional<BoundValue>
TryGetLoopInvariantBound(const rvsdg::ThetaNode & thetaNode, const rvsdg::Output & bound)
{
  if (const auto * argument = dynamic_cast<const rvsdg::RegionArgument *>(&bound);
      argument && argument->region() == thetaNode.subregion())
  {
    const auto loopVar = thetaNode.MapPreLoopVar(bound);
    if (!rvsdg::ThetaLoopVarIsInvariant(loopVar))
      return std::nullopt;

    auto * outerOutput = loopVar.input->origin();
    if (outerOutput->region() != thetaNode.region())
      return std::nullopt;
    return BoundValue{ outerOutput, std::nullopt };
  }

  const auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(bound);
  if (constantNode && constantOperation && constantNode->region() == thetaNode.subregion())
  {
    if (auto value = tryGetConstantSignedInteger(bound))
      return BoundValue{ nullptr, *value };
  }

  return std::nullopt;
}

// Reverses a signed ordering predicate so that a comparison `bound > i` becomes `i < bound`.
ICmpPredicate
ReversePredicate(const ICmpPredicate predicate)
{
  switch (predicate)
  {
  case ICmpPredicate::Slt:
    return ICmpPredicate::Sgt;
  case ICmpPredicate::Sle:
    return ICmpPredicate::Sge;
  case ICmpPredicate::Sgt:
    return ICmpPredicate::Slt;
  case ICmpPredicate::Sge:
    return ICmpPredicate::Sle;
  default:
    return predicate;
  }
}

// Returns the signed predicate of an integer comparison operation, or nullopt for unsigned
// comparisons and non-comparison operations.
std::optional<ICmpPredicate>
TryGetSignedComparisonPredicate(const rvsdg::SimpleOperation & operation)
{
  if (rvsdg::is<IntegerSltOperation>(operation))
    return ICmpPredicate::Slt;
  if (rvsdg::is<IntegerSleOperation>(operation))
    return ICmpPredicate::Sle;
  if (rvsdg::is<IntegerSgtOperation>(operation))
    return ICmpPredicate::Sgt;
  if (rvsdg::is<IntegerSgeOperation>(operation))
    return ICmpPredicate::Sge;
  return std::nullopt;
}

std::optional<rvsdg::ThetaNode::LoopVar>
FindLoopVarByPre(const rvsdg::ThetaNode & thetaNode, const rvsdg::Output * pre)
{
  for (const auto loopVar : thetaNode.GetLoopVars())
  {
    if (loopVar.pre == pre)
      return loopVar;
  }
  return std::nullopt;
}

// Attempts to replace the scalar loop variable with a pointer comparison using pointerLoopVar,
// which must be a pointer induction variable created by strength reduction.
//
// The rewrite only applies to loops of the canonical form
//   pre = start; post = pre + 1; ...; pre < bound        (or (pre + 1) < bound)
// when all of the following hold:
//   - The scalar type is 8..32 bits and the theta output is dead (the scalar is not observed
//     after the loop). After pruning, the scalar pre value is otherwise used only to feed one
//     comparison, either directly or through the incremented value.
//   - The comparison is a signed strict less-than after putting the scalar on the left.
//     Non-strict predicates could wrap past the bound before the loop exits.
//   - The bound is loop-invariant and has the same integer type as the scalar.
//   - The pointer loop variable advances by a positive constant byte offset, and the maximal
//     possible iteration count times that offset still fits in int64_t.
//
// If the predicate compares the incremented value, the start value must be known and must not
// equal the maximum signed value, since the first increment must not overflow.
//
// On success, an invariant loop variable holding the end pointer
//   pointerStart + (bound - start) * pointerStep
// is added to the theta. The original comparison's users are diverted to a PtrCmpOperation
// against that end pointer (comparing the pointer pre or post value to match whether the
// original predicate observed the pre or post scalar value), the scalar increment is turned
// into an identity, and the scalar loop variable is removed once it is dead.
bool
TryEliminateScalarCounter(
    rvsdg::ThetaNode & thetaNode,
    const rvsdg::ThetaNode::LoopVar & scalarLoopVar,
    const rvsdg::ThetaNode::LoopVar & pointerLoopVar)
{
  const auto * scalarType = dynamic_cast<const IntegerType *>(scalarLoopVar.pre->Type().get());
  if (!scalarType || scalarType->numBits() < 8 || scalarType->numBits() > 32)
    return false;
  const size_t bitWidth = scalarType->numBits();

  if (!scalarLoopVar.output->IsDead())
    return false;

  auto * updateOutput = scalarLoopVar.post->origin();
  const auto [updateNode, updateOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerAddOperation>(*updateOutput);
  if (!updateNode || !updateOperation || updateNode->region() != thetaNode.subregion()
      || updateOperation->Type().numBits() != bitWidth)
    return false;

  const auto * updateLhs = updateNode->input(0)->origin();
  const auto * updateRhs = updateNode->input(1)->origin();
  const rvsdg::Output * stepOutput = nullptr;
  if (updateLhs == scalarLoopVar.pre && updateRhs != scalarLoopVar.pre)
    stepOutput = updateRhs;
  else if (updateRhs == scalarLoopVar.pre && updateLhs != scalarLoopVar.pre)
    stepOutput = updateLhs;
  else
    return false;

  const auto stepValue = tryGetConstantSignedInteger(*stepOutput);
  if (!stepValue.has_value() || *stepValue != 1)
    return false;

  rvsdg::SimpleNode * compareNode = nullptr;
  rvsdg::Output * scalarCompareValue = nullptr;
  for (auto & user : scalarLoopVar.pre->Users())
  {
    auto * ownerNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(user);
    if (ownerNode == updateNode)
      continue;
    if (!ownerNode || compareNode != nullptr)
      return false;
    compareNode = ownerNode;
    scalarCompareValue = scalarLoopVar.pre;
  }

  if (compareNode != nullptr)
  {
    for (auto & user : updateOutput->Users())
    {
      if (&user != scalarLoopVar.post)
        return false;
    }
  }
  else
  {
    for (auto & user : updateOutput->Users())
    {
      if (&user == scalarLoopVar.post)
        continue;
      auto * ownerNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(user);
      if (!ownerNode || compareNode != nullptr)
        return false;
      compareNode = ownerNode;
      scalarCompareValue = updateOutput;
    }
    if (compareNode == nullptr)
      return false;
  }

  if (compareNode->region() != thetaNode.subregion() || compareNode->noutputs() != 1)
    return false;

  const auto predicateOpt = TryGetSignedComparisonPredicate(compareNode->GetOperation());
  if (!predicateOpt.has_value())
    return false;

  auto * compareLhs = compareNode->input(0)->origin();
  auto * compareRhs = compareNode->input(1)->origin();
  rvsdg::Output * bound = nullptr;
  ICmpPredicate predicate = *predicateOpt;
  if (compareLhs == scalarCompareValue && compareRhs != scalarCompareValue)
  {
    bound = compareRhs;
  }
  else if (compareRhs == scalarCompareValue && compareLhs != scalarCompareValue)
  {
    bound = compareLhs;
    predicate = ReversePredicate(predicate);
  }
  else
    return false;

  // With a positive unit step, only a strict upper bound is guaranteed to be reached without
  // signed integer overflow before the loop exits.
  if (predicate != ICmpPredicate::Slt)
    return false;

  // If the predicate observes the incremented value, the first increment must not overflow.
  if (scalarCompareValue == updateOutput)
  {
    const auto startValue = tryGetConstantSignedInteger(*scalarLoopVar.input->origin());
    const int64_t maxSigned = (int64_t{ 1 } << (bitWidth - 1)) - 1;
    if (!startValue.has_value() || *startValue == maxSigned)
      return false;
  }

  if (*bound->Type() != *scalarLoopVar.pre->Type())
    return false;

  const auto boundValue = TryGetLoopInvariantBound(thetaNode, *bound);
  if (!boundValue.has_value())
    return false;

  if (!rvsdg::is<PointerType>(pointerLoopVar.pre->Type()))
    return false;

  const auto [stepGepNode, stepGepOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<GetElementPtrOperation>(*pointerLoopVar.post->origin());
  if (!stepGepNode || !stepGepOperation || stepGepNode->region() != thetaNode.subregion())
    return false;
  if (GetElementPtrOperation::getBaseAddressInput(*stepGepNode).origin() != pointerLoopVar.pre)
    return false;
  if (GetElementPtrOperation::numIndices(*stepGepNode) != 1)
    return false;

  const auto pointeeType =
      std::dynamic_pointer_cast<const IntegerType>(stepGepOperation->getPointeeType());
  if (!pointeeType || pointeeType->numBits() != 8)
    return false;

  const auto pointerStep = tryGetConstantSignedInteger(*stepGepNode->input(1)->origin());
  if (!pointerStep.has_value() || *pointerStep <= 0)
    return false;

  const uint64_t maxDelta = (uint64_t{ 1 } << bitWidth) - 1;
  const uint64_t maxUnitBytes =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / maxDelta;
  const auto unitBytes = static_cast<uint64_t>(*pointerStep);
  if (unitBytes > maxUnitBytes)
    return false;

  rvsdg::Output * boundOuter = boundValue->OuterOutput;
  if (boundOuter == nullptr)
  {
    auto & constantNode = IntegerConstantOperation::createNode(
        *thetaNode.region(),
        bitWidth,
        *boundValue->ConstantValue);
    boundOuter = constantNode.output(0);
  }

  auto & scalarStart64 = signExtendToIntegerType(64, *scalarLoopVar.input->origin());
  auto & bound64 = signExtendToIntegerType(64, *boundOuter);
  auto & deltaNode = IntegerSubOperation::createNode(64, bound64, scalarStart64);
  auto & unitConstantNode =
      IntegerConstantOperation::createNode(*thetaNode.region(), 64, *pointerStep);
  auto & offsetNode =
      IntegerMulOperation::createNode(64, *deltaNode.output(0), *unitConstantNode.output(0));
  auto * boundPointer = GetElementPtrOperation::create(
      pointerLoopVar.input->origin(),
      { offsetNode.output(0) },
      IntegerType::create(8));
  auto boundLoopVar = thetaNode.AddLoopVar(boundPointer);

  rvsdg::Output * pointerCompareValue =
      scalarCompareValue == scalarLoopVar.pre ? pointerLoopVar.pre : pointerLoopVar.post->origin();
  auto & pointerCompareNode =
      PtrCmpOperation::createNode(ICmpPredicate::Slt, *pointerCompareValue, *boundLoopVar.pre);

  compareNode->output(0)->divert_users(pointerCompareNode.output(0));
  scalarLoopVar.post->divert_to(scalarLoopVar.pre);
  thetaNode.subregion()->prune(false);

  if (scalarLoopVar.pre->nusers() <= 1 && scalarLoopVar.post->origin() == scalarLoopVar.pre
      && scalarLoopVar.output->IsDead())
  {
    thetaNode.RemoveLoopVars({ scalarLoopVar });
  }

  return true;
}
}

class LoopStrengthReduction::Context final
{
public:
  ~Context() noexcept = default;

  Context() = default;

  Context(const Context &) = delete;

  Context(Context &&) = delete;

  Context &
  operator=(const Context &) = delete;

  Context &
  operator=(Context &&) = delete;

  static std::unique_ptr<Context>
  Create()
  {
    return std::make_unique<Context>();
  }

  void
  IncrementOperationsReducedCount(const rvsdg::ThetaNode & theta)
  {
    OperationsReducedMap_[&theta]++;
  }

  const std::unordered_map<const rvsdg::ThetaNode *, size_t> &
  GetOperationsReducedMap() const
  {
    return OperationsReducedMap_;
  }

  // Links the scalar loop-variable pre value that indexed a GEP to the pointer induction
  // variable created for that GEP. Multiple GEPs may share one scalar counter, so a scalar can
  // be related to several pointer induction variables.
  struct PointerScalarRelation
  {
    rvsdg::Output * ScalarPre;
    rvsdg::Output * PointerPre;
  };

  void
  AddPointerScalarRelation(
      const rvsdg::ThetaNode & thetaNode,
      rvsdg::Output & scalarPre,
      rvsdg::Output & pointerPre)
  {
    PointerScalarRelations_[&thetaNode].push_back(PointerScalarRelation{ &scalarPre, &pointerPre });
  }

  const std::vector<PointerScalarRelation> &
  GetPointerScalarRelations(const rvsdg::ThetaNode & thetaNode) const
  {
    static const std::vector<PointerScalarRelation> empty;
    const auto it = PointerScalarRelations_.find(&thetaNode);
    return it == PointerScalarRelations_.end() ? empty : it->second;
  }

  size_t NumArithmeticCandidates = 0;
  size_t NumGEPCandidates = 0;
  size_t NumArithmeticOperationsReduced = 0;
  size_t NumGEPOperationsReduced = 0;

private:
  std::unordered_map<const rvsdg::ThetaNode *, size_t> OperationsReducedMap_;
  std::unordered_map<const rvsdg::ThetaNode *, std::vector<PointerScalarRelation>>
      PointerScalarRelations_;
};

class LoopStrengthReduction::Statistics final : public util::Statistics
{

public:
  ~Statistics() noexcept override = default;

  explicit Statistics(const util::FilePath & sourceFile)
      : util::Statistics(Id::LoopStrengthReduction, sourceFile)
  {}

  void
  Start() noexcept
  {
    AddTimer(Label::Timer).start();
  }

  void
  Stop(const Context & context) noexcept
  {
    GetTimer(Label::Timer).stop();

    AddMeasurement(
        Label::NumLSRCandidates,
        context.NumArithmeticCandidates + context.NumGEPCandidates);
    AddMeasurement(Label::NumArithmeticLSRCandidates, context.NumArithmeticCandidates);
    AddMeasurement(Label::NumGepLSRCandidates, context.NumGEPCandidates);
    AddMeasurement(Label::NumArithmeticOperationsReduced, context.NumArithmeticOperationsReduced);
    AddMeasurement(Label::NumGepOperationsReduced, context.NumGEPOperationsReduced);
    AddMeasurement(
        Label::NumOperationsReduced,
        GetStatisticsString(context.GetOperationsReducedMap()));
  }

  static std::string
  GetStatisticsString(
      const std::unordered_map<const rvsdg::ThetaNode *, size_t> & operationsReducedMap)
  {
    std::string s = "";
    size_t totalCount = 0;
    for (auto & [thetaNode, operationsReduced] : operationsReducedMap)
    {
      totalCount += operationsReduced;

      s += "ID(" + std::to_string(thetaNode->subregion()->getRegionId())
         + ")=" + std::to_string(operationsReduced);
      s += ",";
    }
    s += "Total=" + std::to_string(totalCount);
    return s;
  }

  static std::unique_ptr<Statistics>
  Create(const util::FilePath & sourceFile)
  {
    return std::make_unique<Statistics>(sourceFile);
  }
};

LoopStrengthReduction::LoopStrengthReduction()
    : Transformation("LoopStrengthReduction")
{}

LoopStrengthReduction::~LoopStrengthReduction() noexcept = default;

void
LoopStrengthReduction::Run(
    rvsdg::RvsdgModule & rvsdgModule,
    util::StatisticsCollector & statisticsCollector)
{
  auto statistics = Statistics::Create(rvsdgModule.SourceFilePath().value());
  statistics->Start();

  ScalarEvolution scalarEvolution;
  scalarEvolution.Run(rvsdgModule, statisticsCollector);

  Context_ = Context::Create();

  ChrecMap_ = scalarEvolution.GetChrecMap();
  SCEVMap_ = scalarEvolution.GetSCEVMap();

  ProcessRegion(rvsdgModule.Rvsdg().GetRootRegion());

  statistics->Stop(*Context_);
  statisticsCollector.CollectDemandedStatistics(std::move(statistics));
}

void
LoopStrengthReduction::ProcessRegion(rvsdg::Region & region)
{
  for (auto & node : region.Nodes())
  {
    if (const auto structuralNode = dynamic_cast<rvsdg::StructuralNode *>(&node))
    {
      for (auto & subregion : structuralNode->Subregions())
      {
        ProcessRegion(subregion);
      }
      if (const auto thetaNode = dynamic_cast<rvsdg::ThetaNode *>(structuralNode))
      {
        ReduceStrength(*thetaNode);
        // Prune so index computations of replaced GEPs no longer count as uses of a candidate
        // scalar counter.
        thetaNode->subregion()->prune(false);
        EliminateRedundantScalarCounters(*thetaNode);
        thetaNode->subregion()->prune(false);
      }
    }
  }
}

void
LoopStrengthReduction::ReduceStrength(rvsdg::ThetaNode & thetaNode)
{
  // General algorithm from prof. Pingali's notes:
  // https://www.cs.utexas.edu/~pingali/CS380C/2019/lectures/strengthReduction.pdf
  // Adapted to work with RVSDG and to make use of the computed recurrences from the scalar
  // evolution analysis.
  //
  // In short, we look for candidate operations and replace them with a new induction variable.
  //
  // A candidate operation must satisfy four conditions:
  //   1. The operation is either arithmetic (+, * or -) or a GEP operation
  //   2. The SCEV tree of the operation is a linear combination of loop variables and constants
  //   3. For arithmetic operations, the subtree must contain at least one multiplication node
  //      (IntegerMulOperation), ensuring we only reduce operations that actually benefit from
  //      strength reduction.
  //   4. Its SCEV evaluates to a chain recurrence of the form {a,+,b}, meaning the value
  //      can be expressed as a start value plus a constant step per iteration. This is what makes
  //      it a valid induction variable candidate. For GEP operations, a, is the base
  //      address of the array we are indexing into.
  //
  // Modifying the RVSDG is done as follows:
  //
  // For an arithmetic candidate operation j with recurrence {a,+,b}:
  //   1. Introduce a new loop variable initialized to the base value a
  //   2. Replace all uses of j with the new loop variable
  // If b is not 0:
  //   3. Update the new loop variable each iteration by incrementing it by b
  //
  // For a GEP which has the recurrence {Init(a),+,b}, where Init(a) is the SCEV for the base
  // address loop variable:
  //   1. Introduce a new loop variable initialized to the base address
  //   2. Replace all uses of the original GEP with the new loop variable
  //   3. Update the new loop variable each iteration by advancing it by offset b using a new GEP
  // In the case where b is invariant, the GEP can be eliminated entirely.

  // We traverse the nodes in the theta node in a bottom-up manner starting at the origin output of
  // the post values for the loop variables. We look for candidate operations and add them to the
  // stack of operations to be reduced.
  util::HashSet<rvsdg::Output *> candidateOperations;
  util::HashSet<rvsdg::Output *> visited;
  DependsOnIVMemo_.clear();
  ContainsMulMemo_.clear();
  for (const auto loopVar : thetaNode.GetLoopVars())
  {
    ProcessOutput(*loopVar.post->origin(), thetaNode, candidateOperations, visited);
  }

  for (auto & output : candidateOperations.Items())
  {
    ReplaceCandidateOperation(*output, thetaNode);
  }
}

// Groups recorded scalar/pointer relations by scalar loop variable and tries each related
// pointer induction variable until one passes the checks in TryEliminateScalarCounter. Runs
// after ReduceStrength and pruning so the replaced GEP index chain is already dead and no
// longer appears among the scalar counter's users.
void
LoopStrengthReduction::EliminateRedundantScalarCounters(rvsdg::ThetaNode & thetaNode)
{
  const auto & relations = Context_->GetPointerScalarRelations(thetaNode);
  if (relations.empty())
    return;

  struct RelationGroup
  {
    rvsdg::Output * ScalarPre;
    std::vector<rvsdg::Output *> PointerPres;
  };

  std::vector<RelationGroup> groups;
  for (const auto & relation : relations)
  {
    auto it = std::find_if(
        groups.begin(),
        groups.end(),
        [&](const RelationGroup & group)
        {
          return group.ScalarPre == relation.ScalarPre;
        });
    if (it == groups.end())
      groups.push_back(RelationGroup{ relation.ScalarPre, { relation.PointerPre } });
    else
      it->PointerPres.push_back(relation.PointerPre);
  }

  for (const auto & group : groups)
  {
    const auto scalarLoopVar = FindLoopVarByPre(thetaNode, group.ScalarPre);
    if (!scalarLoopVar.has_value())
      continue;

    for (auto * pointerPre : group.PointerPres)
    {
      const auto pointerLoopVar = FindLoopVarByPre(thetaNode, pointerPre);
      if (!pointerLoopVar.has_value())
        continue;

      if (TryEliminateScalarCounter(thetaNode, *scalarLoopVar, *pointerLoopVar))
        break;
    }
  }
}

void
LoopStrengthReduction::ProcessOutput(
    rvsdg::Output & output,
    rvsdg::ThetaNode & thetaNode,
    util::HashSet<rvsdg::Output *> & candidateOperations,
    util::HashSet<rvsdg::Output *> & visited)
{
  if (!visited.insert(&output))
    return;

  const auto & simpleNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(output);

  if (!simpleNode)
    return;

  // Multiplication, addition, subtraction, shl and GEP operations are candidates for strength
  // reduction
  if (const auto & operation = simpleNode->GetOperation();
      rvsdg::is<IntegerMulOperation>(operation) || rvsdg::is<IntegerAddOperation>(operation)
      || rvsdg::is<IntegerSubOperation>(operation) || rvsdg::is<IntegerShlOperation>(operation)
      || rvsdg::is<GetElementPtrOperation>(operation))
  {
    if (SCEVMap_.find(&output) == SCEVMap_.end())
      return;

    if (IsValidCandidateOperation(output, operation))
    {
      candidateOperations.insert(&output);
      return; // Return early to not create unnecessary induction variables for nested operations
    }
  }

  // For non-candidate operations, we traverse through to the node's inputs
  for (auto & input : simpleNode->Inputs())
    ProcessOutput(*input.origin(), thetaNode, candidateOperations, visited);
}

void
LoopStrengthReduction::ReplaceCandidateOperation(
    rvsdg::Output & output,
    rvsdg::ThetaNode & thetaNode)
{
  JLM_ASSERT(ChrecMap_.find(&output) != ChrecMap_.end());
  auto & chrec = ChrecMap_.at(&output);

  JLM_ASSERT(chrec->NumOperands() <= 2);

  std::optional<rvsdg::ThetaNode::LoopVar> newIV;
  if (const auto & integerType = std::dynamic_pointer_cast<const IntegerType>(output.Type()))
  {
    newIV = CreateNewArithmeticInductionVariable(*chrec, thetaNode, integerType->numBits());
    if (!newIV.has_value())
      return;

    Context_->NumArithmeticOperationsReduced++;
  }
  else if (std::dynamic_pointer_cast<const PointerType>(output.Type()))
  {
    newIV = CreateNewGEPInductionVariable(*chrec, thetaNode);
    if (!newIV.has_value())
      return;

    // Remember the scalar index feeding this GEP so the scalar counter can be removed once all
    // strength reductions in the loop are complete.
    if (auto * scalarPre = TryGetScalarIndexOperand(output, thetaNode))
      Context_->AddPointerScalarRelation(thetaNode, *scalarPre, *newIV->pre);

    Context_->NumGEPOperationsReduced++;
  }
  else
  {
    throw std::logic_error("Invalid output type in ReplaceCandidateOperation!");
  }

  JLM_ASSERT(newIV.has_value());

  if (*newIV->pre->Type() != *output.Type())
    throw std::logic_error("Replacement induction variable type does not match candidate output.");

  output.divert_users(newIV->pre);
  // Insert the chrec for the new induction variable
  // NOTE: This only updates the *copy* of the original chrec map from the scalar evolution
  // analysis. In the future, we would want to insert this into the "global" chrec map so other
  // analyses and transformations can use it as well.
  ChrecMap_[newIV->pre] = std::move(chrec);
  Context_->IncrementOperationsReducedCount(thetaNode);
}

std::optional<rvsdg::Output *>
LoopStrengthReduction::HoistChrec(
    const SCEVChainRecurrence & chrec,
    const rvsdg::ThetaNode & thetaNode,
    const size_t numBits)
{
  if (!SCEVChainRecurrence::IsInvariantInLoop(chrec, thetaNode))
    return std::nullopt;

  auto & targetLoop = chrec.GetLoop();

  rvsdg::Output * chrecOutput = nullptr;
  if (ScalarEvolution::StructurallyEqual(*ChrecMap_.at(&chrec.GetOutput()), chrec))
  {
    // The chrec stored in the chrec map corresponds with the chrec we are processing (it is an
    // induction variable). This means that the chrec has a corresponding output which we can use.
    chrecOutput = &chrec.GetOutput();
  }
  else
  {
    // The chrec doesn't have a corresponding output. This can happen in cases where we have folded
    // some constant into the chrec of an induction variable, either with addition or
    // multiplication. In this case, we need to create a new induction variable for the chrec.
    const auto newIV = rvsdg::is<PointerType>(chrec.GetOutput().Type())
                         ? CreateNewGEPInductionVariable(chrec, targetLoop)
                         : CreateNewArithmeticInductionVariable(chrec, targetLoop, numBits);
    if (!newIV.has_value())
      return std::nullopt;

    chrecOutput = newIV->pre;
  }

  if (targetLoop.subregion() == thetaNode.region())
  {
    return chrecOutput;
  }

  if (rvsdg::Region::isAncestor(*targetLoop.subregion(), *thetaNode.subregion()))
  {
    auto & traced = llvm::traceOutput(*chrecOutput, false, thetaNode.subregion());
    if (traced.region() != thetaNode.region())
      return std::nullopt;

    return &traced;
  }

  // This is fine to do and wont throw since we know, due to the cases above and the invariance
  // check at the start, that the region of the chrec output is guaranteed to be an ancestor of the
  // theta region
  auto & routed = rvsdg::RouteToRegion(*chrecOutput, *thetaNode.region());
  return &routed;
}

std::optional<rvsdg::Output *>
LoopStrengthReduction::HoistSCEVExpresssion(
    const SCEV & scev,
    rvsdg::ThetaNode & thetaNode,
    const size_t numBits)
{
  if (const auto constant = dynamic_cast<const SCEVConstant *>(&scev))
  {
    const auto value = constant->GetValue();
    const auto & constantNode =
        IntegerConstantOperation::createNode(*thetaNode.region(), numBits, value);

    return constantNode.output(0);
  }
  if (const auto init = dynamic_cast<const SCEVInit *>(&scev))
  {
    const auto & prePointer = init->GetPrePointer();
    const auto targetLoop = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(prePointer);
    if (targetLoop == nullptr)
      return std::nullopt;

    const auto initLoopVar = targetLoop->MapPreLoopVar(prePointer);

    if (targetLoop->subregion() == thetaNode.subregion())
    {
      return initLoopVar.input->origin();
    }

    if (rvsdg::Region::isAncestor(*targetLoop->subregion(), *thetaNode.subregion()))
    {
      auto & traced = llvm::traceOutput(*initLoopVar.pre, false, thetaNode.region());

      if (traced.region() != thetaNode.region())
        return std::nullopt;

      return &traced;
    }

    auto & routed = rvsdg::RouteToRegion(*initLoopVar.pre, *thetaNode.region());
    return &routed;
  }
  if (const auto addExpr = dynamic_cast<const SCEVNAryAddExpr *>(&scev))
  {
    const auto rightMost = addExpr->GetOperand(addExpr->NumOperands() - 1);
    const auto rightSideOpt = HoistSCEVExpresssion(*rightMost, thetaNode, numBits);
    if (!rightSideOpt.has_value())
      return std::nullopt;

    const auto newAddExpr = SCEV::CloneAs<SCEVNAryAddExpr>(*addExpr);
    newAddExpr->RemoveOperand(addExpr->NumOperands() - 1);

    std::optional<rvsdg::Output *> leftSideOpt;
    if (newAddExpr->NumOperands() == 1)
    {
      // Only a constant
      const auto constantElement = newAddExpr->GetOperand(0);
      leftSideOpt = HoistSCEVExpresssion(*constantElement, thetaNode, numBits);
    }
    else
    {
      leftSideOpt = HoistSCEVExpresssion(*newAddExpr, thetaNode, numBits);
    }

    if (!leftSideOpt.has_value())
      return std::nullopt;

    rvsdg::Output * leftSide = *leftSideOpt;
    rvsdg::Output * rightSide = *rightSideOpt;
    // If either side is a pointer, we use a GEP instead of IntegerAddOperation
    if (const auto rightIsPtr = rvsdg::is<PointerType>(rightSide->Type()),
        leftIsPtr = rvsdg::is<PointerType>(leftSide->Type());
        leftIsPtr || rightIsPtr)
    {
      const auto ptrSide = leftIsPtr ? leftSide : rightSide;
      auto offsetSide = leftIsPtr ? rightSide : leftSide;

      const auto ptrType = std::dynamic_pointer_cast<const PointerType>(ptrSide->Type());
      JLM_ASSERT(ptrType);
      if (!std::dynamic_pointer_cast<const IntegerType>(offsetSide->Type()))
        return std::nullopt;
      auto newGep = GetElementPtrOperation::create(
          ptrSide,
          { offsetSide },
          IntegerType::create(8)); // Byte

      return newGep;
    }

    leftSide = &signExtendToIntegerType(numBits, *leftSide);
    rightSide = &signExtendToIntegerType(numBits, *rightSide);

    auto & newAddNode = rvsdg::CreateOpNode<IntegerAddOperation>({ leftSide, rightSide }, numBits);

    return newAddNode.output(0);
  }
  if (const auto mulExpr = dynamic_cast<const SCEVNAryMulExpr *>(&scev))
  {
    const auto rightMost = mulExpr->GetOperand(mulExpr->NumOperands() - 1);
    const auto rightSideOpt = HoistSCEVExpresssion(*rightMost, thetaNode, numBits);
    if (!rightSideOpt.has_value())
      return std::nullopt;

    const auto newMulExpr = SCEV::CloneAs<SCEVNAryMulExpr>(*mulExpr);
    newMulExpr->RemoveOperand(mulExpr->NumOperands() - 1);

    std::optional<rvsdg::Output *> leftSideOpt;
    if (newMulExpr->NumOperands() == 1)
    {
      const auto constantElement = newMulExpr->GetOperand(0);
      leftSideOpt = HoistSCEVExpresssion(*constantElement, thetaNode, numBits);
    }
    else
    {
      leftSideOpt = HoistSCEVExpresssion(*newMulExpr, thetaNode, numBits);
    }

    if (!leftSideOpt.has_value())
      return std::nullopt;

    rvsdg::Output * leftSide = *leftSideOpt;
    rvsdg::Output * rightSide = *rightSideOpt;
    // Sign extend in cases where the input does not match the expected number of bits
    leftSide = &signExtendToIntegerType(numBits, *leftSide);
    rightSide = &signExtendToIntegerType(numBits, *rightSide);

    auto & newMulNode = rvsdg::CreateOpNode<IntegerMulOperation>({ leftSide, rightSide }, numBits);

    return newMulNode.output(0);
  }
  if (const auto chrec = dynamic_cast<const SCEVChainRecurrence *>(&scev))
  {
    if (!SCEVChainRecurrence::IsAffine(*chrec))
      return std::nullopt;

    return HoistChrec(*chrec, thetaNode, numBits);
  }
  throw std::logic_error("Unknown SCEV type in HoistSCEVExpression\n");
}

std::optional<rvsdg::ThetaNode::LoopVar>
LoopStrengthReduction::CreateNewArithmeticInductionVariable(
    const SCEVChainRecurrence & chrec,
    rvsdg::ThetaNode & thetaNode,
    const size_t numBits)
{
  const auto & startSCEV = chrec.GetStartValue();

  if (SCEVChainRecurrence::IsConstant(chrec))
  {
    // Chrec has the form {a}, which indicates a loop-invariant (trivial induction variable).
    // We can hoist this out of the loop by creating a new loop variable.
    const auto hoistedConstant = HoistSCEVExpresssion(*startSCEV, thetaNode, numBits);
    if (!hoistedConstant.has_value())
      return std::nullopt;

    auto & integerOutput = signExtendToIntegerType(numBits, **hoistedConstant);
    return thetaNode.AddLoopVar(&integerOutput);
  }
  if (SCEVChainRecurrence::IsAffine(chrec))
  {
    // Chrec has the form {a,+,b} which is a basic induction variable
    const auto & stepPtr = chrec.GetStep();

    JLM_ASSERT(stepPtr.has_value());

    const auto & stepSCEV = *stepPtr;

    rvsdg::Output * stepOutput = nullptr;
    if (const auto stepConstant = dynamic_cast<const SCEVConstant *>(stepSCEV.get()))
    {
      const auto stepValue = stepConstant->GetValue();
      const auto & stepValueNode =
          IntegerConstantOperation::createNode(*thetaNode.subregion(), numBits, stepValue);
      stepOutput = stepValueNode.output(0);
    }
    else if (const auto stepInit = dynamic_cast<const SCEVInit *>(stepSCEV.get()))
    {
      stepOutput = &stepInit->GetPrePointer();
    }
    else if (const auto stepNAryExpr = dynamic_cast<const SCEVNAryExpr *>(stepSCEV.get()))
    {
      const auto hoistedStep = HoistSCEVExpresssion(*stepNAryExpr, thetaNode, numBits);
      if (!hoistedStep.has_value())
        return std::nullopt;

      const auto newStepIV = thetaNode.AddLoopVar(*hoistedStep);
      stepOutput = newStepIV.pre;
    }
    else
    {
      return std::nullopt;
    }

    stepOutput = &signExtendToIntegerType(numBits, *stepOutput);

    const auto hoistedStart = HoistSCEVExpresssion(*startSCEV, thetaNode, numBits);
    if (!hoistedStart.has_value())
      return std::nullopt;

    auto * startOutput = &signExtendToIntegerType(numBits, **hoistedStart);
    auto newIV = thetaNode.AddLoopVar(startOutput);

    auto & newAddNode =
        rvsdg::CreateOpNode<IntegerAddOperation>({ newIV.pre, stepOutput }, numBits);
    newIV.post->divert_to(newAddNode.output(0));

    return newIV;
  }
  throw std::logic_error("Invalid chrec size in CreateNewArithmeticInductionVariable!");
}

std::optional<rvsdg::ThetaNode::LoopVar>
LoopStrengthReduction::CreateNewGEPInductionVariable(
    const SCEVChainRecurrence & chrec,
    rvsdg::ThetaNode & thetaNode)
{
  const auto & baseAddressSCEV = chrec.GetStartValue();
  if (SCEVChainRecurrence::IsConstant(chrec))
  {
    const auto hoistedStart = HoistSCEVExpresssion(*baseAddressSCEV, thetaNode, 64);

    if (!hoistedStart.has_value() || !rvsdg::is<PointerType>((*hoistedStart)->Type()))
      return std::nullopt;

    return thetaNode.AddLoopVar(*hoistedStart);
  }
  if (SCEVChainRecurrence::IsAffine(chrec))
  {
    // Chrec has the form {Init(a),+,b} where Init(a) is the (initial) value of the base address
    // and b is the offset (in bytes).
    const auto & stepPtr = chrec.GetStep();

    JLM_ASSERT(stepPtr.has_value());

    const auto & stepSCEV = *stepPtr;

    const SCEVConstant * constantStep = nullptr;
    rvsdg::Output * stepOutput = nullptr;
    std::optional<rvsdg::Output *> hoistedStep;
    if (const auto stepConstant = dynamic_cast<const SCEVConstant *>(stepSCEV.get()))
    {
      constantStep = stepConstant;
    }
    else if (const auto stepInit = dynamic_cast<const SCEVInit *>(stepSCEV.get()))
    {
      stepOutput = &stepInit->GetPrePointer();
      if (!rvsdg::is<IntegerType>(stepOutput->Type()))
        return std::nullopt;
    }
    else if (const auto stepNAryExpr = dynamic_cast<const SCEVNAryExpr *>(stepSCEV.get()))
    {
      hoistedStep = HoistSCEVExpresssion(*stepNAryExpr, thetaNode, 64);
      if (!hoistedStep.has_value() || !rvsdg::is<IntegerType>((*hoistedStep)->Type()))
        return std::nullopt;
    }
    else
    {
      return std::nullopt;
    }

    const auto hoistedStart = HoistSCEVExpresssion(*baseAddressSCEV, thetaNode, 64);

    if (!hoistedStart.has_value() || !rvsdg::is<PointerType>((*hoistedStart)->Type()))
      return std::nullopt;

    if (constantStep != nullptr)
    {
      const auto stepValue = constantStep->GetValue();
      const auto & stepValueNode =
          IntegerConstantOperation::createNode(*thetaNode.subregion(), 64, stepValue);
      stepOutput = stepValueNode.output(0);
    }
    else if (hoistedStep.has_value())
    {
      const auto newStepIV = thetaNode.AddLoopVar(*hoistedStep);
      stepOutput = newStepIV.pre;
    }

    const auto newIV = thetaNode.AddLoopVar(*hoistedStart);
    stepOutput = &signExtendToIntegerType(64, *stepOutput);

    auto newGep = GetElementPtrOperation::create(
        newIV.pre,
        { stepOutput },
        IntegerType::create(8)); // Byte

    newIV.post->divert_to(newGep);

    return newIV;
  }

  throw std::logic_error("Invalid chrec size in CreateNewGEPInductionVariable!");
}

bool
LoopStrengthReduction::IsValidCandidateOperation(
    const rvsdg::Output & output,
    const rvsdg::SimpleOperation & operation)
{
  if (rvsdg::is<GetElementPtrOperation>(operation))
    Context_->NumGEPCandidates++;
  else
    Context_->NumArithmeticCandidates++;

  if (!DependsOnInductionVariable(output))
    return false;

  // We only reduce arithmetic operations if they contain a multiplication somewhere
  if (rvsdg::is<IntegerBinaryOperation>(operation) && !ContainsMul(output))
    return false;

  // We only support invariant and affine recurrences (1-2 operands) that are not unknown
  if (const auto & chrec = ChrecMap_.at(&output);
      chrec->NumOperands() > 2 || ScalarEvolution::IsUnknown(*chrec))
    return false;

  return true;
}

bool
LoopStrengthReduction::DependsOnInductionVariable(const rvsdg::Output & output)
{
  if (const auto it = DependsOnIVMemo_.find(&output); it != DependsOnIVMemo_.end())
    return it->second;

  // Check if the current output is an induction variable (loop variable with predictable
  // evolution)
  if (rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(output))
  {
    const auto it = ChrecMap_.find(&output);
    if (it == ChrecMap_.end())
      return DependsOnIVMemo_[&output] = false;

    if (const auto & chrec = it->second; ScalarEvolution::IsUnknown(*chrec))
      return DependsOnIVMemo_[&output] = false;

    return DependsOnIVMemo_[&output] = true;
  }

  const auto & simpleNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(output);

  if (!simpleNode)
    return DependsOnIVMemo_[&output] = false;

  for (const auto & input : simpleNode->Inputs())
  {
    if (DependsOnInductionVariable(*input.origin()))
      return DependsOnIVMemo_[&output] = true;
  }

  return DependsOnIVMemo_[&output] = false;
}

bool
LoopStrengthReduction::ContainsMul(const rvsdg::Output & output)
{
  if (const auto it = ContainsMulMemo_.find(&output); it != ContainsMulMemo_.end())
    return it->second;

  const auto & simpleNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(output);

  if (!simpleNode)
    return ContainsMulMemo_[&output] = false;

  if (const auto & simpleOperation = simpleNode->GetOperation();
      rvsdg::is<IntegerMulOperation>(simpleOperation)
      || rvsdg::is<IntegerShlOperation>(simpleOperation))
    return ContainsMulMemo_[&output] = true;

  for (const auto & input : simpleNode->Inputs())
  {
    if (ContainsMul(*input.origin()))
      return ContainsMulMemo_[&output] = true;
  }

  return ContainsMulMemo_[&output] = false;
}
}
