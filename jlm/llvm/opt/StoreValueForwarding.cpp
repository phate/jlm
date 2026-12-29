/*
 * Copyright 2026 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/Load.hpp>
#include <jlm/llvm/ir/operators/MemoryStateOperations.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/operators/Store.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/llvm/ir/Trace.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/llvm/opt/alias-analyses/AliasAnalysis.hpp>
#include <jlm/llvm/opt/alias-analyses/Andersen.hpp>
#include <jlm/llvm/opt/alias-analyses/LocalAliasAnalysis.hpp>
#include <jlm/llvm/opt/alias-analyses/PointsToGraphAliasAnalysis.hpp>
#include <jlm/llvm/opt/StoreValueForwarding.hpp>
#include <jlm/rvsdg/delta.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/MatchType.hpp>
#include <jlm/rvsdg/node.hpp>
#include <jlm/rvsdg/Phi.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/RegionPredicateTrace.hpp>
#include <jlm/rvsdg/SimpleNode.hpp>
#include <jlm/rvsdg/StructuralNode.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/traverser.hpp>
#include <jlm/util/common.hpp>
#include <jlm/util/Hash.hpp>
#include <jlm/util/Math.hpp>
#include <jlm/util/Statistics.hpp>
#include <jlm/util/time.hpp>

#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <unordered_map>

namespace jlm::llvm
{

// Makes the LocalAA give up earlier
static const bool USE_TRIVIAL_LOCALAA = std::getenv("JLM_SVF_USE_TRIVIAL_LOCALAA");

// Enables the use of the PointsToGraphAliasAnalysis.
// Runs Andersen to make the PointsToGraph, and queries it if LocalAA yields MayAlias.
static const bool ENABLE_PTGAA = std::getenv("JLM_ENABLE_SVF_PTGAA");

// Enables the use of region predication checking when tracing origins of loaded values
static const bool ENABLE_REGION_PREDICATE_CHECK =
    !std::getenv("JLM_DISABLE_REGION_PREDICATE_CHECK");

// By default, loads whose memory states can be traced to other loads attempt to forward
// the previously loaded value, if the types match, and the addresses are the same (MustAlias).
// When disabled, loads are skipped during tracing, and never considered for value forwarding.
static const bool DISABLE_LOAD_LOAD_FORWARDING = std::getenv("JLM_DISABLE_LOAD_LOAD_FORWARDING");

// Let tracing continue through calls, if the memory state encoding has marked
// the traced memory state as being read-only inside the call.
static const bool ENABLE_CALL_TRACETHROUGH = !std::getenv("JLM_DISABLE_CALL_TRACETHROUGH");

/**
 * Helper for counting alias analysis responses
 */
struct AliasQueryResponseCounter
{
  size_t numNoAliasAnalysisQueries = 0;
  size_t numMayAliasAnalysisQueries = 0;
  size_t numMustAliasAnalysisQueries = 0;

  void
  addResponse(aa::AliasAnalysis::AliasQueryResponse response)
  {
    switch (response)
    {
    case aa::AliasAnalysis::NoAlias:
      numNoAliasAnalysisQueries++;
      break;
    case aa::AliasAnalysis::MayAlias:
      numMayAliasAnalysisQueries++;
      break;
    case aa::AliasAnalysis::MustAlias:
      numMustAliasAnalysisQueries++;
      break;
    default:
      throw std::logic_error("Unhandled alias analysis query response!");
    }
  }

  void
  addFromCounter(const AliasQueryResponseCounter & other)
  {
    numNoAliasAnalysisQueries += other.numNoAliasAnalysisQueries;
    numMayAliasAnalysisQueries += other.numMayAliasAnalysisQueries;
    numMustAliasAnalysisQueries += other.numMustAliasAnalysisQueries;
  }
};

/**
 * \brief Store Value Forwarding Statistics class
 */
class StoreValueForwarding::Statistics final : public util::Statistics
{
  static constexpr auto NumLoadsWithMemoryStateLabel_ = "#LoadsWithMemoryState";
  static constexpr auto NumLoadsWithoutMemoryStateLabel_ = "#LoadsWithoutMemoryState";
  static constexpr auto NumLoadsTracedToDeltaNodeLabel_ = "#LoadsTracedToDeltaNode";
  static constexpr auto NumForwardedLoadsWithMemoryStateLabel_ = "#ForwardedLoadsWithMemoryState";
  static constexpr auto NumForwardedLoadsWithoutMemoryStateLabel_ =
      "#ForwardedLoadsWithoutMemoryState";
  static constexpr auto numNoAliasStoreLabel_ = "#NoAliasStore";
  static constexpr auto numMayAliasStoreLabel_ = "#MayAliasStore";
  static constexpr auto numMustAliasStoreLabel_ = "#MustAliasStore";
  static constexpr auto numNoAliasLoadLabel_ = "#NoAliasLoad";
  static constexpr auto numMayAliasLoadLabel_ = "#MayAliasLoad";
  static constexpr auto numMustAliasLoadLabel_ = "#MustAliasLoad";
  static constexpr auto numAliasQueryCacheHits_ = "#AliasQueryCacheHits";
  static constexpr auto TracingLabel_ = "TracingTime";
  static constexpr auto ForwardingLabel_ = "ForwardingTime";

public:
  ~Statistics() override = default;

  explicit Statistics(const util::FilePath & sourceFile)
      : util::Statistics(Id::StoreValueForwarding, sourceFile)
  {
    AddTimer(TracingLabel_);
    AddTimer(ForwardingLabel_);
  }

  void
  StartStatistics() noexcept
  {
    AddTimer(Label::Timer).start();
  }

  void
  StopStatistics(
      const size_t numLoadsWithMemoryState,
      const size_t numLoadsWithoutMemoryState,
      const size_t numLoadsTracedtoDeltaNode,
      const size_t numForwardedLoadsWithMemoryState,
      const size_t numForwardedLoadsWithoutMemoryState,
      const AliasQueryResponseCounter & storeAAResponses,
      const AliasQueryResponseCounter & loadAAResponses,
      const size_t numAliasQueryCacheHits) noexcept
  {
    GetTimer(Label::Timer).stop();
    AddMeasurement(NumLoadsWithMemoryStateLabel_, numLoadsWithMemoryState);
    AddMeasurement(NumLoadsWithoutMemoryStateLabel_, numLoadsWithoutMemoryState);
    AddMeasurement(NumLoadsTracedToDeltaNodeLabel_, numLoadsTracedtoDeltaNode);
    AddMeasurement(NumForwardedLoadsWithMemoryStateLabel_, numForwardedLoadsWithMemoryState);
    AddMeasurement(NumForwardedLoadsWithoutMemoryStateLabel_, numForwardedLoadsWithoutMemoryState);
    AddMeasurement(numNoAliasStoreLabel_, storeAAResponses.numNoAliasAnalysisQueries);
    AddMeasurement(numMayAliasStoreLabel_, storeAAResponses.numMayAliasAnalysisQueries);
    AddMeasurement(numMustAliasStoreLabel_, storeAAResponses.numMustAliasAnalysisQueries);
    AddMeasurement(numNoAliasLoadLabel_, loadAAResponses.numNoAliasAnalysisQueries);
    AddMeasurement(numMayAliasLoadLabel_, loadAAResponses.numMayAliasAnalysisQueries);
    AddMeasurement(numMustAliasLoadLabel_, loadAAResponses.numMustAliasAnalysisQueries);
    AddMeasurement(numAliasQueryCacheHits_, numAliasQueryCacheHits);
  }

  void
  startTracing() noexcept
  {
    GetTimer(TracingLabel_).start();
  }

  void
  stopTracing() noexcept
  {
    GetTimer(TracingLabel_).stop();
  }

  void
  startForwarding() noexcept
  {
    GetTimer(ForwardingLabel_).start();
  }

  void
  stopForwarding() noexcept
  {
    GetTimer(ForwardingLabel_).stop();
  }

  static std::unique_ptr<Statistics>
  Create(const util::FilePath & sourceFile)
  {
    return std::make_unique<Statistics>(sourceFile);
  }
};

/**
 * Class keeping track of the internal state during Store Value Forwarding.
 */
struct StoreValueForwarding::Context final
{
  explicit Context(aa::AliasAnalysis & aliasAnalysis, Statistics & statistics) noexcept
      : outputTracer(),
        aliasAnalysis(aliasAnalysis),
        statistics(statistics)
  {
    // It is safe to do invariance caching.
    //  - outputs that are invariant in a structural node are never changed inside the node.
    //  - structural node inputs and outputs are never removed during the duration of this pass.
    outputTracer.setInvarianceCaching(true);
    outputTracer.setStructuralNodePolicy(
        rvsdg::OutputTracer::StructuralNodePolicy::traceThroughIfDetectedInvariant);
    outputTracer.setRegionPredicateCheckingEnabled(true);
    // If load/load forwarding is disabled, make the tracer skip loads
    outputTracer.setTraceThroughLoadedStates(DISABLE_LOAD_LOAD_FORWARDING);
  }

  // Counters used for statistics
  size_t numLoadsWithMemoryState = 0;
  size_t numLoadsWithoutMemoryState = 0;
  size_t numLoadsTracedToDeltaNode = 0;
  size_t numForwardedLoadsWithMemoryState = 0;
  size_t numForwardedLoadsWithoutMemoryState = 0;
  AliasQueryResponseCounter storeAAResponses;
  AliasQueryResponseCounter loadAAResponses;

  // Memoization of outputs that have been routed into regions
  struct OutputRegionHash
  {
    std::size_t
    operator()(const std::pair<rvsdg::Output *, rvsdg::Region *> & value) const
    {
      return std::hash<rvsdg::Output *>()(value.first) ^ std::hash<rvsdg::Region *>()(value.second);
    }
  };

  std::unordered_map<std::pair<rvsdg::Output *, rvsdg::Region *>, rvsdg::Output *, OutputRegionHash>
      routedOutputs{};

  OutputTracer outputTracer;

  rvsdg::RegionPredicateTracer regionPredicateTracer;

  // The AliasAnalysis instance used for all alias queries
  aa::AliasAnalysis & aliasAnalysis;

  Statistics & statistics;
};

StoreValueForwarding::~StoreValueForwarding() noexcept = default;

StoreValueForwarding::StoreValueForwarding()
    : Transformation("StoreValueForwarding")
{}

void
StoreValueForwarding::traverseInterProceduralRegion(rvsdg::Region & region)
{
  for (auto & node : region.Nodes())
  {
    rvsdg::MatchTypeOrFail(
        node,
        [&](rvsdg::PhiNode & phiNode)
        {
          traverseInterProceduralRegion(*phiNode.subregion());
        },
        [&](rvsdg::LambdaNode & lambdaNode)
        {
          // Output tracing is only done intra-procedural in this pass, and we are about to process
          // a new lambda node. Clear the tracing cache to free up the memory from the last lambda
          // we processed.
          context_->outputTracer.clearInvarianceCache();

          traverseIntraProceduralRegion(*lambdaNode.subregion());
        },
        [&]([[maybe_unused]] rvsdg::DeltaNode & deltaNode)
        {
          // Do nothing about delta nodes
        });
  }
}

void
StoreValueForwarding::traverseIntraProceduralRegion(rvsdg::Region & region)
{
  rvsdg::TopDownTraverser traverser(&region);
  for (auto node : traverser)
  {
    rvsdg::MatchTypeOrFail(
        *node,
        [&](rvsdg::GammaNode & gammaNode)
        {
          for (auto & subregion : gammaNode.Subregions())
          {
            traverseIntraProceduralRegion(subregion);
          }
        },
        [&](rvsdg::ThetaNode & thetaNode)
        {
          traverseIntraProceduralRegion(*thetaNode.subregion());
        },
        [&](rvsdg::SimpleNode & simpleNode)
        {
          if (is<LoadNonVolatileOperation>(&simpleNode))
          {
            processLoad(simpleNode);
          }

          // For other node types, we don't need to do anything for store value forwarding
        });
  }

  // We used to do region.prune(false) here,
  // but alias analysis queries are cached based on pointer origins,
  // so removing nodes could risk re-use of addresses that are currently used as cache keys.
  // Instead, pruning happens at the very end of the pass
  // FIXME: Use GraphObserver to do proper cache invalidation
}

// Enum containing the possible relationships between a load operation and a store node
enum class StoreNodeInfo
{
  ValueForwarding,  // The store can be forwarded to the load node
  ClobberNoForward, // The store may clobber the load, but the stored value can not be forwarded.
                    // This can for example be because the addresses are not MustAlias,
                    // or that the type of the stored value and the loaded value are not identical.
  NoClobber         // The store is guaranteed to not clobber the loaded value
};

// Enum containing the possible relationships between a load operation and a previous load
enum class LoadNodeInfo
{
  ValueForwarding, // The load can be forwarded
  NoClobber,       // The load can not be forwarded, but it is not a clobber
};

// When tracing backwards from a load node through memory state edges, we store points
// at which a store writes to the load node, an aliasing load is performed,
// or a structural node causes the loaded value to have multiple possible origins.
// These points are known as ValueOrigins
struct ValueOrigin
{
  enum class Kind
  {
    Unknown,         // Tracing does not lead to a known value origin in all branches
    Uninitialized,   // Tracing leads to uninitialized memory, like an alloca
    LoadNode,        // Tracing leads to exactly one load node, and it is not inside a subregion
    StoreNode,       // Tracing leads to exactly one store node, and it is not inside a subregion
    GammaNodeOutput, // Tracing leads to a gamma output, but all branches trace to value origins
    ThetaNodeOutput, // Tracing leads to a theta output, with a value origin inside
    ThetaNodePre,    // Tracing leads to the pre value of a loop variable
    PreLoopLoad      // The value loaded at loop entry, materialized before the theta
  };

  Kind kind;
  rvsdg::Node * node;

  // No default constructor
  ValueOrigin() = delete;

  [[nodiscard]] bool
  isKnown() const
  {
    return kind != Kind::Unknown;
  }

  [[nodiscard]] bool
  operator==(const ValueOrigin & other) const noexcept
  {
    return kind == other.kind && node == other.node;
  }

  [[nodiscard]] bool
  operator!=(const ValueOrigin & other) const noexcept
  {
    return !(*this == other);
  }

  static ValueOrigin
  createUnknown()
  {
    return ValueOrigin{ Kind::Unknown, nullptr };
  }

  static ValueOrigin
  createUninitialized()
  {
    return ValueOrigin{ Kind::Uninitialized, nullptr };
  }

  static ValueOrigin
  createStoreNode(rvsdg::SimpleNode & storeNode)
  {
    return ValueOrigin{ Kind::StoreNode, &storeNode };
  }

  static ValueOrigin
  createLoadNode(rvsdg::SimpleNode & loadNode)
  {
    return ValueOrigin{ Kind::LoadNode, &loadNode };
  }

  static ValueOrigin
  createGammaNodeOutput(rvsdg::GammaNode & gammaNode)
  {
    return ValueOrigin{ Kind::GammaNodeOutput, &gammaNode };
  }

  static ValueOrigin
  createThetaNodeOutput(rvsdg::ThetaNode & thetaNode)
  {
    return ValueOrigin{ Kind::ThetaNodeOutput, &thetaNode };
  }

  static ValueOrigin
  createThetaNodePre(rvsdg::ThetaNode & thetaNode)
  {
    return ValueOrigin{ Kind::ThetaNodePre, &thetaNode };
  }

  static ValueOrigin
  createPreLoopLoad(rvsdg::ThetaNode & thetaNode)
  {
    return ValueOrigin{ Kind::PreLoopLoad, &thetaNode };
  }
};

namespace
{

bool
isRegionWithin(const rvsdg::Region & region, const rvsdg::Region & ancestor)
{
  if (&region == &ancestor)
    return true;

  return rvsdg::Region::isAncestor(region, ancestor);
}

bool
isPureAddressOperation(const rvsdg::Operation & operation)
{
  return is<GetElementPtrOperation>(operation) || is<SExtOperation>(operation)
      || is<ZExtOperation>(operation) || is<TruncOperation>(operation)
      || is<BitToIntegerTypeOperation>(operation) || is<IntegerToBitTypeOperation>(operation)
      || is<IntegerBinaryOperation>(operation) || is<IntegerConstantOperation>(operation)
      || is<SelectOperation>(operation) || is<ConstantPointerNullOperation>(operation);
}

bool
canMaterializeAddressToRegion(
    rvsdg::Output & output,
    rvsdg::Region & targetRegion,
    rvsdg::ThetaNode & thetaNode,
    OutputTracer & tracer,
    util::HashSet<rvsdg::Output *> & visited)
{
  auto & tracedOutput = tracer.trace(output);
  if (&tracedOutput != &output)
    return canMaterializeAddressToRegion(tracedOutput, targetRegion, thetaNode, tracer, visited);

  if (output.region() == &targetRegion)
    return true;

  if (rvsdg::Region::isAncestor(targetRegion, *output.region()))
    return true;

  if (!isRegionWithin(*output.region(), *thetaNode.subregion()))
    return false;

  if (visited.Contains(&output))
    return true;
  visited.insert(&output);

  auto simpleNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(output);
  if (!simpleNode || !isPureAddressOperation(simpleNode->GetOperation()))
    return false;

  for (auto & input : simpleNode->Inputs())
  {
    if (!canMaterializeAddressToRegion(*input.origin(), targetRegion, thetaNode, tracer, visited))
      return false;
  }

  return true;
}

rvsdg::Output *
materializeAddressToRegion(
    rvsdg::Output & output,
    rvsdg::Region & targetRegion,
    rvsdg::ThetaNode & thetaNode,
    OutputTracer & tracer,
    std::unordered_map<rvsdg::Output *, rvsdg::Output *> & clonedOutputs)
{
  auto & tracedOutput = tracer.trace(output);
  if (&tracedOutput != &output)
    return materializeAddressToRegion(tracedOutput, targetRegion, thetaNode, tracer, clonedOutputs);

  if (output.region() == &targetRegion)
    return &output;

  if (rvsdg::Region::isAncestor(targetRegion, *output.region()))
    return &rvsdg::RouteToRegion(output, targetRegion);

  if (!isRegionWithin(*output.region(), *thetaNode.subregion()))
    return nullptr;

  if (auto it = clonedOutputs.find(&output); it != clonedOutputs.end())
    return it->second;

  auto simpleNode = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(output);
  if (!simpleNode || !isPureAddressOperation(simpleNode->GetOperation()))
    return nullptr;

  std::vector<rvsdg::Output *> operands;
  operands.reserve(simpleNode->ninputs());
  for (auto & input : simpleNode->Inputs())
  {
    auto * operand =
        materializeAddressToRegion(*input.origin(), targetRegion, thetaNode, tracer, clonedOutputs);
    if (!operand)
      return nullptr;
    operands.push_back(operand);
  }

  auto * copiedNode = simpleNode->copy(&targetRegion, operands);
  for (size_t n = 0; n < simpleNode->noutputs(); n++)
    clonedOutputs[simpleNode->output(n)] = copiedNode->output(n);

  return copiedNode->output(output.index());
}

}

/**
 * Helper class holding info during tracing of the memory states going to a given load node.
 * Can trace into structural nodes, and keep track of separate value origins for separate regions.
 * If all branches lead to a value origin that can be forwarded, forwarding can be performed.
 */
class LoadTracingInfo
{
public:
  LoadTracingInfo(
      rvsdg::SimpleNode & loadNode,
      OutputTracer & tracer,
      aa::AliasAnalysis & aliasAnalysis,
      rvsdg::RegionPredicateTracer & regionPredicateTracer)
      : loadNode(loadNode),
        tracer(tracer),
        aliasAnalysis(aliasAnalysis),
        regionPredicateTracer(regionPredicateTracer)
  {
    JLM_ASSERT(is<LoadNonVolatileOperation>(&loadNode));
    loadedAddress = &llvm::traceOutput(*LoadOperation::AddressInput(loadNode).origin(), false);
    loadedType = LoadOperation::LoadedValueOutput(loadNode).Type();
    loadedTypeSize = GetTypeStoreSize(*loadedType);
  }

  /**
   * Performs tracing of memory states to find value origin(s) that can be forwarded to the load.
   * If tracing leads to nodes that may or may not clobber the load,
   * or if different memory state inputs lead to different value origins,
   * value forwarding is not possible, and false is returned.
   * Different branches of structural nodes can lead to different value origins,
   * as long as all memory states lead to the same store node in each branch.
   * @return true iff all memory state inputs could be traced to the same value origin(s).
   */
  bool
  traceAllMemoryStateInputs()
  {
    JLM_ASSERT(LoadOperation::numMemoryStates(loadNode) != 0);

    // Perform tracing from each memory state input to find exactly what store it leads to
    for (auto & memoryStateInput : LoadOperation::MemoryStateInputs(loadNode))
    {
      // Tracing starts at the load, so no loop back-edges have been taken yet
      auto lastValueOrigin = getLastValueOriginBeforeInput(memoryStateInput, false);

      // If the memory state input cannot be traced back to value origins,
      // or different memory state inputs lead to different value origins in the same branch,
      // forwarding is not possible
      if (!lastValueOrigin.isKnown())
        return false;
    }

    // During tracing, loop back-edges are never followed, but instead added to a list.
    // Go through the list to ensure all back-edges have been traced as well.
    while (!loopVarPostsToTrace.IsEmpty())
    {
      auto loopVarPost = *loopVarPostsToTrace.Items().begin();
      // A loop back-edge has been followed, so pass in true
      auto * previousActiveTheta = activeBackEdgeTheta;
      const bool previousUsePreInputs = activeAddressUsesPreInputs;
      activeBackEdgeTheta = dynamic_cast<rvsdg::ThetaNode *>(loopVarPost->region()->node());
      activeAddressUsesPreInputs = false;
      const bool previousTracingBackEdgePost = tracingBackEdgePost;
      tracingBackEdgePost = true;
      auto lastValueOrigin = getLastValueOriginBeforeInput(*loopVarPost, true);
      tracingBackEdgePost = previousTracingBackEdgePost;
      activeBackEdgeTheta = previousActiveTheta;
      activeAddressUsesPreInputs = previousUsePreInputs;
      if (!lastValueOrigin.isKnown())
        return false;

      loopVarPostsToTrace.Remove(loopVarPost);
    }

    return true;
  }

  /**
   * After tracing has finished, provides the last value origin before the given \p node.
   * @param node the node to trace backwards from
   * @param loopBackEdgeMaybeTaken if true, the function uses the most conservative value origin
   *        for the node, which does not make any assumptions about loop back-edges.
   *        If false, or if tracing never reached the node after following a back-edge,
   *        the value origin found under the assumption that no back-edges have been taken is used.
   * @return the last value origin before the given node, or nullopt if the node was never reached.
   */
  std::optional<ValueOrigin>
  getLastValueOriginBeforeNode(rvsdg::Node & node, bool loopBackEdgeMaybeTaken)
  {
    const auto findWithFallback = [&](bool loopBackEdgeTaken)
    {
      return lookupOrigin(lastValueOriginBeforeNode, &node, loopBackEdgeTaken);
    };

    if (loopBackEdgeMaybeTaken)
    {
      if (auto result = findWithFallback(true))
        return result;
    }

    if (auto result = findWithFallback(false))
      return result;

    for (const auto & [key, value] : lastValueOriginBeforeNode)
    {
      if (key.item == &node && key.loopBackEdgeTaken == loopBackEdgeMaybeTaken && value.isKnown())
        return value;
    }

    for (const auto & [key, value] : lastValueOriginBeforeNode)
    {
      if (key.item == &node && value.isKnown())
        return value;
    }

    for (const auto & [key, value] : lastValueOriginBeforeNode)
    {
      if (key.item == &node)
        return value;
    }

    return std::nullopt;
  }

  /**
   * After tracing has finished, provides the last value origin before the end of a \p region.
   * Note that this value origin may be outside the region, if the region does not clobber.
   * @param region the region whose results are traced backwards from
   * @param loopBackEdgeMaybeTaken if true, the function uses the most conservative value origin
   *        for the region, which does not make any assumptions about loop back-edges.
   *        If false, or if tracing never reached the region after following a back-edge,
   *        the value origin found under the assumption that no back-edges have been taken is used.
   * @return the last value origin in the \p region, or nullopt if the region was never reached.
   */
  std::optional<ValueOrigin>
  getLastValueOriginInRegion(rvsdg::Region & region, bool loopBackEdgeMaybeTaken)
  {
    const auto findWithFallback = [&](bool loopBackEdgeTaken)
    {
      return lookupOrigin(lastValueOriginInRegion, &region, loopBackEdgeTaken);
    };

    if (loopBackEdgeMaybeTaken)
    {
      if (auto result = findWithFallback(true))
        return result;
    }

    if (auto result = findWithFallback(false))
      return result;

    for (const auto & [key, value] : lastValueOriginInRegion)
    {
      if (key.item == &region && key.loopBackEdgeTaken == loopBackEdgeMaybeTaken && value.isKnown())
        return value;
    }

    for (const auto & [key, value] : lastValueOriginInRegion)
    {
      if (key.item == &region && value.isKnown())
        return value;
    }

    for (const auto & [key, value] : lastValueOriginInRegion)
    {
      if (key.item == &region)
        return value;
    }

    return std::nullopt;
  }

  // The theta whose back-edge is currently being traced, if any.
  rvsdg::ThetaNode * activeBackEdgeTheta = nullptr;
  // If true, activeTheta loop arguments are substituted by their loop entry inputs.
  bool activeAddressUsesPreInputs = false;
  // If true, the current trace originates from a theta loop back-edge post value.
  bool tracingBackEdgePost = false;

  rvsdg::Output &
  getOrCreatePreLoopLoad(rvsdg::ThetaNode & thetaNode)
  {
    auto & outerRegion = *thetaNode.region();
    auto it = preLoopLoads.find(&thetaNode);
    if (it == preLoopLoads.end())
    {
      auto memoryInput = preLoopLoadMemoryInputs.find(&thetaNode);
      JLM_ASSERT(memoryInput != preLoopLoadMemoryInputs.end());

      std::unordered_map<rvsdg::Output *, rvsdg::Output *> clonedOutputs;
      auto * address =
          materializeAddressToRegion(*loadedAddress, outerRegion, thetaNode, tracer, clonedOutputs);
      JLM_ASSERT(address != nullptr);

      auto & memoryOrigin = *memoryInput->second->origin();
      auto & routedMemoryOrigin = memoryOrigin.region() == &outerRegion
                                    ? memoryOrigin
                                    : rvsdg::RouteToRegion(memoryOrigin, outerRegion);

      const auto alignment =
          util::assertedCast<const LoadOperation>(&loadNode.GetOperation())->GetAlignment();
      auto & newLoadNode = LoadNonVolatileOperation::CreateNode(
          *address,
          { &routedMemoryOrigin },
          loadedType,
          alignment);
      auto & loadedValue = LoadOperation::LoadedValueOutput(newLoadNode);
      auto & memoryOutput = *LoadOperation::MemoryStateOutputs(newLoadNode).begin();

      memoryInput->second->divert_to(&memoryOutput);
      it = preLoopLoads.emplace(&thetaNode, std::pair(&loadedValue, &memoryOutput)).first;
    }

    JLM_ASSERT(it->second.first->region() == &outerRegion);
    return *it->second.first;
  }

private:
  // Affine equality is used to relate loop-carried address induction variables across iterations.
  struct AffineExpression
  {
    std::map<const rvsdg::Output *, uint64_t> terms;
    uint64_t constant = 0;

    void
    add(const AffineExpression & other, bool subtract)
    {
      for (auto & [atom, coefficient] : other.terms)
      {
        auto & target = terms[atom];
        target = subtract ? target - coefficient : target + coefficient;
        if (target == 0)
          terms.erase(atom);
      }
      constant = subtract ? constant - other.constant : constant + other.constant;
    }

    bool
    operator==(const AffineExpression & other) const noexcept
    {
      return terms == other.terms && constant == other.constant;
    }
  };

  // Finds the branch a loop takes when it continues to the next iteration, if the gamma directly
  // produces the theta predicate with constant control values.
  std::optional<size_t>
  getLoopContinuationBranch(rvsdg::GammaNode & gammaNode)
  {
    auto thetaNode = dynamic_cast<rvsdg::ThetaNode *>(gammaNode.region()->node());
    if (!thetaNode)
      return std::nullopt;

    auto * predicateOrigin = thetaNode->predicate()->origin();
    if (rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(*predicateOrigin) != &gammaNode)
      return std::nullopt;

    const auto predicateExitVar = gammaNode.MapOutputExitVar(*predicateOrigin);
    std::optional<size_t> continuationBranch;
    for (size_t n = 0; n < predicateExitVar.branchResult.size(); n++)
    {
      auto & branchOrigin = *predicateExitVar.branchResult[n]->origin();
      auto [node, controlOp] =
          rvsdg::TryGetSimpleNodeAndOptionalOp<rvsdg::ControlConstantOperation>(branchOrigin);
      if (!node || !controlOp)
        return std::nullopt;

      if (controlOp->value().alternative() != 0)
      {
        if (continuationBranch.has_value())
          return std::nullopt;
        continuationBranch = n;
      }
    }
    return continuationBranch;
  }

  bool
  isGammaBranchRelevant(
      size_t branchIndex,
      rvsdg::Region & branchRegion,
      const std::optional<size_t> & continuationBranch)
  {
    if (continuationBranch.has_value())
      return *continuationBranch == branchIndex;

    return regionPredicateTracer.isReachableFromRegion(*loadNode.region(), branchRegion);
  }

  // Resolves gamma results along the loop continuation path, so equivalent post-iteration values
  // written through different loop variables can be compared structurally.
  rvsdg::Output *
  canonicalizePostOrigin(rvsdg::Output & output, size_t depth = 0)
  {
    if (depth > 32)
      return &output;

    if (auto gammaNode = rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(output))
    {
      const auto exitVar = gammaNode->MapOutputExitVar(output);
      const auto continuationBranch = getLoopContinuationBranch(*gammaNode);
      rvsdg::Output * commonOrigin = nullptr;
      bool foundRelevantBranch = false;
      for (size_t n = 0; n < exitVar.branchResult.size(); n++)
      {
        auto branchResult = exitVar.branchResult[n];
        if (!isGammaBranchRelevant(n, *branchResult->region(), continuationBranch))
          continue;

        foundRelevantBranch = true;
        auto * origin = canonicalizePostOrigin(*branchResult->origin(), depth + 1);
        if (commonOrigin == nullptr)
          commonOrigin = origin;
        else if (commonOrigin != origin)
          return &output;
      }

      if (foundRelevantBranch && commonOrigin != nullptr)
        return commonOrigin;
    }

    return &output;
  }

  rvsdg::Output &
  getLoopVarPreShiftedReplacement(const rvsdg::ThetaNode::LoopVar & loopVar)
  {
    if (activeAddressUsesPreInputs)
      return *loopVar.input->origin();

    return *canonicalizePostOrigin(*loopVar.post->origin());
  }

  rvsdg::Output *
  canonicalizeLoopVarOutput(rvsdg::Output & output)
  {
    auto thetaNode = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(output);
    if (!thetaNode)
      return &output;

    const auto loopVar = thetaNode->MapPreLoopVar(output);
    auto * canonicalPost = canonicalizePostOrigin(*loopVar.post->origin());
    for (const auto & candidate : thetaNode->GetLoopVars())
    {
      if (candidate.input->origin() == loopVar.input->origin()
          && canonicalizePostOrigin(*candidate.post->origin()) == canonicalPost)
        return candidate.pre;
    }

    return loopVar.pre;
  }

  bool
  tryBuildAffine(
      rvsdg::Output & output,
      bool shifted,
      rvsdg::ThetaNode * activeTheta,
      AffineExpression & result,
      size_t depth = 0)
  {
    if (depth > 64)
      return false;

    auto * current = &tracer.trace(output);
    if (shifted && activeTheta && !isRegionWithin(*current->region(), *activeTheta->subregion()))
      shifted = false;

    if (shifted && activeTheta)
    {
      if (auto thetaNode = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(*current);
          thetaNode == activeTheta)
      {
        const auto loopVar = activeTheta->MapPreLoopVar(*current);
        return tryBuildAffine(
            getLoopVarPreShiftedReplacement(loopVar),
            false,
            activeTheta,
            result,
            depth + 1);
      }
    }

    if (const auto constant = tryGetConstantSignedInteger(*current))
    {
      result.constant += static_cast<uint64_t>(*constant);
      return true;
    }

    const auto tryFoldCastConstant = [&](const rvsdg::SimpleNode & node,
                                         const auto & extendFunction) -> bool
    {
      AffineExpression operand;
      if (!tryBuildAffine(*node.input(0)->origin(), shifted, activeTheta, operand, depth + 1)
          || !operand.terms.empty())
        return false;

      AffineExpression folded;
      folded.constant = extendFunction(static_cast<int64_t>(operand.constant));
      result.add(folded, false);
      return true;
    };

    if (auto [sextNode, sextOp] = rvsdg::TryGetSimpleNodeAndOptionalOp<SExtOperation>(*current);
        sextNode && sextOp)
    {
      const auto sourceBits = sextOp->nsrcbits();
      return tryFoldCastConstant(
          *sextNode,
          [&](int64_t value)
          {
            return static_cast<uint64_t>(util::truncateAndSignExtend(value, sourceBits));
          });
    }

    if (auto [zextNode, zextOp] = rvsdg::TryGetSimpleNodeAndOptionalOp<ZExtOperation>(*current);
        zextNode && zextOp)
    {
      const auto sourceBits = zextOp->nsrcbits();
      return tryFoldCastConstant(
          *zextNode,
          [&](int64_t value)
          {
            return static_cast<uint64_t>(util::truncateAndZeroExtend(value, sourceBits));
          });
    }

    if (auto [truncNode, truncOp] = rvsdg::TryGetSimpleNodeAndOptionalOp<TruncOperation>(*current);
        truncNode && truncOp)
    {
      const auto destinationBits = truncOp->ndstbits();
      return tryFoldCastConstant(
          *truncNode,
          [&](int64_t value)
          {
            return static_cast<uint64_t>(util::truncateAndSignExtend(value, destinationBits));
          });
    }

    if (auto [addNode, addOp] = rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerAddOperation>(*current);
        addNode && addOp)
    {
      AffineExpression lhs;
      AffineExpression rhs;
      if (!tryBuildAffine(*addNode->input(0)->origin(), shifted, activeTheta, lhs, depth + 1)
          || !tryBuildAffine(*addNode->input(1)->origin(), shifted, activeTheta, rhs, depth + 1))
        return false;
      lhs.add(rhs, false);
      result.add(lhs, false);
      return true;
    }

    if (auto [subNode, subOp] = rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerSubOperation>(*current);
        subNode && subOp)
    {
      AffineExpression lhs;
      AffineExpression rhs;
      if (!tryBuildAffine(*subNode->input(0)->origin(), shifted, activeTheta, lhs, depth + 1)
          || !tryBuildAffine(*subNode->input(1)->origin(), shifted, activeTheta, rhs, depth + 1))
        return false;
      lhs.add(rhs, true);
      result.add(lhs, false);
      return true;
    }

    if (shifted && activeTheta != nullptr)
      return false;

    auto * atom = canonicalizeLoopVarOutput(*current);
    result.terms[atom] += 1;
    return true;
  }

  struct ComparisonKey
  {
    const rvsdg::Output * left;
    const rvsdg::Output * right;
    bool leftShifted;

    bool
    operator==(const ComparisonKey & other) const noexcept
    {
      return left == other.left && right == other.right && leftShifted == other.leftShifted;
    }
  };

  struct ComparisonKeyHash
  {
    std::size_t
    operator()(const ComparisonKey & key) const noexcept
    {
      return util::CombineHashes(
          std::hash<const rvsdg::Output *>()(key.left),
          std::hash<const rvsdg::Output *>()(key.right),
          std::hash<bool>()(key.leftShifted));
    }
  };

  struct PreSubstitution
  {
    const rvsdg::Output * pre;
    rvsdg::Output * replacement;
  };

  bool
  isLoopVarInvariantToInput(rvsdg::ThetaNode & thetaNode, const rvsdg::ThetaNode::LoopVar & loopVar)
  {
    const auto key = std::make_pair(&thetaNode, loopVar.pre);
    if (auto it = loopVarInvariantCache.find(key); it != loopVarInvariantCache.end())
      return it->second;

    // Recursive checks through mutually dependent loop variables must not revisit the same check.
    if (!loopVarInvariantChecksInProgress.insert(key).second)
      return false;

    const PreSubstitution substitution{ loopVar.pre, loopVar.input->origin() };
    util::HashSet<ComparisonKey, ComparisonKeyHash> visited;
    const bool invariant = compareOutputs(
        *loopVar.post->origin(),
        *loopVar.input->origin(),
        false,
        nullptr,
        visited,
        &substitution);
    loopVarInvariantChecksInProgress.erase(key);
    loopVarInvariantCache.emplace(key, invariant);
    return invariant;
  }

  bool
  compareOutputs(
      rvsdg::Output & left,
      rvsdg::Output & right,
      bool leftShifted,
      rvsdg::ThetaNode * activeTheta,
      util::HashSet<ComparisonKey, ComparisonKeyHash> & visited,
      const PreSubstitution * preSubstitution = nullptr)
  {
    auto * leftOutput = &tracer.trace(left);
    auto * rightOutput = &tracer.trace(right);
    if (preSubstitution != nullptr)
    {
      if (leftOutput == preSubstitution->pre)
      {
        leftOutput = &tracer.trace(*preSubstitution->replacement);
        leftShifted = false;
      }
      if (rightOutput == preSubstitution->pre)
        rightOutput = &tracer.trace(*preSubstitution->replacement);
    }

    if (leftShifted && activeTheta
        && !isRegionWithin(*leftOutput->region(), *activeTheta->subregion()))
      leftShifted = false;

    if (leftShifted && activeTheta)
    {
      if (auto thetaNode = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(*leftOutput);
          thetaNode == activeTheta)
      {
        const auto loopVar = activeTheta->MapPreLoopVar(*leftOutput);
        return compareOutputs(
            getLoopVarPreShiftedReplacement(loopVar),
            *rightOutput,
            false,
            activeTheta,
            visited,
            preSubstitution);
      }
    }

    if (*leftOutput->Type() != *rightOutput->Type())
      return false;

    if (!leftShifted && leftOutput == rightOutput)
      return true;

    const ComparisonKey key{ leftOutput, rightOutput, leftShifted };
    if (visited.Contains(key))
      return true;
    visited.insert(key);

    if (const auto integerType = std::dynamic_pointer_cast<const IntegerType>(leftOutput->Type());
        integerType && integerType->numBits() <= 64)
    {
      AffineExpression leftAffine;
      AffineExpression rightAffine;
      if (tryBuildAffine(*leftOutput, leftShifted, activeTheta, leftAffine)
          && tryBuildAffine(*rightOutput, false, activeTheta, rightAffine)
          && leftAffine == rightAffine)
        return true;
    }

    if (auto leftTheta = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(*leftOutput))
    {
      auto rightTheta = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(*rightOutput);
      if (leftTheta == rightTheta)
      {
        const auto leftLoopVar = leftTheta->MapPreLoopVar(*leftOutput);
        const auto rightLoopVar = rightTheta->MapPreLoopVar(*rightOutput);
        if (leftLoopVar.pre == rightLoopVar.pre)
          return true;

        if (!compareOutputs(
                *leftLoopVar.input->origin(),
                *rightLoopVar.input->origin(),
                leftShifted,
                activeTheta,
                visited,
                preSubstitution))
          return false;

        return compareOutputs(
            *leftLoopVar.post->origin(),
            *rightLoopVar.post->origin(),
            leftShifted,
            activeTheta,
            visited,
            preSubstitution);
      }

      const auto loopVar = leftTheta->MapPreLoopVar(*leftOutput);
      if (!isLoopVarInvariantToInput(*leftTheta, loopVar))
        return false;

      return compareOutputs(
          *loopVar.input->origin(),
          *rightOutput,
          false,
          activeTheta,
          visited,
          preSubstitution);
    }

    if (auto rightTheta = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(*rightOutput))
    {
      const auto loopVar = rightTheta->MapPreLoopVar(*rightOutput);
      if (!isLoopVarInvariantToInput(*rightTheta, loopVar))
        return false;

      return compareOutputs(
          *leftOutput,
          *loopVar.input->origin(),
          leftShifted,
          activeTheta,
          visited,
          preSubstitution);
    }

    if (auto leftGamma = rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(*leftOutput))
    {
      const auto leftExitVar = leftGamma->MapOutputExitVar(*leftOutput);
      if (auto rightGamma = rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(*rightOutput);
          rightGamma == leftGamma)
      {
        const auto rightExitVar = rightGamma->MapOutputExitVar(*rightOutput);
        JLM_ASSERT(leftExitVar.branchResult.size() == rightExitVar.branchResult.size());
        const auto continuationBranch = getLoopContinuationBranch(*leftGamma);
        bool foundRelevantBranch = false;
        for (size_t n = 0; n < leftExitVar.branchResult.size(); n++)
        {
          auto branchResult = leftExitVar.branchResult[n];
          if (!isGammaBranchRelevant(n, *branchResult->region(), continuationBranch))
            continue;

          foundRelevantBranch = true;
          if (!compareOutputs(
                  *branchResult->origin(),
                  *rightExitVar.branchResult[n]->origin(),
                  leftShifted,
                  activeTheta,
                  visited,
                  preSubstitution))
            return false;
        }
        return foundRelevantBranch;
      }

      const auto continuationBranch = getLoopContinuationBranch(*leftGamma);
      bool foundRelevantBranch = false;
      for (size_t n = 0; n < leftExitVar.branchResult.size(); n++)
      {
        auto branchResult = leftExitVar.branchResult[n];
        if (!isGammaBranchRelevant(n, *branchResult->region(), continuationBranch))
          continue;

        foundRelevantBranch = true;
        if (!compareOutputs(
                *branchResult->origin(),
                *rightOutput,
                leftShifted,
                activeTheta,
                visited,
                preSubstitution))
          return false;
      }
      return foundRelevantBranch;
    }

    if (auto rightGamma = rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(*rightOutput))
    {
      const auto rightExitVar = rightGamma->MapOutputExitVar(*rightOutput);
      const auto continuationBranch = getLoopContinuationBranch(*rightGamma);
      bool foundRelevantBranch = false;
      for (size_t n = 0; n < rightExitVar.branchResult.size(); n++)
      {
        auto branchResult = rightExitVar.branchResult[n];
        if (!isGammaBranchRelevant(n, *branchResult->region(), continuationBranch))
          continue;

        foundRelevantBranch = true;
        if (!compareOutputs(
                *leftOutput,
                *branchResult->origin(),
                leftShifted,
                activeTheta,
                visited,
                preSubstitution))
          return false;
      }
      return foundRelevantBranch;
    }

    auto leftSimple = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(*leftOutput);
    auto rightSimple = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(*rightOutput);
    if (!leftSimple || !rightSimple)
      return false;

    if (leftSimple->noutputs() != rightSimple->noutputs()
        || leftSimple->ninputs() != rightSimple->ninputs()
        || leftSimple->GetOperation() != rightSimple->GetOperation()
        || leftOutput->index() != rightOutput->index()
        || !isPureAddressOperation(leftSimple->GetOperation()))
      return false;

    for (auto & leftInput : leftSimple->Inputs())
    {
      auto & rightInput = *rightSimple->input(leftInput.index());
      if (!compareOutputs(
              *leftInput.origin(),
              *rightInput.origin(),
              leftShifted,
              activeTheta,
              visited,
              preSubstitution))
        return false;
    }

    return true;
  }

  bool
  addressesProvablyEqual(
      rvsdg::Output & left,
      rvsdg::Output & right,
      rvsdg::ThetaNode * activeTheta)
  {
    util::HashSet<ComparisonKey, ComparisonKeyHash> visited;
    return compareOutputs(left, right, activeTheta != nullptr, activeTheta, visited);
  }

  bool
  isLoadAddressVariantInTheta(rvsdg::ThetaNode & thetaNode)
  {
    auto [it, inserted] = loadAddressVariantCache.emplace(&thetaNode, false);
    if (inserted)
    {
      const bool previousUsePreInputs = activeAddressUsesPreInputs;
      activeAddressUsesPreInputs = false;
      const bool invariant = addressesProvablyEqual(*loadedAddress, *loadedAddress, &thetaNode);
      activeAddressUsesPreInputs = previousUsePreInputs;
      it->second = !invariant;
    }
    return it->second;
  }

  bool
  canUseLoopBackEdgeAddressShift() const
  {
    return activeBackEdgeTheta != nullptr
        && isRegionWithin(*loadNode.region(), *activeBackEdgeTheta->subregion());
  }

  // A theta body runs at least once, so a load in the theta body directly can be materialized
  // before the theta to provide the first iteration value when the loop entry memory is unknown.
  bool
  canHoistPreLoopLoad(rvsdg::ThetaNode & thetaNode, const rvsdg::ThetaNode::LoopVar & loopVar)
  {
    if (loadNode.region() != thetaNode.subregion())
      return false;

    if (isLoadAddressVariantInTheta(thetaNode))
      return false;

    if (LoadOperation::numMemoryStates(loadNode) != 1)
      return false;

    if (!is<MemoryStateType>(loopVar.pre->Type()))
      return false;

    util::HashSet<rvsdg::Output *> visited;
    if (!canMaterializeAddressToRegion(
            *loadedAddress,
            *thetaNode.region(),
            thetaNode,
            tracer,
            visited))
      return false;

    auto it = preLoopLoadMemoryInputs.find(&thetaNode);
    if (it == preLoopLoadMemoryInputs.end())
      preLoopLoadMemoryInputs.emplace(&thetaNode, loopVar.input);
    else if (it->second != loopVar.input)
      return false;

    return true;
  }

  std::unordered_map<rvsdg::ThetaNode *, bool> loadAddressVariantCache;
  std::map<std::pair<const rvsdg::ThetaNode *, const rvsdg::Output *>, bool> loopVarInvariantCache;
  std::set<std::pair<const rvsdg::ThetaNode *, const rvsdg::Output *>>
      loopVarInvariantChecksInProgress;

  /**
   * Performs a simple alias analysis query between the \ref loadNode and the given store node,
   * to determine if they read and write from the same exact address,
   * possibly interfere, or if the operations are guaranteed to be fully independent.
   * @param storeNode the StoreOperation node
   */
  aa::AliasAnalysis::AliasQueryResponse
  queryAliasAnalysisWithStore(rvsdg::SimpleNode & storeNode)
  {
    JLM_ASSERT(is<StoreOperation>(&storeNode));

    auto & storeAddress = *StoreOperation::AddressInput(storeNode).origin();
    const auto storeType = StoreOperation::StoredValueInput(storeNode).Type();
    const auto storedSize = GetTypeStoreSize(*storeType);

    // Trace the store address now, to avoid duplicate work when multiple alias analyses are used
    auto & tracedStoredAddress = llvm::traceOutput(storeAddress, false);

    // Query the alias analysis
    const auto response =
        aliasAnalysis.Query(*loadedAddress, loadedTypeSize, tracedStoredAddress, storedSize);
    storeAAResponses.addResponse(response);

    if (canUseLoopBackEdgeAddressShift())
    {
      const bool variant = isLoadAddressVariantInTheta(*activeBackEdgeTheta);
      const bool preLoopAddressReuse = tracingBackEdgePost && activeAddressUsesPreInputs && variant;
      const bool shiftedEqual =
          !preLoopAddressReuse
          && addressesProvablyEqual(*loadedAddress, tracedStoredAddress, activeBackEdgeTheta);
      if (shiftedEqual)
        return aa::AliasAnalysis::MustAlias;

      if (response == aa::AliasAnalysis::NoAlias)
        return response;
      if (!variant && response == aa::AliasAnalysis::MustAlias)
        return response;
      return aa::AliasAnalysis::MayAlias;
    }

    return response;
  }

  /**
   * Performs a simple alias analysis query between the LoadTracingInfo's \ref loadNode,
   * and the other load node given as a parameter, to determine if they read from the same address.
   * @param otherLoadNode the LoadOperation node
   */
  aa::AliasAnalysis::AliasQueryResponse
  queryAliasAnalysisWithLoad(rvsdg::SimpleNode & otherLoadNode)
  {
    JLM_ASSERT(is<LoadOperation>(&otherLoadNode));

    auto & otherLoadAddress = *LoadOperation::AddressInput(otherLoadNode).origin();
    const auto otherLoadType = LoadOperation::LoadedValueOutput(otherLoadNode).Type();
    const auto otherLoadSize = GetTypeStoreSize(*otherLoadType);

    // Trace the store address now, to avoid duplicate work when multiple alias analyses are used
    auto & tracedOtherLoadAddress = llvm::traceOutput(otherLoadAddress, false);

    // Query the alias analysis
    const auto response =
        aliasAnalysis.Query(*loadedAddress, loadedTypeSize, tracedOtherLoadAddress, otherLoadSize);
    loadAAResponses.addResponse(response);

    if (canUseLoopBackEdgeAddressShift())
    {
      const bool variant = isLoadAddressVariantInTheta(*activeBackEdgeTheta);
      if (!variant
          && addressesProvablyEqual(*loadedAddress, tracedOtherLoadAddress, activeBackEdgeTheta))
        return aa::AliasAnalysis::MustAlias;

      return aa::AliasAnalysis::NoAlias;
    }

    return response;
  }

  /**
   * Attempts to trace the given memory state input back to a store node that can be forwarded.
   * If a store node that may alias the load is encountered, unknown is returned.
   * If structural nodes are encountered, all branches are traced.
   * If any of the branches are not traceable, unknown is returned.
   * If the branches lead to different store nodes, the structural node itself is returned.
   *
   * During tracing, the class keeps track of the last store before nodes and region exits.
   * If tracing different memory state chains lead to different "last store node before X",
   * store forwarding is not possible, and unknown is returned to terminate early.
   *
   * @param input the memory state input to trace from
   * @param loopBackEdgeTaken true if any loop back edge has been traced on the way to this input
   * @return the last node that stores to the memory loaded by the loadNode, before the input.
   */
  ValueOrigin
  getLastValueOriginBeforeInput(rvsdg::Input & input, bool loopBackEdgeTaken)
  {
    // If the input has already been traced, return the last result
    const auto inputKey = makeKey(&input, loopBackEdgeTaken);
    if (const auto it = lastValueOriginBeforeInput.find(inputKey);
        it != lastValueOriginBeforeInput.end())
      return it->second;

    auto result = getLastValueOriginBeforeInputInternal(input, loopBackEdgeTaken);

    // Add the result to the tracing maps
    lastValueOriginBeforeInput.insert_or_assign(inputKey, result);

    // If the input is on a node, add the result to the node map
    if (auto node = rvsdg::TryGetOwnerNode<rvsdg::Node>(input))
    {
      const auto key = makeKey(node, loopBackEdgeTaken);
      const auto [it, inserted] = lastValueOriginBeforeNode.emplace(key, result);

      // If the node already had a different last store value, give up
      if (!inserted && it->second != result)
        return ValueOrigin::createUnknown();
    }

    // If the input is a region exit, add the result to the region exit map
    if (auto regionResult = dynamic_cast<rvsdg::RegionResult *>(&input))
    {
      const auto region = regionResult->region();
      const auto key = makeKey(region, loopBackEdgeTaken);
      const auto [it, inserted] = lastValueOriginInRegion.emplace(key, result);

      // If the region already had a different last store value, give up
      if (!inserted && it->second != result)
        return ValueOrigin::createUnknown();
    }

    return result;
  }

  ValueOrigin
  getLastValueOriginBeforeInputInternal(rvsdg::Input & input, bool loopBackEdgeTaken)
  {
    // If region predication checking is disabled, always assume loop back-edges have been followed
    loopBackEdgeTaken |= !ENABLE_REGION_PREDICATE_CHECK;

    auto & tracedOutput = tracer.trace(*input.origin());

    // If tracing reached a store operation, look up its info
    if (auto [storeNode, storeOp] =
            rvsdg::TryGetSimpleNodeAndOptionalOp<StoreOperation>(tracedOutput);
        storeNode && storeOp)
    {
      // Volatile stores are not memory-state ordered in the same way, so be conservative
      if (!is<StoreNonVolatileOperation>(*storeOp))
        return ValueOrigin::createUnknown();

      // Lookup or create a store node info entry
      const auto storeKey = makeKey(storeNode, tracingBackEdgePost);
      auto [it, inserted] = storeNodeInfo.emplace(storeKey, StoreNodeInfo::ClobberNoForward);

      // If the store has not been encountered before, determine forwarding / clobbering
      if (inserted)
      {
        const auto aliasReponse = queryAliasAnalysisWithStore(*storeNode);
        switch (aliasReponse)
        {
        case aa::AliasAnalysis::MayAlias:
          it->second = StoreNodeInfo::ClobberNoForward;
          break;
        case aa::AliasAnalysis::NoAlias:
          it->second = StoreNodeInfo::NoClobber;
          break;
        case aa::AliasAnalysis::MustAlias:
        {
          // MustAlias means a store forwarding candidate was found,
          // but forwarding is only possible if the type matches
          auto storedType = StoreOperation::StoredValueInput(*storeNode).Type();
          if (*storedType == *loadedType)
            it->second = StoreNodeInfo::ValueForwarding;
          else
            it->second = StoreNodeInfo::ClobberNoForward;
          break;
        }
        default:
          JLM_UNREACHABLE("Unknown AliasAnalysis response");
        }
      }

      switch (it->second)
      {
      case StoreNodeInfo::ValueForwarding:
        return ValueOrigin::createStoreNode(*storeNode);
      case StoreNodeInfo::ClobberNoForward:
        return ValueOrigin::createUnknown();
      case StoreNodeInfo::NoClobber:
      {
        // If the store is not clobbering, keep tracing along the memory state chain
        auto & memoryStateInput = StoreOperation::MapMemoryStateOutputToInput(tracedOutput);
        return getLastValueOriginBeforeInput(memoryStateInput, loopBackEdgeTaken);
      }

      default:
        JLM_UNREACHABLE("Unknown StoreNodeInfo");
      }
    }

    // If tracing reached a load operation, check if it is a perfect match
    if (auto [otherLoadNode, otherLoadOp] =
            rvsdg::TryGetSimpleNodeAndOptionalOp<LoadOperation>(tracedOutput);
        otherLoadNode && otherLoadOp)
    {
      // Never forward across volatile loads
      if (!is<LoadNonVolatileOperation>(*otherLoadOp))
        return ValueOrigin::createUnknown();

      // Lookup or create a load node info entry
      const auto loadKey = makeKey(otherLoadNode, tracingBackEdgePost);
      auto [it, inserted] = loadNodeInfo.emplace(loadKey, LoadNodeInfo::NoClobber);

      // If the load has not been encountered before, determine if forwarding is possible
      if (inserted)
      {
        const auto aliasReponse = queryAliasAnalysisWithLoad(*otherLoadNode);
        switch (aliasReponse)
        {
        case aa::AliasAnalysis::MayAlias:
        case aa::AliasAnalysis::NoAlias:
          it->second = LoadNodeInfo::NoClobber;
          break;
        case aa::AliasAnalysis::MustAlias:
        {
          // MustAlias means a forwarding candidate was found,
          // but forwarding is only possible if the type matches
          auto otherLoadedType = LoadOperation::LoadedValueOutput(*otherLoadNode).Type();
          if (*otherLoadedType == *loadedType)
            it->second = LoadNodeInfo::ValueForwarding;
          else
            it->second = LoadNodeInfo::NoClobber;
          break;
        }
        default:
          JLM_UNREACHABLE("Unknown AliasAnalysis response");
        }
      }

      switch (it->second)
      {
      case LoadNodeInfo::ValueForwarding:
        return ValueOrigin::createLoadNode(*otherLoadNode);
      case LoadNodeInfo::NoClobber:
      {
        // If the load can not be forwarded, keep tracing along the memory state chain
        auto & memoryStateInput = LoadOperation::MapMemoryStateOutputToInput(tracedOutput);
        return getLastValueOriginBeforeInput(memoryStateInput, loopBackEdgeTaken);
      }

      default:
        JLM_UNREACHABLE("Unknown StoreNodeInfo");
      }
    }

    // For join operations, all the inputs must lead to the same last store
    if (auto [joinNode, joinOp] =
            rvsdg::TryGetSimpleNodeAndOptionalOp<MemoryStateJoinOperation>(tracedOutput);
        joinNode && joinOp)
    {
      if (joinNode->ninputs() == 0)
        return ValueOrigin::createUnknown();

      for (auto & input : joinNode->Inputs())
      {
        auto result = getLastValueOriginBeforeInput(input, loopBackEdgeTaken);
        if (!result.isKnown())
          return ValueOrigin::createUnknown();
      }

      // If none of the calls returned nullptr, there must a shared last store before the join
      const auto sharedLastValueOrigin =
          lastValueOriginBeforeNode.find(makeKey(joinNode, loopBackEdgeTaken));
      JLM_ASSERT(sharedLastValueOrigin != lastValueOriginBeforeNode.end());
      JLM_ASSERT(sharedLastValueOrigin->second.isKnown());
      return sharedLastValueOrigin->second;
    }

    // if tracing reaches an alloca, the value is uninitialized, so we can pick our own value
    if (auto [allocaNode, allocaOp] =
            rvsdg::TryGetSimpleNodeAndOptionalOp<AllocaOperation>(tracedOutput);
        allocaNode && allocaOp)
    {
      return ValueOrigin::createUninitialized();
    }

    if (auto [callExitSplitNode, callExitSplitOp] =
            rvsdg::TryGetSimpleNodeAndOptionalOp<CallExitMemoryStateSplitOperation>(tracedOutput);
        callExitSplitOp)
    {
      // If call tracethrough is not enabled, give up now
      if (!ENABLE_CALL_TRACETHROUGH)
        return ValueOrigin::createUnknown();

      // If the call may clobber the memory, value forwarding is not possible
      if (CallExitMemoryStateSplitOperation::mayCallModifyMemoryOfOutput(tracedOutput))
        return ValueOrigin::createUnknown();

      // Otherwise, try finding the corresponding memory state input and continue tracing
      auto memoryNodeId = CallExitMemoryStateSplitOperation::mapOutputToMemoryNodeId(tracedOutput);
      auto & callNodeOutput = *callExitSplitNode->input(0)->origin();
      auto [callNode, callOp] = rvsdg::TryGetSimpleNodeAndOptionalOp<CallOperation>(callNodeOutput);
      if (!callOp)
        return ValueOrigin::createUnknown();
      auto callEntryMerge = CallOperation::tryGetMemoryStateEntryMerge(*callNode);
      if (!callEntryMerge)
        return ValueOrigin::createUnknown();
      auto memoryStateInput = CallEntryMemoryStateMergeOperation::tryMapMemoryNodeIdToInput(
          *callEntryMerge,
          memoryNodeId);
      if (!memoryStateInput)
        return ValueOrigin::createUnknown();

      // Memory state input found, continue tracing
      return getLastValueOriginBeforeInput(*memoryStateInput, loopBackEdgeTaken);
    }

    // If we found an exit variable of a gamma node, trace each of its subregions
    if (auto gammaNode = rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(tracedOutput))
    {
      const auto exitVar = gammaNode->MapOutputExitVar(tracedOutput);

      // If all branches lead to the same value origin, return it directly.
      // If different last value origins have been observed, this becomes unknown
      std::optional<ValueOrigin> commonValueOrigin;
      const auto addObservedValueOrigin = [&](ValueOrigin origin)
      {
        // Ignore branches that lead to uninitialized
        if (origin.kind == ValueOrigin::Kind::Uninitialized)
          return;

        if (!commonValueOrigin.has_value())
          commonValueOrigin = origin;
        else if (commonValueOrigin.value() != origin)
          commonValueOrigin = ValueOrigin::createUnknown();
      };

      for (auto branchResult : exitVar.branchResult)
      {
        // Check if this gamma subregion was provably not taken before reaching the load node
        // We can only do this check if no back-edges have been taken.
        if (!loopBackEdgeTaken)
        {
          // If region predication checks has been disabled, loopBackEdgeTaken is always true
          JLM_ASSERT(ENABLE_REGION_PREDICATE_CHECK);

          auto & valueOriginRegion = *branchResult->region();
          auto & targetRegion = *loadNode.region();
          if (!regionPredicateTracer.isReachableFromRegion(targetRegion, valueOriginRegion))
          {
            // Mark the region as providing uninitialized memory, since it is never reached
            auto valueOrigin = ValueOrigin::createUninitialized();
            lastValueOriginInRegion.emplace(
                makeKey(&valueOriginRegion, loopBackEdgeTaken),
                valueOrigin);
            addObservedValueOrigin(valueOrigin);
            continue;
          }
        }

        auto lastValueOrigin = getLastValueOriginBeforeInput(*branchResult, loopBackEdgeTaken);

        // If any of the gamma branches is impossible to trace back to a last store,
        // give up on forwarding entirely
        if (!lastValueOrigin.isKnown())
          return ValueOrigin::createUnknown();

        // Keep track if there is a single shared last store in all branches
        addObservedValueOrigin(lastValueOrigin);
      }

      // If all branches lead to uninitialized memory
      if (!commonValueOrigin.has_value())
        return ValueOrigin::createUninitialized();

      // If there is exactly one shared origin for all branches
      if (commonValueOrigin->isKnown())
      {
        // The value origin is neither uninitialized nor unknown, so it must belong to a node
        JLM_ASSERT(commonValueOrigin->node);

        // Only return the origin if it is not inside one of the subregions
        if (commonValueOrigin->node->region()->node() != gammaNode)
          return *commonValueOrigin;
      }

      // The last value origin differs based on which branch is taken,
      // or is inside one of the gamma subregions, so return the gamma node itself
      return ValueOrigin::createGammaNodeOutput(*gammaNode);
    }

    // If we found an exit variable of a theta node, continue tracing on the inside
    if (auto thetaNode = rvsdg::TryGetOwnerNode<rvsdg::ThetaNode>(tracedOutput))
    {
      const auto loopVar = thetaNode->MapOutputLoopVar(tracedOutput);

      // We continue tracing from the loop var post, but we have not taken a back-edge to get there,
      // so we keep passing the loopBackEdgeTaken parameter unmodified.
      auto lastValueOrigin = getLastValueOriginBeforeInput(*loopVar.post, loopBackEdgeTaken);
      if (!lastValueOrigin.isKnown())
        return ValueOrigin::createUnknown();

      // if the last value before the end of the theta subregion is the pre of the same theta,
      // the loaded memory may be loop invariant, and tracing can continue from before the theta.
      if (lastValueOrigin.kind == ValueOrigin::Kind::ThetaNodePre
          && lastValueOrigin.node == thetaNode)
      {
        // A trace that assumes no back-edges have been taken may skip regions,
        // so unless loopBackEdgeTaken=true, we must do an additional check

        // No additional check needed
        if (loopBackEdgeTaken)
          return getLastValueOriginBeforeInput(*loopVar.input, true);

        // Trace again, this time with loopBackEdgeTaken=true
        lastValueOrigin = getLastValueOriginBeforeInput(*loopVar.post, true);
        if (!lastValueOrigin.isKnown())
          return ValueOrigin::createUnknown();

        if (lastValueOrigin.kind == ValueOrigin::Kind::ThetaNodePre
            && lastValueOrigin.node == thetaNode)
        {
          // The theta was determined to not affect the loaded value, so keep tracing.
          // Since we are leaving a theta, we still let loopBackEdgeTaken=true
          return getLastValueOriginBeforeInput(*loopVar.input, true);
        }
      }

      // We ended up with some value origin inside the theta, so return theta output
      // to signal that it needs to be routed out
      JLM_ASSERT(
          lastValueOrigin.kind == ValueOrigin::Kind::Uninitialized
          || lastValueOrigin.node->region() == thetaNode->subregion());
      return ValueOrigin::createThetaNodeOutput(*thetaNode);
    }

    // If we found a loop pre variable in a theta node, trace both inside and outside
    if (auto thetaNode = rvsdg::TryGetRegionParentNode<rvsdg::ThetaNode>(tracedOutput))
    {
      const auto loopVar = thetaNode->MapPreLoopVar(tracedOutput);

      // Trace from the theta input first.
      // When tracing from a theta input, we always set loopBackEdgeTaken=true
      auto * previousActiveTheta = activeBackEdgeTheta;
      const bool previousUsePreInputs = activeAddressUsesPreInputs;
      activeBackEdgeTheta = thetaNode;
      activeAddressUsesPreInputs = true;
      auto inputLastValueOrigin = getLastValueOriginBeforeInput(*loopVar.input, true);
      activeBackEdgeTheta = previousActiveTheta;
      activeAddressUsesPreInputs = previousUsePreInputs;
      if (!inputLastValueOrigin.isKnown())
      {
        if (!canHoistPreLoopLoad(*thetaNode, loopVar))
          return ValueOrigin::createUnknown();

        inputLastValueOrigin = ValueOrigin::createPreLoopLoad(*thetaNode);
        const TraceContextKey inputKey{ loopVar.input, true, thetaNode, true, tracingBackEdgePost };
        const TraceContextKey nodeKey{ thetaNode, true, thetaNode, true, tracingBackEdgePost };
        lastValueOriginBeforeInput.insert_or_assign(inputKey, inputLastValueOrigin);
        lastValueOriginBeforeNode.insert_or_assign(nodeKey, inputLastValueOrigin);
      }

      // Since the loop value may also originte from a back-edge, add the back-edge to the list.
      // Using a list prevents visiting the loop body multiple times during recursion.
      loopVarPostsToTrace.insert(loopVar.post);

      return ValueOrigin::createThetaNodePre(*thetaNode);
    }

    // Tracing reached something that is not handled
    return ValueOrigin::createUnknown();
  }

public:
  rvsdg::SimpleNode & loadNode;
  rvsdg::Output * loadedAddress;
  std::shared_ptr<const rvsdg::Type> loadedType;
  size_t loadedTypeSize;

  // Used for statistics
  AliasQueryResponseCounter storeAAResponses;
  AliasQueryResponseCounter loadAAResponses;

private:
  // Variables used during tracing

  OutputTracer & tracer;
  aa::AliasAnalysis & aliasAnalysis;
  rvsdg::RegionPredicateTracer & regionPredicateTracer;

  struct TraceContextKey
  {
    const void * item;
    bool loopBackEdgeTaken;
    rvsdg::ThetaNode * activeTheta;
    bool usePreLoopInputs;
    bool tracingBackEdgePost;

    bool
    operator==(const TraceContextKey & other) const noexcept
    {
      return item == other.item && loopBackEdgeTaken == other.loopBackEdgeTaken
          && activeTheta == other.activeTheta && usePreLoopInputs == other.usePreLoopInputs
          && tracingBackEdgePost == other.tracingBackEdgePost;
    }
  };

  struct TraceContextKeyHash
  {
    std::size_t
    operator()(const TraceContextKey & key) const noexcept
    {
      return util::CombineHashes(
          std::hash<const void *>()(key.item),
          std::hash<bool>()(key.loopBackEdgeTaken),
          std::hash<rvsdg::ThetaNode *>()(key.activeTheta),
          std::hash<bool>()(key.usePreLoopInputs),
          std::hash<bool>()(key.tracingBackEdgePost));
    }
  };

  TraceContextKey
  makeKey(const void * item, bool loopBackEdgeTaken) const noexcept
  {
    return TraceContextKey{ item,
                            loopBackEdgeTaken,
                            activeBackEdgeTheta,
                            activeAddressUsesPreInputs,
                            tracingBackEdgePost };
  }

  // Routing happens after tracing, so origins recorded while tracing a loop back-edge post must
  // remain visible when the active trace context no longer marks it as such.
  template<typename Map>
  std::optional<ValueOrigin>
  lookupOrigin(const Map & origins, const void * item, bool loopBackEdgeTaken) const
  {
    const auto findExact = [&](const TraceContextKey & key) -> std::optional<ValueOrigin>
    {
      if (const auto it = origins.find(key); it != origins.end())
        return it->second;
      return std::nullopt;
    };

    if (auto result = findExact(makeKey(item, loopBackEdgeTaken)))
      return result;

    if (activeBackEdgeTheta != nullptr)
    {
      const TraceContextKey key{ item, loopBackEdgeTaken, nullptr, false, false };
      if (auto result = findExact(key))
        return result;
    }

    for (const auto & [key, value] : origins)
    {
      if (key.item == item && key.loopBackEdgeTaken == loopBackEdgeTaken
          && key.activeTheta == activeBackEdgeTheta
          && key.usePreLoopInputs == activeAddressUsesPreInputs && value.isKnown())
        return value;
    }

    for (const auto & [key, value] : origins)
    {
      if (key.item == item && key.loopBackEdgeTaken == loopBackEdgeTaken && value.isKnown())
        return value;
    }

    return std::nullopt;
  }

  // Map containing info about each store node relevant to value forwarding.
  std::unordered_map<TraceContextKey, StoreNodeInfo, TraceContextKeyHash> storeNodeInfo;
  // Map containing info about each load node relevant to value forwarding.
  std::unordered_map<TraceContextKey, LoadNodeInfo, TraceContextKeyHash> loadNodeInfo;

  /* The last value origin on the memory state chain before the given input.
   * The boolean in the key is true if any loop back-edges have been taken.
   */
  std::unordered_map<TraceContextKey, ValueOrigin, TraceContextKeyHash> lastValueOriginBeforeInput;

  /* The last value origin before the given node.
   * The boolean in the key is true if any loop back-edges have been taken.
   * @see getLastValueOriginBeforeNode()
   */
  std::unordered_map<TraceContextKey, ValueOrigin, TraceContextKeyHash> lastValueOriginBeforeNode;

  /* The last value origin before the end of the given region.
   * Note that it can be outside the region if no clobber occurs inside the region.
   * The boolean in the key is true if any loop back-edges have been taken.
   * @see getLastValueOriginInRegion()
   */
  std::unordered_map<TraceContextKey, ValueOrigin, TraceContextKeyHash> lastValueOriginInRegion;

  // When tracing reaches a loop var pre argument, tracing does not continue through the post.
  // The loop var post result is instead added to this set, to ensure that tracing happens later.
  // Only loop vars that have yet to be traced are added here.
  util::HashSet<rvsdg::Input *> loopVarPostsToTrace;

  // Memory loop variable inputs used by pre-loop loads materialized before a theta.
  std::unordered_map<rvsdg::ThetaNode *, rvsdg::Input *> preLoopLoadMemoryInputs;
  // Realized pre-loop loads, keyed by the theta they were created for.
  std::unordered_map<rvsdg::ThetaNode *, std::pair<rvsdg::Output *, rvsdg::Output *>> preLoopLoads;

public:
  // Variables used during routing

  // During routing, at most one exit variable need to be created per gamma
  std::unordered_map<rvsdg::GammaNode *, rvsdg::Output *> createdExitVars;
  // During routing, at most one loop variable needs to be created per theta.
  std::unordered_map<rvsdg::ThetaNode *, rvsdg::ThetaNode::LoopVar> createdLoopVars;
  // During routing, loop variable posts are not routed immediately, but added to this queue
  std::queue<rvsdg::Input *> unroutedLoopVarPosts;
};

void
StoreValueForwarding::processLoad(rvsdg::SimpleNode & loadNode)
{
  JLM_ASSERT(is<LoadNonVolatileOperation>(&loadNode));

  if (loadNode.IsDead())
    return;

  if (LoadOperation::numMemoryStates(loadNode) == 0)
  {
    context_->numLoadsWithoutMemoryState++;
    processLoadWithoutMemoryStates(loadNode);
  }
  else
  {
    context_->numLoadsWithMemoryState++;
    processLoadWithMemoryStates(loadNode);
  }
}

void
StoreValueForwarding::processLoadWithMemoryStates(rvsdg::SimpleNode & loadNode)
{
  JLM_ASSERT(is<LoadNonVolatileOperation>(&loadNode));
  JLM_ASSERT(LoadOperation::numMemoryStates(loadNode) != 0);

  context_->statistics.startTracing();
  LoadTracingInfo loadTracingInfo(
      loadNode,
      context_->outputTracer,
      context_->aliasAnalysis,
      context_->regionPredicateTracer);
  const auto shouldForwardValueOrigins = loadTracingInfo.traceAllMemoryStateInputs();
  context_->statistics.stopTracing();

  context_->storeAAResponses.addFromCounter(loadTracingInfo.storeAAResponses);
  context_->loadAAResponses.addFromCounter(loadTracingInfo.loadAAResponses);

  if (shouldForwardValueOrigins)
  {
    context_->statistics.startForwarding();
    forwardValueOrigins(loadTracingInfo);
    context_->statistics.stopForwarding();
  }
}

void
StoreValueForwarding::processLoadWithoutMemoryStates(rvsdg::SimpleNode & loadNode)
{
  JLM_ASSERT(is<LoadNonVolatileOperation>(&loadNode));
  JLM_ASSERT(LoadOperation::numMemoryStates(loadNode) == 0);

  context_->statistics.startTracing();
  const auto tracedDelta = traceLoadWithoutMemoryStates(loadNode);
  context_->statistics.stopTracing();
  if (!tracedDelta.has_value())
  {
    return;
  }

  context_->statistics.startForwarding();
  forwardLoadWithoutMemoryStates(loadNode, tracedDelta.value());
  context_->statistics.stopForwarding();
}

std::optional<StoreValueForwarding::TracedDelta>
StoreValueForwarding::traceLoadWithoutMemoryStates(const rvsdg::SimpleNode & loadNode)
{
  JLM_ASSERT(is<LoadNonVolatileOperation>(&loadNode));
  JLM_ASSERT(LoadOperation::numMemoryStates(loadNode) == 0);

  const auto & loadAddress = *LoadOperation::AddressInput(loadNode).origin();
  const auto [basePointer, gepConstantsOpt] = TracePointerOriginPrecise(loadAddress);
  if (!gepConstantsOpt.has_value())
  {
    return std::nullopt;
  }

  const auto deltaNode = rvsdg::TryGetOwnerNode<rvsdg::DeltaNode>(*basePointer);
  if (!deltaNode)
  {
    return std::nullopt;
  }

  if (!deltaNode->region()->IsRootRegion())
  {
    // FIXME: Let's ignore delta nodes that are not defined in the root region for now.
    return std::nullopt;
  }

  context_->numLoadsTracedToDeltaNode++;
  return std::optional<TracedDelta>({ deltaNode, gepConstantsOpt.value() });
}

namespace
{

struct RegionSlice
{
  // Nodes are ordered according to their depth. Highest depth first.
  std::vector<rvsdg::Node *> nodes;
  util::HashSet<rvsdg::Output *> arguments;
};

}

static RegionSlice
computeRegionSlice(rvsdg::Output & output)
{
  // FIXME: This code works perfectly to visit the nodes of a tree, but does not work if it is a DAG
  // as it would not guarantee that the nodes would be ordered according to their depth.
  std::function<void(rvsdg::Output &, RegionSlice &, util::HashSet<rvsdg::Node *> &)> compute =
      [&compute](
          rvsdg::Output & output,
          RegionSlice & regionSlice,
          util::HashSet<rvsdg::Node *> & visited)
  {
    if (rvsdg::TryGetOwnerRegion(output))
    {
      regionSlice.arguments.insert(&output);
      return;
    }

    auto & node = rvsdg::AssertGetOwnerNode<rvsdg::Node>(output);
    if (visited.Contains(&node))
      return;

    regionSlice.nodes.push_back(&node);
    for (auto & input : node.Inputs())
    {
      compute(*input.origin(), regionSlice, visited);
    }
  };

  RegionSlice regionSlice;
  util::HashSet<rvsdg::Node *> visited;
  compute(output, regionSlice, visited);

  return regionSlice;
}

static void
copyRegionSlice(
    rvsdg::Region & targetRegion,
    const RegionSlice & regionSlice,
    rvsdg::SubstitutionMap & substitutionMap)
{
  for (auto it = regionSlice.nodes.rbegin(); it != regionSlice.nodes.rend(); ++it)
  {
    auto node = *it;
    node->copy(&targetRegion, substitutionMap);
  }
}

static rvsdg::Output &
copyDeltaRegionSlice(rvsdg::Output & output, rvsdg::Region & targetRegion)
{
  auto deltaNode = util::assertedCast<rvsdg::DeltaNode>(output.region()->node());

  auto regionSlice = computeRegionSlice(output);

  rvsdg::SubstitutionMap substitutionMap;
  for (auto oldArgument : regionSlice.arguments.Items())
  {
    auto ctxVar = deltaNode->MapBinderContextVar(*oldArgument);
    auto & newArgument = rvsdg::RouteToRegion(*ctxVar.input->origin(), targetRegion);
    substitutionMap.insert(oldArgument, &newArgument);
  }

  copyRegionSlice(targetRegion, regionSlice, substitutionMap);
  return substitutionMap.lookup(output);
}

static rvsdg::Output &
convertIntegerValueType(
    rvsdg::Output & value,
    const std::shared_ptr<const rvsdg::Type> & targetType)
{
  const auto sourceIntegerType = std::dynamic_pointer_cast<const IntegerType>(value.Type());
  JLM_ASSERT(sourceIntegerType);
  const auto targetIntegerType = std::dynamic_pointer_cast<const IntegerType>(targetType);

  if (!targetIntegerType)
  {
    // The initializer may be read through a different type; the caller will leave the load
    // unchanged when the copied value's type does not match.
    return value;
  }

  if (targetIntegerType->numBits() > sourceIntegerType->numBits())
  {
    // FIXME: Concatenate adjacent initializer elements to forward loads wider than one element.
    return value;
  }

  if (targetIntegerType->numBits() == sourceIntegerType->numBits())
    return value;

  return *TruncOperation::createNode(value, targetIntegerType).output(0);
}

static rvsdg::Output &
copyDeltaElement(
    const uint64_t elementOffsetInBytes,
    rvsdg::Output & output,
    rvsdg::Region & targetRegion,
    const std::shared_ptr<const rvsdg::Type> & loadedType)
{
  if (const auto node = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(output))
  {
    return rvsdg::MatchTypeWithDefault(
        node->GetOperation(),
        [&](const IntegerConstantOperation &) -> rvsdg::Output &
        {
          JLM_ASSERT(elementOffsetInBytes == 0);
          auto & copiedOutput = copyDeltaRegionSlice(output, targetRegion);
          return convertIntegerValueType(copiedOutput, loadedType);
        },
        [&](const ConstantFP &) -> rvsdg::Output &
        {
          JLM_ASSERT(elementOffsetInBytes == 0);
          return copyDeltaRegionSlice(output, targetRegion);
        },
        [&](const ConstantPointerNullOperation &) -> rvsdg::Output &
        {
          JLM_ASSERT(elementOffsetInBytes == 0);
          return copyDeltaRegionSlice(output, targetRegion);
        },
        [&](const FunctionToPointerOperation &) -> rvsdg::Output &
        {
          JLM_ASSERT(elementOffsetInBytes == 0);
          return copyDeltaRegionSlice(output, targetRegion);
        },
        [&](const IntToPtrOperation &) -> rvsdg::Output &
        {
          JLM_ASSERT(elementOffsetInBytes == 0);
          return copyDeltaRegionSlice(output, targetRegion);
        },
        [&](const GetElementPtrOperation &) -> rvsdg::Output &
        {
          JLM_ASSERT(elementOffsetInBytes == 0);
          return copyDeltaRegionSlice(output, targetRegion);
        },
        [&](const ConstantAggregateZeroOperation &) -> rvsdg::Output &
        {
          if (is<PointerType>(loadedType))
          {
            return *ConstantPointerNullOperation::createNode(targetRegion).output(0);
          }

          if (const auto integerType = std::dynamic_pointer_cast<const IntegerType>(loadedType))
          {
            return *IntegerConstantOperation::createNode(targetRegion, integerType->numBits(), 0)
                        .output(0);
          }

          if (const auto floatType = std::dynamic_pointer_cast<const FloatingPointType>(loadedType))
          {
            const auto zero = ConstantFP::getZeroRepresentation(floatType->size());
            return *ConstantFP::createNode(targetRegion, floatType->size(), zero).output(0);
          }

          if (const auto vectorType = std::dynamic_pointer_cast<const FixedVectorType>(loadedType))
          {
            return *ConstantAggregateZeroOperation::createNode(targetRegion, vectorType).output(0);
          }

          throw std::logic_error("Unsupported load type");
        },
        [&](const ConstantArrayOperation & constantArrayOperation) -> rvsdg::Output &
        {
          const auto arrayType = constantArrayOperation.type();
          const auto elementSizeInBytes = GetTypeAllocSize(*arrayType->GetElementType());
          JLM_ASSERT(elementSizeInBytes != 0);

          const auto index = elementOffsetInBytes / elementSizeInBytes;
          JLM_ASSERT(index < arrayType->nelements());
          return copyDeltaElement(
              elementOffsetInBytes - (elementSizeInBytes * index),
              *node->input(index)->origin(),
              targetRegion,
              loadedType);
        },
        [&](const ConstantDataArrayOperation & constantDataArrayOperation) -> rvsdg::Output &
        {
          const auto arrayType = constantDataArrayOperation.type();
          const auto elementSizeInBytes = GetTypeAllocSize(*arrayType->GetElementType());
          JLM_ASSERT(elementSizeInBytes != 0);

          const auto index = elementOffsetInBytes / elementSizeInBytes;
          JLM_ASSERT(index < arrayType->nelements());
          JLM_ASSERT(elementOffsetInBytes % elementSizeInBytes == 0);

          const auto elementType = arrayType->GetElementType();
          if (const auto integerType = std::dynamic_pointer_cast<const IntegerType>(elementType))
          {
            auto & integerConstant =
                *IntegerConstantOperation::createNode(
                     targetRegion,
                     IntegerValueRepresentation(
                         integerType->numBits(),
                         static_cast<int64_t>(constantDataArrayOperation.getIntegerElement(index))))
                     .output(0);
            return convertIntegerValueType(integerConstant, loadedType);
          }

          if (const auto floatType =
                  std::dynamic_pointer_cast<const FloatingPointType>(elementType))
          {
            return *ConstantFP::createNode(
                        targetRegion,
                        floatType->size(),
                        constantDataArrayOperation.getFloatingPointElement(index))
                        .output(0);
          }

          throw std::logic_error("Unsupported ConstantDataArray element type");
        },
        [&](const ConstantStructOperation & constantStruct) -> rvsdg::Output &
        {
          auto & structType = constantStruct.type();

          std::optional<size_t> previousElementIndex;
          for (size_t n = 0; n < structType.numElements(); ++n)
          {
            const auto fieldOffsetInBytes = structType.GetFieldOffset(n);
            const auto fieldSizeInBytes = GetTypeAllocSize(*structType.getElementType(n));
            if (fieldSizeInBytes == 0)
              continue;

            if (fieldOffsetInBytes == elementOffsetInBytes)
            {
              return copyDeltaElement(0, *node->input(n)->origin(), targetRegion, loadedType);
            }

            if (fieldOffsetInBytes > elementOffsetInBytes)
            {
              JLM_ASSERT(previousElementIndex.has_value());
              const auto previousOffset = structType.GetFieldOffset(*previousElementIndex);
              return copyDeltaElement(
                  elementOffsetInBytes - previousOffset,
                  *node->input(*previousElementIndex)->origin(),
                  targetRegion,
                  loadedType);
            }
            previousElementIndex = n;
          }

          JLM_ASSERT(previousElementIndex.has_value());
          const auto fieldOffsetInBytes = structType.GetFieldOffset(*previousElementIndex);
          JLM_ASSERT(fieldOffsetInBytes <= elementOffsetInBytes);
          return copyDeltaElement(
              elementOffsetInBytes - fieldOffsetInBytes,
              *node->input(*previousElementIndex)->origin(),
              targetRegion,
              loadedType);
        },
        [&]() -> rvsdg::Output &
        {
          throw std::logic_error("Unsupported operation: " + node->DebugString());
        });
  }

  if (rvsdg::TryGetRegionParentNode<rvsdg::DeltaNode>(output))
  {
    JLM_ASSERT(elementOffsetInBytes == 0);
    return copyDeltaRegionSlice(output, targetRegion);
  }

  throw std::logic_error("Unsupported output owner");
}

void
StoreValueForwarding::forwardLoadWithoutMemoryStates(
    rvsdg::SimpleNode & loadNode,
    const TracedDelta & tracedDelta)
{
  JLM_ASSERT(is<LoadNonVolatileOperation>(&loadNode));
  JLM_ASSERT(LoadOperation::numMemoryStates(loadNode) == 0);
  const auto loadOperation =
      dynamic_cast<const LoadNonVolatileOperation *>(&loadNode.GetOperation());
  auto & deltaResultOrigin = *tracedDelta.deltaNode->result().origin();

  if (tracedDelta.gepConstants.size() > 1)
  {
    // FIXME:
    return;
  }

  JLM_ASSERT(tracedDelta.gepConstants.size() <= 1);
  const uint64_t offsetInBytes =
      tracedDelta.gepConstants.empty() ? 0 : tracedDelta.gepConstants.front().getOffsetInBytes();
  auto & newOutput = copyDeltaElement(
      offsetInBytes,
      deltaResultOrigin,
      *loadNode.region(),
      loadOperation->GetLoadedType());

  if (*loadOperation->GetLoadedType() != *newOutput.Type())
  {
    // FIXME:
    return;
  }

  LoadOperation::LoadedValueOutput(loadNode).divert_users(&newOutput);
  context_->numForwardedLoadsWithoutMemoryState++;
}

// Performs StoreValueForwarding to the load node represented by the tracingInfo.
void
StoreValueForwarding::forwardValueOrigins(LoadTracingInfo & tracingInfo)
{
  context_->numForwardedLoadsWithMemoryState++;

  auto & loadNode = tracingInfo.loadNode;
  auto & loadedValueOutput = LoadOperation::LoadedValueOutput(loadNode);
  auto & loadRegion = *loadNode.region();

  // Since tracing starts from the load node, we know no loop back-edges have been taken
  const auto lastValueOrigin = tracingInfo.getLastValueOriginBeforeNode(loadNode, false);
  JLM_ASSERT(lastValueOrigin.has_value() && lastValueOrigin->isKnown());
  auto & valueOriginOutput = getValueOriginOutput(*lastValueOrigin, loadRegion, tracingInfo);

  // Fixup all loop variables that were created during the above routing
  connectUnroutedLoopPosts(tracingInfo);

  // Divert users of the load to the routed value origin output
  loadedValueOutput.divert_users(&valueOriginOutput);

  // Make the load node dead by routing all memory state users around it
  for (auto & memoryStateOutput : LoadNonVolatileOperation::MemoryStateOutputs(loadNode))
  {
    auto & memoryStateInput =
        LoadNonVolatileOperation::MapMemoryStateOutputToInput(memoryStateOutput);
    memoryStateOutput.divert_users(memoryStateInput.origin());
  }
}

// Gets an rvsdg output providing the output referenced by the value origin.
rvsdg::Output &
StoreValueForwarding::getValueOriginOutput(
    ValueOrigin valueOrigin,
    rvsdg::Region & targetRegion,
    LoadTracingInfo & tracingInfo)
{
  JLM_ASSERT(valueOrigin.isKnown());

  if (valueOrigin.kind == ValueOrigin::Kind::Uninitialized)
  {
    // When forwarding uninitialized memory, create an undef node
    return *UndefValueOperation::Create(targetRegion, tracingInfo.loadedType);
  }

  if (valueOrigin.kind == ValueOrigin::Kind::PreLoopLoad)
  {
    auto thetaNode = dynamic_cast<rvsdg::ThetaNode *>(valueOrigin.node);
    JLM_ASSERT(thetaNode);
    auto & preLoopValue = tracingInfo.getOrCreatePreLoopLoad(*thetaNode);
    return routeOutputToRegion(preLoopValue, targetRegion);
  }

  if (valueOrigin.kind == ValueOrigin::Kind::StoreNode)
  {
    // For store nodes, the stored value is the origin of the node's value input
    auto & storedValue = *StoreOperation::StoredValueInput(*valueOrigin.node).origin();
    JLM_ASSERT(*storedValue.Type() == *tracingInfo.loadedType);
    return routeOutputToRegion(storedValue, targetRegion);
  }

  if (valueOrigin.kind == ValueOrigin::Kind::LoadNode)
  {
    // For load nodes, the load output is the value origin
    auto & loadedValue = LoadOperation::LoadedValueOutput(*valueOrigin.node);
    JLM_ASSERT(*loadedValue.Type() == *tracingInfo.loadedType);
    return routeOutputToRegion(loadedValue, targetRegion);
  }

  // For gamma nodes, create an exit variable by finding the stored value in each of its regions
  if (valueOrigin.kind == ValueOrigin::Kind::GammaNodeOutput)
  {
    auto gammaNode = dynamic_cast<rvsdg::GammaNode *>(valueOrigin.node);
    JLM_ASSERT(gammaNode);

    // We only need to create at most one exit variable per gamma, so memoize it
    auto [it, inserted] = tracingInfo.createdExitVars.emplace(gammaNode, nullptr);
    if (inserted)
    {
      std::vector<rvsdg::Output *> lastValueOriginPerSubregion;
      for (auto & subregion : gammaNode->Subregions())
      {
        // We only create one gamma exit variable for each load,
        // so if tracing ever reached the gamma after following a back-edge,
        // we can not use value origins traced under the assumption that no back-edges were taken.
        // If the gamma output was never reached after tracing through a back-edge,
        // the getter function will fall back to using value origins traced under the assumption
        // that no back-edges have been followed, which is then a correct assumption.
        auto lastValueOrigin = tracingInfo.getLastValueOriginInRegion(subregion, true);
        JLM_ASSERT(lastValueOrigin.has_value() && lastValueOrigin->isKnown());
        auto & valueOriginOutput = getValueOriginOutput(*lastValueOrigin, subregion, tracingInfo);
        lastValueOriginPerSubregion.push_back(&valueOriginOutput);
      }

      auto exitVar = gammaNode->AddExitVar(lastValueOriginPerSubregion);
      it->second = exitVar.output;
    }
    JLM_ASSERT(it->second);
    JLM_ASSERT(*it->second->Type() == *tracingInfo.loadedType);
    return routeOutputToRegion(*it->second, targetRegion);
  }

  // For theta nodes, create a loop variable
  if (valueOrigin.kind == ValueOrigin::Kind::ThetaNodeOutput
      || valueOrigin.kind == ValueOrigin::Kind::ThetaNodePre)
  {
    auto thetaNode = dynamic_cast<rvsdg::ThetaNode *>(valueOrigin.node);
    JLM_ASSERT(thetaNode);

    // If the loop variable has not yet been created in this theta, create it now
    auto loopVarSlot = tracingInfo.createdLoopVars.find(thetaNode);
    if (loopVarSlot == tracingInfo.createdLoopVars.end())
    {
      rvsdg::Output * initialValue = nullptr;

      // Get the last value origin before the theta.
      // Since we only create one loop variable for each load we forward,
      // use the conservative assumption that back-edges may have been followed.
      // If tracing never left the theta after following a back-edge,
      // the getter function falls back to using the value origin found under the asumption
      // that no back-edges have been followed, which is the a correct assumption.
      auto * previousActiveTheta = tracingInfo.activeBackEdgeTheta;
      const bool previousUsePreInputs = tracingInfo.activeAddressUsesPreInputs;
      tracingInfo.activeBackEdgeTheta = thetaNode;
      tracingInfo.activeAddressUsesPreInputs = true;
      auto lastValueOrigin = tracingInfo.getLastValueOriginBeforeNode(*thetaNode, true);
      tracingInfo.activeBackEdgeTheta = previousActiveTheta;
      tracingInfo.activeAddressUsesPreInputs = previousUsePreInputs;
      if (lastValueOrigin.has_value())
      {
        JLM_ASSERT(lastValueOrigin->isKnown());
        auto & outerRegion = *thetaNode->region();
        initialValue = &getValueOriginOutput(*lastValueOrigin, outerRegion, tracingInfo);
      }
      else
      {
        // Tracing never reached the loop entry, so the value must be defined inside the loop.
        // The created loop variable can therefore take undef as its input.
        initialValue = UndefValueOperation::Create(*thetaNode->region(), tracingInfo.loadedType);
      }

      // Create the loop variable and add it to the map
      JLM_ASSERT(initialValue);
      JLM_ASSERT(*initialValue->Type() == *tracingInfo.loadedType);
      auto loopVar = thetaNode->AddLoopVar(initialValue);
      auto [it, inserted] = tracingInfo.createdLoopVars.emplace(thetaNode, loopVar);
      JLM_ASSERT(inserted);
      loopVarSlot = it;

      // To prevent looping during routing, the created loop variable's post is added to a
      // queue of loop variable posts that are routed properly later.
      tracingInfo.unroutedLoopVarPosts.push(loopVar.post);
    }

    // Return the correct output, depending on the query kind
    switch (valueOrigin.kind)
    {
    case ValueOrigin::Kind::ThetaNodePre:
      return routeOutputToRegion(*loopVarSlot->second.pre, targetRegion);
    case ValueOrigin::Kind::ThetaNodeOutput:
      return routeOutputToRegion(*loopVarSlot->second.output, targetRegion);
    default:
      JLM_UNREACHABLE("Unknown StoreValueOrigin kind");
    }
  }

  JLM_UNREACHABLE("Unknown StoreValueOriginKind");
}

void
StoreValueForwarding::connectUnroutedLoopPosts(LoadTracingInfo & tracingInfo)
{
  // The process of handling all created loop variables may also create more loop variables,
  // so keep going until the queue is empty.
  while (!tracingInfo.unroutedLoopVarPosts.empty())
  {
    auto post = tracingInfo.unroutedLoopVarPosts.front();
    tracingInfo.unroutedLoopVarPosts.pop();

    // We only create one loop variable per theta,
    // so if tracing ever entered the theta after following a back-edge,
    // we conservatively use the value origin found with loopBackEdgeTaken=true.
    // If the theta subregion was never traced after following a back-edge,
    // it falls back to using the value origin found assuming no back-edges have been followed.
    auto * previousActiveTheta = tracingInfo.activeBackEdgeTheta;
    const bool previousUsePreInputs = tracingInfo.activeAddressUsesPreInputs;
    tracingInfo.activeBackEdgeTheta = dynamic_cast<rvsdg::ThetaNode *>(post->region()->node());
    tracingInfo.activeAddressUsesPreInputs = false;
    auto lastValueOrigin = tracingInfo.getLastValueOriginInRegion(*post->region(), true);
    JLM_ASSERT(lastValueOrigin.has_value() && lastValueOrigin->isKnown());
    auto & origin = getValueOriginOutput(*lastValueOrigin, *post->region(), tracingInfo);
    tracingInfo.activeBackEdgeTheta = previousActiveTheta;
    tracingInfo.activeAddressUsesPreInputs = previousUsePreInputs;
    post->divert_to(&origin);
  }
}

rvsdg::Output &
StoreValueForwarding::routeOutputToRegion(rvsdg::Output & output, rvsdg::Region & region)
{
  if (output.region() == &region)
    return output;

  JLM_ASSERT(rvsdg::Region::isAncestor(region, *output.region()));

  if (region.IsRootRegion())
    JLM_UNREACHABLE("root region reached during attempt at routing output into region");

  if (auto gammaNode = dynamic_cast<rvsdg::GammaNode *>(region.node()))
  {
    // Route the output all the way to just outside the gamma first
    auto & outerOutput = routeOutputToRegion(output, *gammaNode->region());

    // If the outer output already has a corresponding EntryVar, return it
    if (auto it = context_->routedOutputs.find({ &outerOutput, &region });
        it != context_->routedOutputs.end())
    {
      // The output in the map key may have been deleted, and had its address re-used, so double
      // check
      auto & branchArgument = *it->second;
      if (gammaNode->mapBranchArgumentToInput(branchArgument).origin() == &outerOutput)
      {
        JLM_ASSERT(*branchArgument.Type() == *output.Type());
        return branchArgument;
      }
    }

    // Create an EntryVar for the output, add all branch arguments to the cache
    auto entryVar = gammaNode->AddEntryVar(&outerOutput);
    for (auto branchArgument : entryVar.branchArgument)
    {
      context_->routedOutputs[{ &outerOutput, branchArgument->region() }] = branchArgument;
    }

    return *entryVar.branchArgument[region.index()];
  }

  if (auto thetaNode = dynamic_cast<rvsdg::ThetaNode *>(region.node()))
  {
    // Route the output all the way to just outside the theta first
    auto & outerOutput = routeOutputToRegion(output, *thetaNode->region());

    // If the outer output already has a corresponding invariant loop variable, return it
    if (auto it = context_->routedOutputs.find({ &outerOutput, &region });
        it != context_->routedOutputs.end())
    {
      // The output in the map key may have been deleted, and had its address re-used, so double
      // check
      auto & loopVarPre = *it->second;
      if (thetaNode->MapPreLoopVar(loopVarPre).input->origin() == &outerOutput)
      {
        JLM_ASSERT(*loopVarPre.Type() == *output.Type());
        return loopVarPre;
      }
    }

    // Create an invariant LoopVar for the output and add it to the cache
    auto loopVar = thetaNode->AddLoopVar(&outerOutput);
    context_->routedOutputs[{ &outerOutput, &region }] = loopVar.pre;
    return *loopVar.pre;
  }

  JLM_UNREACHABLE("routeOutputToRegion reached unhandled structural node");
}

static std::unique_ptr<aa::AliasAnalysis>
createAliasAnalysis(rvsdg::RvsdgModule & module, util::StatisticsCollector & statisticsCollector)
{
  auto localAA = std::make_unique<aa::LocalAliasAnalysis>();

  if (USE_TRIVIAL_LOCALAA)
  {
    // Setting the trace collection size to 1 limits the analysis to only the most trivial tracing
    localAA->setMaxTraceCollectionSize(1);
  }

  if (!ENABLE_PTGAA)
    return localAA;

  aa::Andersen andersen;
  auto ptg = andersen.Analyze(module, statisticsCollector);
  auto ptgAA = std::make_unique<aa::PointsToGraphAliasAnalysis>(std::move(ptg));

  return std::make_unique<aa::ChainedAliasAnalysis>(std::move(localAA), std::move(ptgAA));
}

void
StoreValueForwarding::Run(
    rvsdg::RvsdgModule & module,
    util::StatisticsCollector & statisticsCollector)
{
  auto aliasAnalysis = createAliasAnalysis(module, statisticsCollector);
  aa::AliasAnalysisCache aliasAnalysisCache(std::move(aliasAnalysis));

  auto statistics = Statistics::Create(module.SourceFilePath().value());

  context_ = std::make_unique<Context>(aliasAnalysisCache, *statistics);

  statistics->StartStatistics();

  auto & rvsdg = module.Rvsdg();
  while (true)
  {
    const auto forwardedLoads =
        context_->numForwardedLoadsWithMemoryState + context_->numForwardedLoadsWithoutMemoryState;
    traverseInterProceduralRegion(rvsdg.GetRootRegion());
    const auto newForwardedLoads =
        context_->numForwardedLoadsWithMemoryState + context_->numForwardedLoadsWithoutMemoryState;
    if (newForwardedLoads == forwardedLoads)
      break;
  }

  statistics->StopStatistics(
      context_->numLoadsWithMemoryState,
      context_->numLoadsWithoutMemoryState,
      context_->numLoadsTracedToDeltaNode,
      context_->numForwardedLoadsWithMemoryState,
      context_->numForwardedLoadsWithoutMemoryState,
      context_->storeAAResponses,
      context_->loadAAResponses,
      aliasAnalysisCache.getNumCacheHits());
  statisticsCollector.CollectDemandedStatistics(std::move(statistics));

  // Discard internal state to free up memory after we are done
  context_.reset();

  // Remove load nodes (and potentially stores, allocas) that were made dead by this pass
  rvsdg.GetRootRegion().prune(true);
}
}
