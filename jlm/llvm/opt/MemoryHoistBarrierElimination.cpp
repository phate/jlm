/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/IOBarrier.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/Load.hpp>
#include <jlm/llvm/ir/operators/Store.hpp>
#include <jlm/llvm/opt/MemoryHoistBarrierElimination.hpp>
#include <jlm/rvsdg/delta.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/MatchType.hpp>
#include <jlm/rvsdg/Phi.hpp>
#include <jlm/rvsdg/RvsdgModule.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/traverser.hpp>

namespace jlm::llvm
{

class MemoryHoistBarrierElimination::Statistics final : public util::Statistics
{
  const char * NormalizationTimerLabel_ = "NormalizationTime";
  const char * MarkTimerLabel_ = "MarkTime";
  const char * PropagateTimerLabel_ = "PropagateTime";
  const char * EncodeTimerLabel_ = "EncodeTime";
  const char * SweepTimerLabel_ = "SweepTime";

public:
  ~Statistics() override = default;

  explicit Statistics(const util::FilePath & sourceFile)
      : util::Statistics(Id::MemoryHoistBarrierElimination, sourceFile)
  {}

  void
  startNormalizationStatistics() noexcept
  {
    AddTimer(NormalizationTimerLabel_).start();
  }

  void
  stopNormalizationStatistics() noexcept
  {
    GetTimer(NormalizationTimerLabel_).stop();
  }

  void
  startMarkStatistics() noexcept
  {
    AddTimer(MarkTimerLabel_).start();
  }

  void
  stopMarkStatistics() noexcept
  {
    GetTimer(MarkTimerLabel_).stop();
  }

  void
  startPropagateStatistics() noexcept
  {
    AddTimer(PropagateTimerLabel_).start();
  }

  void
  stopPropagateStatistics() noexcept
  {
    GetTimer(PropagateTimerLabel_).stop();
  }

  void
  startEncodeStatistics() noexcept
  {
    AddTimer(EncodeTimerLabel_).start();
  }

  void
  stopEncodeStatistics() noexcept
  {
    GetTimer(EncodeTimerLabel_).stop();
  }

  void
  startSweepStatistics() noexcept
  {
    AddTimer(SweepTimerLabel_).start();
  }

  void
  stopSweepStatistics() noexcept
  {
    GetTimer(SweepTimerLabel_).stop();
  }

  static std::unique_ptr<Statistics>
  create(const util::FilePath & sourceFile)
  {
    return std::make_unique<Statistics>(sourceFile);
  }
};

class MemoryHoistBarrierElimination::Context
{
public:
  /**
   * Mark \p output as definitively dereferenceable up to at least \p sizeInBytes.
   * The marked byte size is permanent, and can only ever be increased.
   * @see setDerivedDereferenceableSize() for derived derferencable sizes, which can be speculative
   */
  void
  markDereferenceable(const rvsdg::Output & output, const size_t sizeInBytes)
  {
    auto & marked = markedDereferencable_[&output];
    marked = std::max(marked, sizeInBytes);
  }

  /**
   * Used during the marking phase.
   * @return the byte size the given output has been marked as dereferencable,
   * or 0 if it has not been marked.
   */
  size_t
  getMarkedDereferenceableSize(const rvsdg::Output & output)
  {
    auto it = markedDereferencable_.find(&output);
    if (it != markedDereferencable_.end())
      return it->second;
    return 0;
  }

  /**
   * Used during the propagation phase.
   * Sets a derived estimate for the dereferencable \p sizeInBytes for the given \p output.
   * Subsequent estimates can only make the derived dereferencable size smaller.
   * If the \p output has been marked as definitively dereferencable up to a certain size,
   * the derived size can never become smaller than that.
   *
   * @return true if the derived dereferencable size changed in this operation.
   * Always returns true the first time a derived size is set, even if it is 0.
   */
  bool
  setDerivedDereferenceableSize(const rvsdg::Output & output, size_t sizeInBytes)
  {
    auto [it, inserted] = derivedDereferencable_.insert({ &output, 0 });

    // Ensure the estimated dereferencable size never grows
    if (!inserted && sizeInBytes >= it->second)
      return false;

    // Ensure the derived size is no smaller than the marked size
    auto markedSize = markedDereferencable_.find(&output);
    if (markedSize != markedDereferencable_.end())
    {
      sizeInBytes = std::max(markedSize->second, sizeInBytes);

      // Check again if the sizeInBytes is larger than the existing estimate
      if (!inserted && sizeInBytes >= it->second)
        return false;
    }

    it->second = sizeInBytes;
    return true;
  }

  /**
   * Used during the propagation phase.
   * Get the derived dereferencable size for the given \p output.
   * If no derived dereferenable size has been set, the marked size is used, or 0.
   * @param output the pointer value in question
   * @return the size in bytes that the output is believed to be dereferencable
   */
  [[nodiscard]] size_t
  getDerivedDereferenceableSize(const rvsdg::Output & output)
  {
    auto [it, inserted] = derivedDereferencable_.insert({ &output, 0 });
    if (inserted)
    {
      // Fall back to using the marked derferencable size, if any
      it->second = getMarkedDereferenceableSize(output);
    }
    return it->second;
  }

  static std::unique_ptr<Context>
  create()
  {
    return std::make_unique<Context>();
  }

private:
  // Assigned during the marking phase, for pointers provably dereferencable up to a given size,
  // within the output's region and its subregions.
  // If the dereferencable size of an output is updated, it only grows.
  std::unordered_map<const rvsdg::Output *, size_t> markedDereferencable_{};

  // Assigned during the propagation phase.
  // If a pointer is already marked as dereferencable, the marked size becomes
  // a lower bound for the derived dereferencable size.
  // Once a derferencable size has been derived for a pointer, it can only shrink.
  // This allows the dereferencable size to be speculatively over-estimated in loops,
  // as long as the loop body gets re-propagated later with corrected sizes.
  std::unordered_map<const rvsdg::Output *, size_t> derivedDereferencable_{};
};

MemoryHoistBarrierElimination::~MemoryHoistBarrierElimination() = default;

MemoryHoistBarrierElimination::MemoryHoistBarrierElimination()
    : Transformation("MemoryHoistBarrierElimination")
{}

void
MemoryHoistBarrierElimination::Run(
    rvsdg::RvsdgModule & module,
    util::StatisticsCollector & statisticsCollector)
{
  auto & rvsdg = module.Rvsdg();

  context_ = Context::create();
  auto statistics = Statistics::create(module.SourceFilePath().value());

  statistics->startNormalizationStatistics();
  normalizeMemoryHoistBarriers(rvsdg.GetRootRegion());
  statistics->stopNormalizationStatistics();

  statistics->startMarkStatistics();
  markOutputs(rvsdg.GetRootRegion());
  statistics->stopMarkStatistics();

  statistics->startPropagateStatistics();
  propagateSize(rvsdg);
  statistics->stopPropagateStatistics();

  statistics->startEncodeStatistics();
  encodeSize(rvsdg);
  statistics->stopEncodeStatistics();

  statistics->startSweepStatistics();
  sweepRegion(rvsdg.GetRootRegion());
  statistics->stopSweepStatistics();

  statisticsCollector.CollectDemandedStatistics(std::move(statistics));

  // Discard internal state to free up memory after we are done
  context_.reset();
}

static std::vector<rvsdg::SimpleNode *>
collectMemoryHoistBarrierNodes(rvsdg::Output & output)
{
  std::vector<rvsdg::SimpleNode *> hoistBarrierNodes;
  for (auto & user : output.Users())
  {
    if (auto [node, hoistBarrierOp] =
            rvsdg::TryGetSimpleNodeAndOptionalOp<MemoryHoistBarrierOperation>(user);
        hoistBarrierOp)
    {
      hoistBarrierNodes.push_back(node);
    }
  }

  return hoistBarrierNodes;
}

static std::optional<rvsdg::SimpleNode *>
selectMemoryHoistBarrierNode(
    const std::vector<rvsdg::SimpleNode *> & hoistBarrierNodes,
    const std::variant<rvsdg::Node *, rvsdg::Region *> ioStateOwner)
{
  for (auto node : hoistBarrierNodes)
  {
    if (MemoryHoistBarrierOperation::getIOStateInput(*node).origin()->GetOwner() == ioStateOwner)
      return node;
  }

  return std::nullopt;
}

static void
divertUsersToMemoryHoistBarrierNode(
    rvsdg::Output & output,
    rvsdg::SimpleNode & memoryHoistBarrierNode)
{
  JLM_ASSERT(is<MemoryHoistBarrierOperation>(&memoryHoistBarrierNode));

  output.divertUsersWhere(
      *memoryHoistBarrierNode.output(0),
      [&memoryHoistBarrierNode](const rvsdg::Input & user)
      {
        return &MemoryHoistBarrierOperation::getAddressInput(memoryHoistBarrierNode) != &user;
      });
}

static std::optional<rvsdg::GammaNode::EntryVar>
getIOStateEntryVar(const rvsdg::GammaNode & gammaNode)
{
  for (auto & entryVar : gammaNode.GetEntryVars())
  {
    if (rvsdg::is<IOStateType>(entryVar.input->Type()))
      return entryVar;
  }

  return std::nullopt;
}

void
MemoryHoistBarrierElimination::normalizeMemoryHoistBarriers(rvsdg::Region & region)
{
  for (auto & node : region.Nodes())
  {
    rvsdg::MatchTypeWithDefault(
        node,
        [](rvsdg::StructuralNode & structuralNode)
        {
          for (auto & subregion : structuralNode.Subregions())
          {
            // Handle innermost regions first
            normalizeMemoryHoistBarriers(subregion);

            // Normalize subregion arguments
            for (auto & argument : subregion.Arguments())
            {
              if (is<PointerType>(argument->Type()))
              {
                auto ioBarrierNodes = collectMemoryHoistBarrierNodes(*argument);
                if (auto ioBarrierNode = selectMemoryHoistBarrierNode(ioBarrierNodes, &subregion))
                  divertUsersToMemoryHoistBarrierNode(*argument, **ioBarrierNode);
              }
            }
          }

          // Normalize node outputs
          for (auto & output : structuralNode.Outputs())
          {
            if (is<PointerType>(output.Type()))
            {
              auto ioBarrierNodes = collectMemoryHoistBarrierNodes(output);
              if (auto ioBarrierNode =
                      selectMemoryHoistBarrierNode(ioBarrierNodes, &structuralNode))
                divertUsersToMemoryHoistBarrierNode(output, **ioBarrierNode);
            }
          }
        },
        [](rvsdg::SimpleNode & simpleNode)
        {
          rvsdg::MatchType(
              simpleNode.GetOperation(),
              [&simpleNode](const LoadNonVolatileOperation &)
              {
                auto & loadedValue = LoadOperation::LoadedValueOutput(simpleNode);
                if (is<PointerType>(loadedValue.Type()))
                {
                  auto ioBarrierNodes = collectMemoryHoistBarrierNodes(loadedValue);
                  if (auto ioBarrierNode =
                          selectMemoryHoistBarrierNode(ioBarrierNodes, simpleNode.region()))
                    divertUsersToMemoryHoistBarrierNode(loadedValue, **ioBarrierNode);
                }
              });
        },
        []()
        {
          throw std::logic_error("Unexpected node type");
        });
  }
}

size_t
MemoryHoistBarrierElimination::getMarkedDereferenceableSize(
    const rvsdg::GammaNode::EntryVar & entryVar) const
{
  // We only care about pointer entry variables
  if (!rvsdg::is<PointerType>(entryVar.input->Type()))
    return 0;

  size_t size = std::numeric_limits<std::size_t>::max();
  for (const auto * argument : entryVar.branchArgument)
  {
    if (const size_t numUsers = argument->nusers(); numUsers == 0)
    {
      // If we have no users, nothing can be marked
      return 0;
    }

    if (auto argumentSize = context_->getMarkedDereferenceableSize(*argument); argumentSize > 0)
    {
      // The user is marked. Let's take the minimum marked size between this argument and all
      // other arguments.
      size = std::min(size, argumentSize);
    }
    else
    {
      // Let's see whether we can find an appropriate MemoryHoistBarrierOperation node
      const rvsdg::SimpleNode * hoistBarrierNode = nullptr;
      for (auto & user : argument->Users())
      {
        auto [simpleNode, hoistBarrierOp] =
            rvsdg::TryGetSimpleNodeAndOptionalOp<MemoryHoistBarrierOperation>(user);
        if (hoistBarrierOp)
        {
          // We do have a MemoryHoistBarrierOperation node
          auto & ioStateOperand =
              *MemoryHoistBarrierOperation::getIOStateInput(*simpleNode).origin();
          if (rvsdg::TryGetOwnerRegion(ioStateOperand) == argument->region())
          {
            // We only want a MemoryHoistBarrierOperation node whose IO state is connected to the
            // argument of the gamma subregion. This ensures that there is no other non-returning
            // node, such as a call to abort() etc., that would prohibit the connected memory
            // operation to be executed.
            hoistBarrierNode = simpleNode;
            break;
          }
        }
      }
      if (!hoistBarrierNode)
      {
        // We do not find an appropriate MemoryHoistBarrierOperation node. Nothing can be marked.
        return 0;
      }

      argumentSize = context_->getMarkedDereferenceableSize(
          MemoryHoistBarrierOperation::getAddressOutput(*hoistBarrierNode));
      if (argumentSize == 0)
      {
        // The user of the MemoryHoistBarrierOperation node is not marked either. We are done for
        // good.
        return 0;
      }

      // The user is marked. Let's take the minimum marked size between this argument and all
      // other arguments.
      size = std::min(size, argumentSize);
    }
  }

  return size;
}

void
MemoryHoistBarrierElimination::markOutputs(rvsdg::Region & region)
{
  for (auto & node : region.Nodes())
  {
    rvsdg::MatchTypeWithDefault(
        node,
        [this](rvsdg::PhiNode & phiNode)
        {
          markOutputs(*phiNode.subregion());
        },
        [this](rvsdg::LambdaNode & lambdaNode)
        {
          // Mark lambda arguments
          for (const auto argument : lambdaNode.GetFunctionArguments())
          {
            if (rvsdg::is<PointerType>(argument->Type()))
            {
              context_->markDereferenceable(*argument, 0);
            }
          }

          // Mark lambda context variables
          for (const auto [_, inner] : lambdaNode.GetContextVars())
          {
            if (rvsdg::is<PointerType>(inner->Type()))
            {
              // FIXME: We can do better here
              context_->markDereferenceable(*inner, 0);
            }
          }

          markOutputs(*lambdaNode.subregion());
        },
        [](rvsdg::DeltaNode &)
        {
          // Nothing needs to be done
        },
        [this](rvsdg::ThetaNode & thetaNode)
        {
          markOutputs(*thetaNode.subregion());
        },
        [this](rvsdg::GammaNode & gammaNode)
        {
          // Handle innermost regions first
          for (auto & subregion : gammaNode.Subregions())
          {
            markOutputs(subregion);
          }

          if (auto ioStateEntryVar = getIOStateEntryVar(gammaNode))
          {
            for (auto & entryVar : gammaNode.GetEntryVars())
            {
              if (const auto size = getMarkedDereferenceableSize(entryVar); size > 0)
              {
                // All gamma node arguments of this entry variable are marked. This means that
                // on every path through this gamma node, the pointer variable is at least
                // dereferenced by the returned size. Consequently, we can create a
                // MemoryHoistBarrierOperation node for this entry variable out here and mark it.
                auto & mhbNode = MemoryHoistBarrierOperation::createNode(
                    *entryVar.input->origin(),
                    *ioStateEntryVar->input->origin(),
                    0);
                auto & mhbAddressOutput = MemoryHoistBarrierOperation::getAddressOutput(mhbNode);
                entryVar.input->divert_to(&mhbAddressOutput);
                context_->markDereferenceable(mhbAddressOutput, size);
              }
            }
          }
        },
        [this](rvsdg::SimpleNode & simpleNode)
        {
          rvsdg::MatchType(
              simpleNode.GetOperation(),
              [this, &simpleNode](const LoadNonVolatileOperation & loadOperation)
              {
                const auto & addressOperand = *LoadOperation::AddressInput(simpleNode).origin();
                const auto sizeInBytes = GetTypeStoreSize(*loadOperation.GetLoadedType());
                context_->markDereferenceable(addressOperand, sizeInBytes);
              },
              [this, &simpleNode](const StoreNonVolatileOperation & storeOperation)
              {
                const auto & addressOperand = *StoreOperation::AddressInput(simpleNode).origin();
                const auto sizeInBytes = GetTypeStoreSize(storeOperation.GetStoredType());
                context_->markDereferenceable(addressOperand, sizeInBytes);
              });
        },
        []()
        {
          throw std::logic_error("Unhandled node type");
        });
  }
}

void
MemoryHoistBarrierElimination::propagateSize(rvsdg::Graph & graph)
{
  std::function<void(rvsdg::Region &)> propagate = [&](rvsdg::Region & region)
  {
    for (auto node : rvsdg::TopDownTraverser(&region))
    {
      rvsdg::MatchTypeWithDefault(
          *node,
          [&](rvsdg::PhiNode & phiNode)
          {
            propagate(*phiNode.subregion());
          },
          [&](rvsdg::LambdaNode & lambdaNode)
          {
            propagate(*lambdaNode.subregion());
          },
          [&](rvsdg::GammaNode & gammaNode)
          {
            bool anyChanges = false;

            for (auto & [input, arguments] : gammaNode.GetEntryVars())
            {
              if (!is<PointerType>(input->Type()))
                continue;

              auto size = context_->getDerivedDereferenceableSize(*input->origin());
              for (const auto & argument : arguments)
              {
                anyChanges |= context_->setDerivedDereferenceableSize(*argument, size);
              }
            }

            if (!anyChanges)
              return;

            for (auto & subregion : gammaNode.Subregions())
              propagate(subregion);

            for (auto & [results, output] : gammaNode.GetExitVars())
            {
              if (!is<PointerType>(output->Type()))
                continue;

              size_t sizeInBytes = std::numeric_limits<std::size_t>::max();
              for (const auto & result : results)
              {
                sizeInBytes = std::min(
                    sizeInBytes,
                    context_->getDerivedDereferenceableSize(*result->origin()));
                if (sizeInBytes == 0)
                  break;
              }
              context_->setDerivedDereferenceableSize(*output, sizeInBytes);
            }
          },
          [&](rvsdg::ThetaNode & thetaNode)
          {
            // FIXME: This fix-point algorithm could be improved in terms of performance.

            bool anyChanges = false;

            // Mark loop variables in subregion
            for (const auto & loopVar : thetaNode.GetLoopVars())
            {
              if (!is<PointerType>(loopVar.input->Type()))
                continue;

              auto inSize = context_->getDerivedDereferenceableSize(*loopVar.input->origin());
              anyChanges |= context_->setDerivedDereferenceableSize(*loopVar.pre, inSize);
            }

            while (anyChanges)
            {
              propagate(*thetaNode.subregion());
              anyChanges = false;

              // Use the derived derferencable sizes of the loop variable posts to update
              // the estimated derived derferenable sizes of the loop variable pres
              for (const auto & loopVar : thetaNode.GetLoopVars())
              {
                if (!is<PointerType>(loopVar.post->Type()))
                  continue;

                auto postSize = context_->getDerivedDereferenceableSize(*loopVar.post->origin());
                anyChanges |= context_->setDerivedDereferenceableSize(*loopVar.pre, postSize);
              }
            }

            // Loop outputs should get the same dereferencable size as the post origins
            for (const auto & loopVar : thetaNode.GetLoopVars())
            {
              if (!is<PointerType>(loopVar.output->Type()))
                continue;

              auto postSize = context_->getDerivedDereferenceableSize(*loopVar.post->origin());
              context_->setDerivedDereferenceableSize(*loopVar.output, postSize);
            }
          },
          [&](rvsdg::DeltaNode &)
          {
            // Nothing needs to be done
          },
          [&](rvsdg::SimpleNode & simpleNode)
          {
            rvsdg::MatchType(
                simpleNode.GetOperation(),
                [this, &simpleNode](const MemoryHoistBarrierOperation &)
                {
                  const auto & barredInput =
                      MemoryHoistBarrierOperation::getAddressInput(simpleNode);
                  if (!is<PointerType>(barredInput.Type()))
                    return;

                  const auto size = context_->getDerivedDereferenceableSize(*barredInput.origin());
                  context_->setDerivedDereferenceableSize(*simpleNode.output(0), size);
                });
          },
          []()
          {
            throw std::logic_error(
                "Unhandled node type encountered during dereferenceable propagation.");
          });
    }
  };

  propagate(graph.GetRootRegion());
}

void
MemoryHoistBarrierElimination::encodeSize(rvsdg::Graph & graph)
{
  std::function<void(rvsdg::Region &)> encode = [&](rvsdg::Region & region)
  {
    for (auto node : rvsdg::TopDownTraverser(&region))
    {
      rvsdg::MatchTypeWithDefault(
          *node,
          [&](rvsdg::PhiNode & phiNode)
          {
            encode(*phiNode.subregion());
          },
          [&](rvsdg::LambdaNode & lambdaNode)
          {
            encode(*lambdaNode.subregion());
          },
          [&](rvsdg::GammaNode & gammaNode)
          {
            for (auto & subregion : gammaNode.Subregions())
              encode(subregion);
          },
          [&](rvsdg::ThetaNode & thetaNode)
          {
            encode(*thetaNode.subregion());
          },
          [&](rvsdg::DeltaNode &)
          {
            // Nothing needs to be done
          },
          [&](rvsdg::SimpleNode & simpleNode)
          {
            rvsdg::MatchType(
                simpleNode.GetOperation(),
                [this, &simpleNode](const MemoryHoistBarrierOperation & memoryHoistBarrier)
                {
                  auto & addressOperand =
                      *MemoryHoistBarrierOperation::getAddressInput(simpleNode).origin();
                  const auto mhbSize = memoryHoistBarrier.getDereferenceableSize();

                  if (const auto size = context_->getDerivedDereferenceableSize(addressOperand);
                      size != mhbSize)
                  {
                    auto & ioStateOperand =
                        *MemoryHoistBarrierOperation::getIOStateInput(simpleNode).origin();
                    auto & mhbNode = MemoryHoistBarrierOperation::createNode(
                        addressOperand,
                        ioStateOperand,
                        // Ensure that we do not lose information. Always take the max value.
                        std::max(size, mhbSize));
                    MemoryHoistBarrierOperation::getAddressOutput(simpleNode)
                        .divert_users(&MemoryHoistBarrierOperation::getAddressOutput(mhbNode));
                  }
                });
          },
          []()
          {
            throw std::logic_error("Unhandled node type encountered during encoding.");
          });
    }

    region.prune(false);
  };

  encode(graph.GetRootRegion());
}

void
MemoryHoistBarrierElimination::sweepRegion(rvsdg::Region & region)
{
  for (auto & node : region.Nodes())
  {
    rvsdg::MatchTypeWithDefault(
        node,
        [this](const rvsdg::PhiNode & phiNode)
        {
          sweepRegion(*phiNode.subregion());
        },
        [this](const rvsdg::LambdaNode & lambdaNode)
        {
          sweepRegion(*lambdaNode.subregion());
        },
        [](const rvsdg::DeltaNode &)
        {
          // Nothing needs to be done
        },
        [this](rvsdg::GammaNode & gammaNode)
        {
          for (auto & subregion : gammaNode.Subregions())
          {
            sweepRegion(subregion);
          }
        },
        [this](const rvsdg::ThetaNode & thetaNode)
        {
          sweepRegion(*thetaNode.subregion());
        },
        [this](const rvsdg::SimpleNode & simpleNode)
        {
          if (const auto loadOperation =
                  dynamic_cast<const LoadNonVolatileOperation *>(&simpleNode.GetOperation()))
          {
            auto & loadAddress = LoadOperation::AddressInput(simpleNode);
            auto [hoistBarrierNode, hoistBarrierOp] =
                rvsdg::TryGetSimpleNodeAndOptionalOp<MemoryHoistBarrierOperation>(
                    *loadAddress.origin());
            if (!hoistBarrierOp)
              return;

            auto & barredAddressInput =
                MemoryHoistBarrierOperation::getAddressInput(*hoistBarrierNode);
            const auto barredAddressSize =
                context_->getDerivedDereferenceableSize(*barredAddressInput.origin());
            if (barredAddressSize == 0)
              return;

            if (const auto storeSize = GetTypeStoreSize(*loadOperation->GetLoadedType());
                barredAddressSize < storeSize)
              return;

            loadAddress.divert_to(barredAddressInput.origin());
          }
        },
        []()
        {
          throw std::logic_error("Unsupported node type");
        });
  }

  region.prune(false);
}
}
