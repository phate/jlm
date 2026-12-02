/*
 * Copyright 2010 2011 2012 2013 2014 Helge Bahmann <hcb@chaoticmind.net>
 * Copyright 2013 2014 2015 2016 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <algorithm>

#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/substitution.hpp>
#include <jlm/rvsdg/UnitType.hpp>

namespace jlm::rvsdg
{

GammaOperation::~GammaOperation() noexcept
{}

std::string
GammaOperation::debug_string() const
{
  return "GAMMA";
}

std::unique_ptr<Operation>
GammaOperation::copy() const
{
  return std::make_unique<GammaOperation>(*this);
}

bool
GammaOperation::operator==(const Operation & other) const noexcept
{
  auto op = dynamic_cast<const GammaOperation *>(&other);
  return op && op->numAlternatives_ == numAlternatives_;
}

std::shared_ptr<const Type>
GammaOperation::GetMatchContentType(std::size_t alternative) const
{
  return alternative < MatchContentTypes_.size() ? MatchContentTypes_[alternative]
                                                 : UnitType::Create();
}

GammaNode::~GammaNode() noexcept = default;

GammaNode::GammaNode(rvsdg::Output & predicate, std::unique_ptr<GammaOperation> op)
    : StructuralNode(predicate.region(), op->nalternatives()),
      Operation_(std::move(op))
{
  addInput(
      std::make_unique<StructuralInput>(
          this,
          &predicate,
          ControlType::Create(Operation_->nalternatives())),
      false);
  for (std::size_t n = 0; n < Operation_->nalternatives(); ++n)
  {
    RegionArgument::Create(*subregion(n), nullptr, Operation_->GetMatchContentType(n));
  }
}

GammaNode::GammaNode(
    rvsdg::Output & predicate,
    size_t nalternatives,
    std::vector<std::shared_ptr<const Type>> match_content_types)
    : GammaNode(
          predicate,
          std::make_unique<GammaOperation>(nalternatives, std::move(match_content_types)))
{}

[[nodiscard]] const GammaOperation &
GammaNode::GetOperation() const noexcept
{
  return *Operation_;
}

GammaNode::EntryVar
GammaNode::AddEntryVar(rvsdg::Output * origin)
{
  auto gammaInput = new StructuralInput(this, origin, origin->Type());
  addInput(std::unique_ptr<StructuralInput>(gammaInput), true);

  EntryVar ev;
  ev.input = gammaInput;

  for (size_t n = 0; n < nsubregions(); n++)
  {
    ev.branchArgument.push_back(
        &RegionArgument::Create(*subregion(n), gammaInput, gammaInput->Type()));
  }

  return ev;
}

GammaNode::EntryVar
GammaNode::GetEntryVar(std::size_t index) const
{
  JLM_ASSERT(index <= ninputs() - 1);
  EntryVar ev;
  ev.input = input(index + 1);
  ev.branchArgument.resize(nsubregions());
  for (size_t n = 0; n < nsubregions(); ++n)
  {
    ev.branchArgument[n] = subregion(n)->argument(index + 1);
  }
  return ev;
}

GammaNode::MatchVar
GammaNode::GetMatchVar() const
{
  MatchVar mv;
  mv.input = input(0);
  mv.matchContent.resize(nsubregions());
  for (size_t n = 0; n < nsubregions(); ++n)
  {
    mv.matchContent[n] = subregion(n)->argument(0);
  }
  return mv;
}

std::vector<GammaNode::EntryVar>
GammaNode::GetEntryVars() const
{
  std::vector<GammaNode::EntryVar> vars(ninputs() - 1);
  for (size_t n = 0; n < vars.size(); ++n)
  {
    vars[n] = GetEntryVar(n);
  }
  return vars;
}

std::variant<GammaNode::MatchVar, GammaNode::EntryVar>
GammaNode::MapInput(const rvsdg::Input & input) const
{
  JLM_ASSERT(rvsdg::TryGetOwnerNode<GammaNode>(input) == this);
  if (input.index() == 0)
  {
    return GetMatchVar();
  }
  else
  {
    return GetEntryVar(input.index() - 1);
  }
}

std::variant<GammaNode::MatchVar, GammaNode::EntryVar>
GammaNode::MapBranchArgument(const rvsdg::Output & output) const
{
  JLM_ASSERT(rvsdg::TryGetRegionParentNode<GammaNode>(output) == this);
  if (output.index() == 0)
  {
    return GetMatchVar();
  }
  else
  {
    return GetEntryVar(output.index() - 1);
  }
}

const rvsdg::Input &
GammaNode::mapBranchArgumentToInput(const rvsdg::Output & output) const
{
  JLM_ASSERT(rvsdg::TryGetRegionParentNode<GammaNode>(output) == this);
  auto & in = *input(output.index());
  JLM_ASSERT(*in.Type() == *output.Type());
  return in;
}

Input &
GammaNode::mapBranchArgumentToInput(Output & output) const
{
  JLM_ASSERT(rvsdg::TryGetRegionParentNode<GammaNode>(output) == this);
  auto & in = *input(output.index());
  JLM_ASSERT(*in.Type() == *output.Type());
  return in;
}

GammaNode::ExitVar
GammaNode::AddExitVar(const std::vector<jlm::rvsdg::Output *> & values)
{
  if (values.size() != nsubregions())
    throw util::Error("Incorrect number of values.");

  const auto & type = values[0]->Type();
  auto output = addOutput(std::make_unique<StructuralOutput>(this, type));

  std::vector<rvsdg::Input *> branchResults;
  for (size_t n = 0; n < nsubregions(); n++)
  {
    branchResults.push_back(
        &rvsdg::RegionResult::Create(*subregion(n), *values[n], output, output->Type()));
  }

  return ExitVar{ std::move(branchResults), std::move(output) };
}

std::vector<GammaNode::ExitVar>
GammaNode::GetExitVars() const
{
  std::vector<GammaNode::ExitVar> vars;
  for (size_t n = 0; n < noutputs(); ++n)
  {
    std::vector<rvsdg::Input *> branchResults;
    for (size_t k = 0; k < nsubregions(); ++k)
    {
      branchResults.push_back(subregion(k)->result(n));
    }
    vars.push_back(ExitVar{ std::move(branchResults), output(n) });
  }
  return vars;
}

GammaNode::ExitVar
GammaNode::MapOutputExitVar(const rvsdg::Output & output) const
{
  JLM_ASSERT(TryGetOwnerNode<GammaNode>(output) == this);
  std::vector<rvsdg::Input *> branchResults;
  for (size_t k = 0; k < nsubregions(); ++k)
  {
    branchResults.push_back(subregion(k)->result(output.index()));
  }
  return ExitVar{ std::move(branchResults), Node::output(output.index()) };
}

GammaNode::ExitVar
GammaNode::MapBranchResultExitVar(const rvsdg::Input & input) const
{
  JLM_ASSERT(TryGetRegionParentNode<GammaNode>(input) == this);
  std::vector<rvsdg::Input *> branchResults;
  for (size_t k = 0; k < nsubregions(); ++k)
  {
    branchResults.push_back(subregion(k)->result(input.index()));
  }
  return ExitVar{ std::move(branchResults), Node::output(input.index()) };
}

const Output &
GammaNode::mapBranchResultToOutput(const Input & input) const
{
  JLM_ASSERT(TryGetRegionParentNode<GammaNode>(input) == this);
  auto & out = *output(input.index());
  JLM_ASSERT(*out.Type() == *input.Type());
  return out;
}

Output &
GammaNode::mapBranchResultToOutput(Input & input) const
{
  JLM_ASSERT(TryGetRegionParentNode<GammaNode>(input) == this);
  auto & out = *output(input.index());
  JLM_ASSERT(*out.Type() == *input.Type());
  return out;
}

void
GammaNode::RemoveExitVars(const std::vector<Output *> & gammaOutputs)
{
  util::HashSet<size_t> indices;
  for (const auto output : gammaOutputs)
  {
    JLM_ASSERT(output->IsDead());
    JLM_ASSERT(TryGetOwnerNode<GammaNode>(*output) == this);
    indices.insert(output->index());
  }

  for (auto & subregion : Subregions())
  {
    [[maybe_unused]] const auto numRemovedResults = subregion.RemoveResults(indices);
    JLM_ASSERT(numRemovedResults == indices.Size());
  }
  [[maybe_unused]] const auto numRemovedOutputs = RemoveOutputs(indices);
  JLM_ASSERT(numRemovedOutputs == indices.Size());
}

void
GammaNode::RemoveEntryVars(const std::vector<EntryVar> & entryVars)
{
  util::HashSet<size_t> indices;
  for (const auto & [input, _] : entryVars)
  {
    JLM_ASSERT(TryGetOwnerNode<GammaNode>(*input) == this);
    indices.insert(input->index());
  }

  for (auto & subregion : Subregions())
  {
    [[maybe_unused]] const auto numRemovedArguments = subregion.RemoveArguments(indices);
    JLM_ASSERT(numRemovedArguments == indices.Size());
  }
  [[maybe_unused]] const auto numRemovedInputs = RemoveInputs(indices);
  JLM_ASSERT(numRemovedInputs == indices.Size());
}

GammaNode *
GammaNode::copy(rvsdg::Region *, SubstitutionMap & smap) const
{
  auto gamma = create(&smap.lookup(*predicate()->origin()), nsubregions());

  /* add entry variables to new gamma */
  std::vector<SubstitutionMap> rmap(nsubregions());
  for (const auto & oev : GetEntryVars())
  {
    auto nev = gamma->AddEntryVar(&smap.lookup(*oev.input->origin()));
    for (size_t n = 0; n < nsubregions(); n++)
      rmap[n].insert(oev.branchArgument[n], nev.branchArgument[n]);
  }

  /* copy subregions */
  for (size_t r = 0; r < nsubregions(); r++)
    subregion(r)->copy(gamma->subregion(r), rmap[r]);

  /* add exit variables to new gamma */
  for (const auto & oex : GetExitVars())
  {
    std::vector<jlm::rvsdg::Output *> operands;
    for (size_t n = 0; n < oex.branchResult.size(); n++)
      operands.push_back(&rmap[n].lookup(*oex.branchResult[n]->origin()));
    auto nex = gamma->AddExitVar(std::move(operands));
    smap.insert(oex.output, nex.output);
  }

  return gamma;
}

std::optional<rvsdg::Output *>
GetGammaInvariantOrigin(const GammaNode & gamma, const GammaNode::ExitVar & exitvar)
{
  // For any region result, check if it directly maps to a
  // gamma entry variable, and returns the origin of its
  // corresponding value (the def site preceding the gamma node).
  auto GetExternalOriginOf = [&gamma](rvsdg::Input * use) -> std::optional<rvsdg::Output *>
  {
    // Test whether origin of this is a region entry argument of
    // this gamma node.
    auto def = use->origin();
    if (rvsdg::TryGetRegionParentNode<GammaNode>(*def) != &gamma)
    {
      return std::nullopt;
    }
    auto rolevar = gamma.MapBranchArgument(*def);
    if (auto entryvar = std::get_if<GammaNode::EntryVar>(&rolevar))
    {
      return entryvar->input->origin();
    }
    else
    {
      return std::nullopt;
    }
  };

  auto firstOrigin = GetExternalOriginOf(exitvar.branchResult[0]);
  if (!firstOrigin)
  {
    return std::nullopt;
  }

  for (size_t n = 1; n < exitvar.branchResult.size(); ++n)
  {
    auto currentOrigin = GetExternalOriginOf(exitvar.branchResult[n]);
    if (!currentOrigin || *firstOrigin != *currentOrigin)
    {
      return std::nullopt;
    }
  }

  return firstOrigin;
}

}
