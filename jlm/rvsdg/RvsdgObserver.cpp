/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/rvsdg/graph.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/RvsdgObserver.hpp>

namespace jlm::rvsdg
{

RvsdgObserver::~RvsdgObserver() noexcept
{
  *pprev_ = next_;
  if (next_)
  {
    next_->pprev_ = pprev_;
  }
}

RvsdgObserver::RvsdgObserver(const Region & region)
{
  next_ = region.observers_;
  if (next_)
  {
    next_->pprev_ = &next_;
  }
  pprev_ = &region.observers_;
  region.observers_ = this;
}

RvsdgObserver::RvsdgObserver(const Graph & graph)
{
  next_ = graph.observers_;
  if (next_)
  {
    next_->pprev_ = &next_;
  }
  pprev_ = &graph.observers_;
  graph.observers_ = this;
}

void
RecordingObserver::onInputDestroy(Input * input)
{
  destroyedInputIndices_.push_back(input->index());
}

const std::vector<size_t> &
RecordingObserver::destroyedInputIndices() const noexcept
{
  return destroyedInputIndices_;
}

void
RecordingObserver::onNodeCreate(Node * node)
{
  createNodes_.push_back(node->GetNodeId());
}

const std::vector<size_t> &
RecordingObserver::createdNodes() const noexcept
{
  return createNodes_;
}

void
RecordingObserver::onNodeDestroy(Node * node)
{
  destroyedNodes_.push_back(node->GetNodeId());
}

const std::vector<size_t> &
RecordingObserver::destroyedNodes() const noexcept
{
  return destroyedNodes_;
}

void
RecordingObserver::onInputCreate(Input * input)
{
  createdInputIndices_.push_back(input->index());
}

const std::vector<size_t> &
RecordingObserver::createdInputIndices() const noexcept
{
  return createdInputIndices_;
}

void
RecordingObserver::onInputChange(Input * input, Output *, Output *)
{
  changedInputIndices_.push_back(input->index());
}

const std::vector<size_t> &
RecordingObserver::changedInputIndices() const noexcept
{
  return changedInputIndices_;
}

void
RecordingObserver::onOutputCreate(Output * output)
{
  createdOutputIndices_.push_back(output->index());
}

const std::vector<size_t> &
RecordingObserver::createdOutputIndices() const noexcept
{
  return createdOutputIndices_;
}

void
RecordingObserver::onOutputDestroy(Output * output)
{
  destroyedOutputIndices_.push_back(output->index());
}

const std::vector<size_t> &
RecordingObserver::destroyedOutputIndices() const noexcept
{
  return destroyedOutputIndices_;
}

}
