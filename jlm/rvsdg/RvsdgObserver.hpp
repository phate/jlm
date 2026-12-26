/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_RVSDG_RVSDG_OBSERVER_HPP
#define JLM_RVSDG_RVSDG_OBSERVER_HPP

#include <vector>

namespace jlm::rvsdg
{

class Graph;
class Input;
class Node;
class Output;
class Region;

/**
 * \brief Proxy object to observe changes to a \ref Region or \ref Graph.
 *
 * Subscribers can implement and instantiate this interface for
 * a specific region or graph to receive notifications about them.
 *
 */
class RvsdgObserver
{
public:
  virtual ~RvsdgObserver() noexcept;

  /**
   * Registers the observer with the given region.
   */
  explicit RvsdgObserver(const Region & region);

  /**
   * Registers the observer with the given graph.
   */
  explicit RvsdgObserver(const Graph & graph);

  RvsdgObserver(const RvsdgObserver &) = delete;

  RvsdgObserver &
  operator=(const RvsdgObserver &) = delete;

  /**
   * Called right after a node is added to the region,
   * after the node has its inputs and output added.
   * @param node the node being added
   */
  virtual void
  onNodeCreate(Node * node) = 0;

  /**
   * Called right before a node is removed from the region,
   * before the node has its inputs and outputs removed.
   * @param node the node being removed
   */
  virtual void
  onNodeDestroy(Node * node) = 0;

  /**
   * Called after a node gets a new input, or the region gets a new result.
   * This method is not called when creating new nodes, only modifying existing nodes.
   * @param input the new input
   */
  virtual void
  onInputCreate(Input * input) = 0;

  /**
   * Called right after the given input gets a new origin.
   * @param input the input.
   * @param old_origin the input's old origin.
   * @param new_origin the input's new origin.
   */
  virtual void
  onInputChange(Input * input, Output * old_origin, Output * new_origin) = 0;

  /**
   * Called right before a node input or region result is removed.
   * This method is not called when deleting nodes, only modifying existing nodes.
   * @param input the input that is removed
   */
  virtual void
  onInputDestroy(Input * input) = 0;

  virtual void
  onOutputCreate(Output * output) = 0;

  virtual void
  onOutputDestroy(Output * output) = 0;

private:
  RvsdgObserver ** pprev_;
  RvsdgObserver * next_;

  friend class Graph;
  friend class Region;
};

/**
 * A region observer that records the changes to a region or graph. This is very useful for tests.
 */
class RecordingObserver final : public RvsdgObserver
{
public:
  ~RecordingObserver() noexcept override = default;

  explicit RecordingObserver(const Region & region)
      : RvsdgObserver(region)
  {}

  explicit RecordingObserver(const Graph & graph)
      : RvsdgObserver(graph)
  {}

  void
  onInputDestroy(Input * input) override;

  const std::vector<size_t> &
  destroyedInputIndices() const noexcept;

  void
  onNodeCreate(Node * node) override;

  const std::vector<size_t> &
  createdNodes() const noexcept;

  void
  onNodeDestroy(Node * node) override;

  const std::vector<size_t> &
  destroyedNodes() const noexcept;

  void
  onInputCreate(Input * input) override;

  const std::vector<size_t> &
  createdInputIndices() const noexcept;

  void
  onInputChange(Input * input, Output *, Output *) override;

  const std::vector<size_t> &
  changedInputIndices() const noexcept;

  void
  onOutputCreate(Output * output) override;

  const std::vector<size_t> &
  createdOutputIndices() const noexcept;

  void
  onOutputDestroy(Output * output) override;

  const std::vector<size_t> &
  destroyedOutputIndices() const noexcept;

private:
  // FIXME: I would preferably have this as Node::Id
  std::vector<size_t> createNodes_{};
  std::vector<size_t> destroyedNodes_{};

  std::vector<size_t> createdInputIndices_{};
  std::vector<size_t> changedInputIndices_{};
  std::vector<size_t> destroyedInputIndices_{};

  std::vector<size_t> createdOutputIndices_{};
  std::vector<size_t> destroyedOutputIndices_{};
};

}

#endif
