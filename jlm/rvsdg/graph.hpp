/*
 * Copyright 2010 2011 2012 2013 2014 Helge Bahmann <hcb@chaoticmind.net>
 * Copyright 2011 2012 2013 2014 2015 2016 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_RVSDG_GRAPH_HPP
#define JLM_RVSDG_GRAPH_HPP

#include <jlm/rvsdg/node.hpp>
#include <jlm/rvsdg/region.hpp>

namespace jlm::rvsdg
{

/**
 * Represents an import into the RVSDG of an external entity.
 */
class GraphImport : public RegionArgument
{
public:
  GraphImport(Graph & graph, std::shared_ptr<const rvsdg::Type> type, std::string name);

  [[nodiscard]] const std::string &
  Name() const noexcept
  {
    return Name_;
  }

  [[nodiscard]] std::string
  debug_string() const override;

  GraphImport &
  Copy(Region & region, StructuralInput * input) const override;

  static GraphImport &
  Create(Graph & graph, std::shared_ptr<const rvsdg::Type> type, std::string name);

private:
  std::string Name_;
};

/**
 * Represents an export from the RVSDG of an internal entity.
 */
class GraphExport : public RegionResult
{
protected:
  GraphExport(Output & origin, std::string name);

public:
  [[nodiscard]] const std::string &
  Name() const noexcept
  {
    return Name_;
  }

  [[nodiscard]] std::string
  debug_string() const override;

  GraphExport &
  Copy(Output & origin, StructuralOutput * output) const override;

  static GraphExport &
  Create(Output & origin, std::string name);

private:
  std::string Name_;
};

class GraphObserver;

/**
 * Represents a Regionalized Value State Dependence Graph (RVSDG)
 */
class Graph final
{
public:
  ~Graph() noexcept;

  Graph();

  /**
   * @return A unique identifier for a region within this graph.
   *
   * @note This method is automatically invoked when a region is created.
   * The identifier is only unique within this graph.
   */
  [[nodiscard]] Region::Id
  generateRegionId() noexcept
  {
    const auto regionId = nextRegionId_;
    nextRegionId_++;
    return regionId;
  }

  /**
   * @return The root region of the graph.
   */
  [[nodiscard]] Region &
  GetRootRegion() const noexcept
  {
    return *RootRegion_;
  }

  /**
   * @return A copy of the RVSDG.
   */
  [[nodiscard]] std::unique_ptr<Graph>
  Copy() const;

  /**
   * Remove all dead nodes in the graph.
   *
   * @see Node::IsDead()
   */
  void
  PruneNodes()
  {
    GetRootRegion().prune(true);
  }

  /**
   * Extracts all tail nodes of the RVSDG root region.
   *
   * A tail node is any node in the root region on which no other node in the root region depends
   * on. An example would be a lambda node that is not called within the RVSDG module.
   *
   * @param rvsdg The RVSDG from which to extract the tail nodes.
   * @return A vector of tail nodes.
   */
  static std::vector<Node *>
  ExtractTailNodes(const Graph & rvsdg);

private:
  void
  notifyNodeCreate(Node * node);

  void
  notifyNodeDestroy(Node * node);

  void
  notifyInputCreate(Input * input);

  void
  notifyInputChange(Input * input, Output * old_origin, Output * new_origin);

  void
  notifyInputDestroy(Input * input);

  Region::Id nextRegionId_;
  std::unique_ptr<Region> RootRegion_;

  /**
   * A linked list of GraphObservers registered on the Graph.
   * The field is mutable to allow observers to register on const Graphs.
   */
  mutable GraphObserver * observers_ = nullptr;

  friend class GraphObserver;
  friend class Region;
};

/**
 * \brief Proxy object to observe changes to a graph.
 *
 * Subscribers can implement and instantiate this interface for
 * a specific graph to receive notifications about the graph.
 *
 */
class GraphObserver
{
public:
  virtual ~GraphObserver() noexcept;

  explicit GraphObserver(const Graph & graph);

  explicit GraphObserver(const GraphObserver &) = delete;

  GraphObserver &
  operator=(const GraphObserver &) = delete;

  /**
   * Called right after a node is added to the graph,
   * after the node has its inputs and output added.
   * @param node the node being added
   */
  virtual void
  onNodeCreate(Node * node) = 0;

  /**
   * Called right before a node is removed from the graph,
   * before the node has its inputs and outputs removed.
   * @param node the node being removed
   */
  virtual void
  onNodeDestroy(Node * node) = 0;

  /**
   * Called after a node gets a new input, or a region gets a new result.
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

private:
  GraphObserver ** pprev_;
  GraphObserver * next_;

  friend class Graph;
};

}

#endif
