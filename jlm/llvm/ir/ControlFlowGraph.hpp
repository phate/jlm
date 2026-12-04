/*
 * Copyright 2013 2014 2015 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */
#ifndef JLM_LLVM_IR_CONTROL_FLOW_GRAPH_HPP
#define JLM_LLVM_IR_CONTROL_FLOW_GRAPH_HPP

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/llvm/ir/variable.hpp>
#include <jlm/util/common.hpp>
#include <jlm/util/GraphWriter.hpp>
#include <jlm/util/IteratorWrapper.hpp>

namespace jlm::llvm
{

class clg_node;
class BasicBlock;
class ControlFlowGraph;
class ControlFlowGraphNode;
class InterProceduralGraphModule;
class ThreeAddressCode;

class ControlFlowGraphEdge final
{
public:
  ~ControlFlowGraphEdge() noexcept = default;

  ControlFlowGraphEdge(
      ControlFlowGraphNode * source,
      ControlFlowGraphNode * sink,
      size_t index) noexcept;

  ControlFlowGraphEdge(const ControlFlowGraphEdge & other) = delete;

  ControlFlowGraphEdge(ControlFlowGraphEdge && other) = default;

  ControlFlowGraphEdge &
  operator=(const ControlFlowGraphEdge & other) = delete;

  ControlFlowGraphEdge &
  operator=(ControlFlowGraphEdge && other) = default;

  void
  divert(ControlFlowGraphNode * new_sink);

  BasicBlock *
  split();

  [[nodiscard]] ControlFlowGraphNode *
  source() const noexcept
  {
    return source_;
  }

  [[nodiscard]] ControlFlowGraphNode *
  sink() const noexcept
  {
    return sink_;
  }

  /**
   * @return the index of this edge among the source's out edges
   */
  size_t
  index() const noexcept
  {
    return index_;
  }

  bool
  is_selfloop() const noexcept
  {
    return source_ == sink_;
  }

private:
  ControlFlowGraphNode * source_;
  ControlFlowGraphNode * sink_;
  size_t index_;

  friend ControlFlowGraphNode;
};

class ControlFlowGraphNode
{
  using inedge_iterator = util::
      PtrIterator<ControlFlowGraphEdge, std::unordered_set<ControlFlowGraphEdge *>::const_iterator>;
  using inedge_iterator_range = util::IteratorRange<inedge_iterator>;

  using outedge_iterator = util::PtrIterator<
      ControlFlowGraphEdge,
      std::vector<std::unique_ptr<ControlFlowGraphEdge>>::const_iterator>;
  using outedge_iterator_range = util::IteratorRange<outedge_iterator>;

public:
  virtual ~ControlFlowGraphNode() noexcept;

protected:
  explicit ControlFlowGraphNode(ControlFlowGraph & cfg)
      : cfg_(cfg)
  {}

public:
  ControlFlowGraph &
  cfg() const noexcept
  {
    return cfg_;
  }

  size_t
  NumOutEdges() const noexcept;

  [[nodiscard]] ControlFlowGraphEdge *
  OutEdge(size_t n) const
  {
    JLM_ASSERT(n < NumOutEdges());
    return outedges_[n].get();
  }

  outedge_iterator_range
  OutEdges() const
  {
    return outedge_iterator_range(
        outedge_iterator(outedges_.begin()),
        outedge_iterator(outedges_.end()));
  }

  ControlFlowGraphEdge *
  add_outedge(ControlFlowGraphNode * sink)
  {
    outedges_.push_back(std::make_unique<ControlFlowGraphEdge>(this, sink, NumOutEdges()));
    sink->inedges_.insert(outedges_.back().get());
    return outedges_.back().get();
  }

  void
  remove_outedge(size_t n)
  {
    JLM_ASSERT(n < NumOutEdges());
    auto edge = outedges_[n].get();

    edge->sink()->inedges_.erase(edge);
    for (size_t i = n + 1; i < NumOutEdges(); i++)
    {
      outedges_[i - 1] = std::move(outedges_[i]);
      outedges_[i - 1]->index_ = outedges_[i - 1]->index_ - 1;
    }
    outedges_.resize(NumOutEdges() - 1);
  }

  void
  remove_outedges()
  {
    while (NumOutEdges() != 0)
      remove_outedge(NumOutEdges() - 1);
  }

  size_t
  NumInEdges() const noexcept;

  inedge_iterator_range
  InEdges() const
  {
    return inedge_iterator_range(
        inedge_iterator(inedges_.begin()),
        inedge_iterator(inedges_.end()));
  }

  inline void
  divert_inedges(llvm::ControlFlowGraphNode * new_successor)
  {
    if (this == new_successor)
      return;

    while (NumInEdges())
      InEdges().begin()->divert(new_successor);
  }

  void
  remove_inedges();

  bool
  no_predecessor() const noexcept;

  bool
  single_predecessor() const noexcept;

  bool
  no_successor() const noexcept;

  bool
  single_successor() const noexcept;

  bool
  is_branch() const noexcept
  {
    return NumOutEdges() > 1;
  }

  bool
  has_selfloop_edge() const noexcept;

private:
  ControlFlowGraph & cfg_;
  std::vector<std::unique_ptr<ControlFlowGraphEdge>> outedges_;
  std::unordered_set<ControlFlowGraphEdge *> inedges_;

  friend ControlFlowGraphEdge;
};

template<class T>
static inline bool
is(const ControlFlowGraphNode * node) noexcept
{
  static_assert(
      std::is_base_of<ControlFlowGraphNode, T>::value,
      "Template parameter T must be derived from jlm::ControlFlowGraphNode.");

  return dynamic_cast<const T *>(node) != nullptr;
}

/** \brief Function argument
 */
class Argument final : public Variable
{
public:
  ~Argument() noexcept override;

  Argument(
      const std::string & name,
      std::shared_ptr<const jlm::rvsdg::Type> type,
      const AttributeSet & attributes)
      : Variable(std::move(type), name),
        attributes_(attributes)
  {}

  Argument(const std::string & name, std::shared_ptr<const jlm::rvsdg::Type> type)
      : Variable(std::move(type), name)
  {}

  Argument(
      const std::string & name,
      std::unique_ptr<jlm::rvsdg::Type> type,
      const AttributeSet & attributes)
      : Variable(std::move(type), name),
        attributes_(attributes)
  {}

  const AttributeSet &
  attributes() const noexcept
  {
    return attributes_;
  }

  static std::unique_ptr<Argument>
  create(
      const std::string & name,
      std::shared_ptr<const jlm::rvsdg::Type> type,
      const AttributeSet & attributes)
  {
    return std::make_unique<Argument>(name, std::move(type), attributes);
  }

  static std::unique_ptr<Argument>
  create(const std::string & name, std::shared_ptr<const jlm::rvsdg::Type> type)
  {
    return create(name, std::move(type), {});
  }

private:
  AttributeSet attributes_;
};

class EntryNode final : public ControlFlowGraphNode
{
public:
  ~EntryNode() noexcept override;

  explicit EntryNode(ControlFlowGraph & cfg)
      : ControlFlowGraphNode(cfg)
  {}

  size_t
  narguments() const noexcept
  {
    return arguments_.size();
  }

  const llvm::Argument *
  argument(size_t index) const
  {
    JLM_ASSERT(index < narguments());
    return arguments_[index].get();
  }

  llvm::Argument *
  append_argument(std::unique_ptr<llvm::Argument> arg)
  {
    arguments_.push_back(std::move(arg));
    return arguments_.back().get();
  }

  std::vector<llvm::Argument *>
  arguments() const noexcept
  {
    std::vector<llvm::Argument *> arguments;
    for (auto & argument : arguments_)
      arguments.push_back(argument.get());

    return arguments;
  }

private:
  std::vector<std::unique_ptr<llvm::Argument>> arguments_;
};

class ExitNode final : public ControlFlowGraphNode
{
public:
  ~ExitNode() noexcept override;

  explicit ExitNode(ControlFlowGraph & cfg)
      : ControlFlowGraphNode(cfg)
  {}

  size_t
  nresults() const noexcept
  {
    return results_.size();
  }

  const Variable *
  result(size_t index) const
  {
    JLM_ASSERT(index < nresults());
    return results_[index];
  }

  inline void
  append_result(const Variable * v)
  {
    results_.push_back(v);
  }

  const std::vector<const Variable *>
  results() const noexcept
  {
    return results_;
  }

private:
  std::vector<const Variable *> results_;
};

class ControlFlowGraph final
{
  using iterator =
      util::PtrIterator<BasicBlock, std::unordered_set<std::unique_ptr<BasicBlock>>::iterator>;
  using const_iterator = util::PtrIterator<
      const BasicBlock,
      std::unordered_set<std::unique_ptr<BasicBlock>>::const_iterator>;

public:
  ~ControlFlowGraph() noexcept = default;

  explicit ControlFlowGraph(InterProceduralGraphModule & im);

  ControlFlowGraph(const ControlFlowGraph &) = delete;

  ControlFlowGraph(ControlFlowGraph &&) = delete;

  ControlFlowGraph &
  operator=(const ControlFlowGraph &) = delete;

  ControlFlowGraph &
  operator=(ControlFlowGraph &&) = delete;

  inline const_iterator
  begin() const
  {
    return const_iterator(nodes_.begin());
  }

  inline iterator
  begin()
  {
    return iterator(nodes_.begin());
  }

  inline const_iterator
  end() const
  {
    return const_iterator(nodes_.end());
  }

  inline iterator
  end()
  {
    return iterator(nodes_.end());
  }

  EntryNode *
  entry() const noexcept
  {
    return entry_.get();
  }

  ExitNode *
  exit() const noexcept
  {
    return exit_.get();
  }

  BasicBlock *
  add_node(std::unique_ptr<BasicBlock> bb);

  iterator
  find_node(BasicBlock * bb);

  static ControlFlowGraph::iterator
  remove_node(ControlFlowGraph::iterator & it);

  static ControlFlowGraph::iterator
  remove_node(BasicBlock * bb);

  inline size_t
  nnodes() const noexcept
  {
    return nodes_.size();
  }

  [[nodiscard]] InterProceduralGraphModule &
  module() const noexcept
  {
    return module_;
  }

  rvsdg::FunctionType
  fcttype() const
  {
    std::vector<std::shared_ptr<const jlm::rvsdg::Type>> arguments;
    for (size_t n = 0; n < entry()->narguments(); n++)
      arguments.push_back(entry()->argument(n)->Type());

    std::vector<std::shared_ptr<const jlm::rvsdg::Type>> results;
    for (size_t n = 0; n < exit()->nresults(); n++)
      results.push_back(exit()->result(n)->Type());

    return rvsdg::FunctionType(arguments, results);
  }

  static std::unique_ptr<ControlFlowGraph>
  create(InterProceduralGraphModule & im);

  static std::string
  ToAscii(const ControlFlowGraph & controlFlowGraph);

  /**
   * Converts the control flow graph to a DOT graph.
   *
   * @param writer A graph writer for converting the \p controlFlowGraph to DOT.
   * @param controlFlowGraph Control flow graph that is converted.
   * @return A DOT graph
   */
  static util::graph::Graph &
  toDot(util::graph::Writer & writer, const ControlFlowGraph & controlFlowGraph);

  /**
   * This function is meant to be used from the debugger. You can just
   * invoke it and a xdot window should pop up with a DOT visualization of the control flow graph.
   * This depends on xdot being in the PATH.
   */
  void
  view() const;

private:
  static std::string
  ToAscii(const EntryNode & entryNode);

  static std::string
  ToAscii(const ExitNode & exitNode);

  static std::string
  ToAscii(
      const BasicBlock & basicBlock,
      const std::unordered_map<ControlFlowGraphNode *, std::string> & labels);

  static std::string
  CreateTargets(
      const ControlFlowGraphNode & node,
      const std::unordered_map<ControlFlowGraphNode *, std::string> & labels);

  static std::unordered_map<ControlFlowGraphNode *, std::string>
  CreateLabels(const std::vector<ControlFlowGraphNode *> & nodes);

  InterProceduralGraphModule & module_;
  std::unique_ptr<ExitNode> exit_;
  std::unique_ptr<EntryNode> entry_;
  std::unordered_set<std::unique_ptr<BasicBlock>> nodes_;
};

/**
 * Computes a post-order traversal of a control flow graph starting at its entry node.
 *
 * Each reachable node is added after all of its reachable successors have been visited.
 * The control flow graph must be closed.
 *
 * @param cfg The control flow graph to traverse.
 * @return The reachable control flow graph nodes in post-order.
 */
std::vector<ControlFlowGraphNode *>
computePostOrder(const ControlFlowGraph & cfg);

/**
 * Computes the reverse post-order traversal of a control flow graph starting at its entry node.
 *
 * Each reachable node is added before all of its reachable successors have been visited.
 * The control flow graph must be closed.
 *
 * @param cfg The control flow graph to traverse.
 * @return The reachable control flow graph nodes in reverse post-order.
 */
std::vector<ControlFlowGraphNode *>
computeReversePostOrder(const ControlFlowGraph & cfg);

/**
 * Computes a breadth-first traversal of a control flow graph starting at its entry node.
 *
 * The entry node is the first element in the result. Each other reachable node is added after
 * its predecessors have been visited. Nodes that cannot be reached from the entry node are not
 * included in the result. The control flow graph must be closed.
 *
 * @param cfg The control flow graph to traverse.
 * @return The reachable control flow graph nodes in breadth-first order.
 */
std::vector<ControlFlowGraphNode *>
computeBreadthFirstOrder(const ControlFlowGraph & cfg);

/**
 * Count the three-address codes in a control-flow graph.
 *
 * @param cfg The control flow graph to inspect.
 * @return The total number of three-address codes in all basic blocks in @p cfg.
 */
size_t
numThreeAddressCodes(const ControlFlowGraph & cfg);

/** \brief Strongly Connected Component
 */
class StronglyConnectedComponent final
{
  using constiterator = util::
      PtrIterator<ControlFlowGraphNode, std::unordered_set<ControlFlowGraphNode *>::const_iterator>;

public:
  explicit StronglyConnectedComponent(const std::unordered_set<ControlFlowGraphNode *> & nodes)
      : nodes_(nodes)
  {}

  constiterator
  begin() const;

  constiterator
  end() const;

  bool
  contains(ControlFlowGraphNode * node) const
  {
    return nodes_.find(node) != nodes_.end();
  }

  size_t
  nnodes() const noexcept
  {
    return nodes_.size();
  }

private:
  std::unordered_set<ControlFlowGraphNode *> nodes_{};
};

/** \brief Strongly Connected Component Structure
 *
 * This class computes the structure of strongly connected components (SCCs). It detects the
 * following entities:
 *
 * 1. Entry edges: All edges from a node outside the SCC pointing to a node in the SCC.
 * 2. Entry nodes: All nodes that are the target of one or more entry edges.
 * 3. Exit edges: All edges from a node inside the SCC pointing to a node outside the SCC.
 * 4. Exit nodes: All nodes that are the target of one or more exit edges.
 * 5. Repetition edges: All edges from a node inside the SCC to an entry node.
 */
class StronglyConnectedComponentStructure final
{
  using CfgEdgeConstIterator = util::HashSet<ControlFlowGraphEdge *>::ItemConstIterator;
  using CfgNodeConstIterator = util::HashSet<ControlFlowGraphNode *>::ItemConstIterator;

  using EdgeIteratorRange = util::IteratorRange<CfgEdgeConstIterator>;
  using NodeIteratorRange = util::IteratorRange<CfgNodeConstIterator>;

public:
  size_t
  NumEntryNodes() const noexcept
  {
    return EntryNodes_.Size();
  }

  size_t
  NumExitNodes() const noexcept
  {
    return ExitNodes_.Size();
  }

  size_t
  NumEntryEdges() const noexcept
  {
    return EntryEdges_.Size();
  }

  size_t
  NumRepetitionEdges() const noexcept
  {
    return RepetitionEdges_.Size();
  }

  size_t
  NumExitEdges() const noexcept
  {
    return ExitEdges_.Size();
  }

  NodeIteratorRange
  EntryNodes() const
  {
    return { EntryNodes_.Items().begin(), EntryNodes_.Items().end() };
  }

  NodeIteratorRange
  ExitNodes() const
  {
    return { ExitNodes_.Items().begin(), ExitNodes_.Items().end() };
  }

  EdgeIteratorRange
  EntryEdges() const
  {
    return { EntryEdges_.Items().begin(), EntryEdges_.Items().end() };
  }

  EdgeIteratorRange
  RepetitionEdges() const
  {
    return { RepetitionEdges_.Items().begin(), RepetitionEdges_.Items().end() };
  }

  EdgeIteratorRange
  ExitEdges() const
  {
    return { ExitEdges_.Items().begin(), ExitEdges_.Items().end() };
  }

  /**
   * Creates an SCC structure from \p scc.
   */
  static std::unique_ptr<StronglyConnectedComponentStructure>
  Create(const StronglyConnectedComponent & scc);

  /**
   * Checks if the SCC structure is a tail-controlled loop. A tail-controlled loop is defined as an
   * SSC with a single entry node, as well as a single repetition and exit edge. Both these edges
   * must have the same CFG node as origin.
   */
  bool
  IsTailControlledLoop() const noexcept;

private:
  util::HashSet<ControlFlowGraphNode *> EntryNodes_{};
  util::HashSet<ControlFlowGraphNode *> ExitNodes_{};
  util::HashSet<ControlFlowGraphEdge *> EntryEdges_{};
  util::HashSet<ControlFlowGraphEdge *> RepetitionEdges_{};
  util::HashSet<ControlFlowGraphEdge *> ExitEdges_{};
};

/**
 * Checks whether the given control flow graph is valid.
 *
 * The following invariants are checked:
 *
 * - The entry node has no predecessors and exactly one outgoing edge.
 * - The exit node has no outgoing edges.
 * - Every basic block has at least one outgoing edge.
 * - Phi operations in a basic block occur at the beginning of the block.
 * - Each phi operation has at most one incoming value per predecessor block.
 * - The incoming blocks of each phi operation are exactly the predecessors of
 *   its basic block.
 *
 * @param cfg the control flow graph to check.
 */
bool
isValid(const ControlFlowGraph & cfg);

/**
 * Checks whether the given control flow graph is closed.
 *
 * A closed control flow graph has no basic blocks without predecessors.
 *
 * @param cfg the control flow graph to check.
 */
bool
isClosed(const ControlFlowGraph & cfg);

/**
 * Checks whether the given control flow graph is linear.
 *
 * A linear control flow graph has exactly one predecessor and one successor
 * for each basic block.
 *
 * @param cfg the control flow graph to check.
 */
bool
isLinear(const ControlFlowGraph & cfg);

/**
 * Finds the non-trivial strongly connected components of a control flow graph.
 *
 * A component is non-trivial when it contains multiple nodes or when its
 * single node has a self-loop. Singleton nodes without self-loops are not
 * returned. The control flow graph must be closed.
 *
 * @param cfg the control flow graph to analyze.
 * @return the strongly connected components found in \p cfg.
 */
std::vector<StronglyConnectedComponent>
findSCCs(const ControlFlowGraph & cfg);

/**
 * Finds the non-trivial strongly connected components of a single-entry,
 * single-exit control flow graph region.
 *
 * A component is non-trivial when it contains multiple nodes or when its
 * single node has a self-loop. Singleton nodes without self-loops are not
 * returned. The region must be reachable from \p entry, and \p entry must
 * dominate \p exit.
 *
 * @param entry the entry node of the region to analyze.
 * @param exit the exit node of the region to analyze.
 * @return the strongly connected components found between \p entry and \p exit.
 */
std::vector<StronglyConnectedComponent>
findSCCs(ControlFlowGraphNode * entry, ControlFlowGraphNode * exit);

/**
 * Checks whether the given control flow graph is acyclic.
 *
 * A control flow graph is acyclic when it contains no strongly connected
 * components.
 *
 * @param cfg the control flow graph to check.
 */
static inline bool
isAcyclic(const ControlFlowGraph & cfg)
{
  auto sccs = findSCCs(cfg);
  return sccs.size() == 0;
}

/**
 * Checks whether the given control flow graph is structured.
 *
 * A structured control flow graph can be reduced to a single node by
 * repeatedly reducing linear, branch, and loop structures.
 *
 * @param cfg the control flow graph to check.
 */
bool
isStructured(const ControlFlowGraph & cfg);

/**
 * Checks whether the given control flow graph is properly structured.
 *
 * A properly structured control flow graph can be reduced to a single node by
 * repeatedly reducing linear structures, branch structures whose arms each
 * consist of one node, and loop structures. This is stricter than
 * isStructured(), which also accepts branch arms containing arbitrary
 * structured subgraphs.
 *
 * @param cfg the control flow graph to check.
 */
bool
isProperlyStructured(const ControlFlowGraph & cfg);

/**
 * Checks whether the given control flow graph is reducible.
 *
 * A reducible control flow graph can be reduced to a single node by
 * repeatedly applying T1 reductions to self-loops and T2 reductions to nodes
 * whose incoming edges all originate at the same node.
 *
 * @param cfg the control flow graph to check.
 */
bool
isReducible(const ControlFlowGraph & cfg);

/**
 * Merges linear pairs of basic blocks in \p cfg.
 *
 * A pair of blocks is linear when the first block has exactly one outgoing
 * edge to the second block, and the second block has exactly one incoming
 * edge. The second block must not contain an SSA Phi operation. The first
 * block's instructions are prepended to the second block, incoming edges to
 * the first block are redirected to the second block, and the first block is
 * removed. This is repeated until no eligible pair remains.
 *
 * @param cfg the control flow graph to transform
 */
void
mergeLinearBasicBlocks(ControlFlowGraph & cfg);

/**
 * Removes empty basic blocks from control flow graph \p cfg.
 *
 * An empty basic block is removed when it has a single outgoing edge to a
 * different block. Incoming edges are redirected to that block before the
 * empty block is removed. Empty self-looping blocks are retained.
 *
 * @param cfg the control flow graph from which empty basic blocks are removed
 */
void
removeEmptyBasicBlocks(ControlFlowGraph & cfg);

/**
 * Removes every basic block that is unreachable from \p cfg's entry node.
 *
 * When an unreachable block is removed, updates the SSA phi operations in
 * surviving blocks to discard operands associated with the removed block.
 *
 * @param cfg the control flow graph of a function
 */
void
removeUnreachableBasicBlocks(ControlFlowGraph & cfg);

/**
 * Converts an SSA form control flow graph to non-SSA form.
 *
 * For each basic block containing SSA phi operations, the incoming edges are
 * routed through intermediate blocks. The phi operands are assigned to a
 * mutable variable in those blocks, and an assignment block reconstructs the
 * phi result before entering the original block. The phi operations are
 * removed and replaced by ordinary assignments. The \p cfg must be valid
 * before calling this function.
 *
 * @param cfg the control flow graph to transform
 *
 * @see isValid()
 */
void
destructSSAForm(ControlFlowGraph & cfg);

}

#endif
