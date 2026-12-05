/*
 * Copyright 2017 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_IR_CONTROL_STRUCTURE_TREE_HPP
#define JLM_LLVM_IR_CONTROL_STRUCTURE_TREE_HPP

#include <jlm/llvm/ir/BasicBlock.hpp>
#include <jlm/util/common.hpp>
#include <jlm/util/iterator_range.hpp>

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace jlm::llvm
{

class AnnotationMap;
class ControlFlowGraph;

class AggregationNode
{
  using iterator =
      util::PtrIterator<AggregationNode, std::vector<std::unique_ptr<AggregationNode>>::iterator>;
  using const_iterator = util::PtrIterator<
      const AggregationNode,
      std::vector<std::unique_ptr<AggregationNode>>::const_iterator>;

public:
  virtual ~AggregationNode() noexcept;

  AggregationNode()
      : index_(0),
        parent_(nullptr)
  {}

  AggregationNode(const AggregationNode & other) = delete;

  AggregationNode(AggregationNode && other) = delete;

  AggregationNode &
  operator=(const AggregationNode & other) = delete;

  AggregationNode &
  operator=(AggregationNode && other) = delete;

  inline iterator
  begin() noexcept
  {
    return iterator(children_.begin());
  }

  inline const_iterator
  begin() const noexcept
  {
    return const_iterator(children_.begin());
  }

  inline iterator
  end() noexcept
  {
    return iterator(children_.end());
  }

  inline const_iterator
  end() const noexcept
  {
    return const_iterator(children_.end());
  }

  inline size_t
  nchildren() const noexcept
  {
    return children_.size();
  }

  inline void
  add_child(std::unique_ptr<AggregationNode> child)
  {
    size_t index = nchildren();
    children_.emplace_back(std::move(child));
    children_[index]->parent_ = this;
    children_[index]->index_ = index;
  }

  inline AggregationNode *
  child(size_t n) const noexcept
  {
    JLM_ASSERT(n < nchildren());
    return children_[n].get();
  }

  AggregationNode *
  parent() noexcept
  {
    JLM_ASSERT(parent_->child(index_) == this);
    return parent_;
  }

  const AggregationNode *
  parent() const noexcept
  {
    JLM_ASSERT(parent_->child(index_) == this);
    return parent_;
  }

  size_t
  index() const noexcept
  {
    JLM_ASSERT(parent()->child(index_) == this);
    return index_;
  }

  /**
   * Return the number of nodes of the entire subtree.
   */
  size_t
  nnodes() const noexcept
  {
    size_t n = 1;
    for (auto & child : children_)
      n += child->nnodes();

    return n;
  }

  virtual std::string
  debug_string() const = 0;

  /** Normalizes an aggregation tree

  This function normalizes an aggregation tree by reducing nested linear nodes to a single linear
  node. For example, the tree:

  linear
  - linear
  -- block
  -- block
  - block

  is reduced to:

  linear
  - block
  - block
  - block

  */
  static void
  normalize(AggregationNode & node);

  static std::string
  toAscii(const AggregationNode & node, const AnnotationMap & map);

  static std::string
  toAscii(const AggregationNode & node);

private:
  void
  remove_children()
  {
    children_.clear();
  }

  size_t index_;
  AggregationNode * parent_;
  std::vector<std::unique_ptr<AggregationNode>> children_;
};

template<class T>
static inline bool
is(const AggregationNode * node)
{
  static_assert(
      std::is_base_of<AggregationNode, T>::value,
      "Template parameter T must be derived from jlm::AggregationNode");

  return dynamic_cast<const T *>(node) != nullptr;
}

class EntryAggregationNode final : public AggregationNode
{
  using constiterator =
      util::PtrIterator<const llvm::Argument, std::vector<llvm::Argument *>::const_iterator>;

public:
  ~EntryAggregationNode() noexcept override;

  explicit EntryAggregationNode(const std::vector<llvm::Argument *> & arguments)
      : arguments_(arguments)
  {}

  constiterator
  begin() const;

  constiterator
  end() const;

  const llvm::Argument *
  argument(size_t index) const noexcept
  {
    JLM_ASSERT(index < narguments());
    return arguments_[index];
  }

  size_t
  narguments() const noexcept
  {
    return arguments_.size();
  }

  [[nodiscard]] std::string
  debug_string() const override;

  static std::unique_ptr<AggregationNode>
  create(const std::vector<llvm::Argument *> & arguments)
  {
    return std::make_unique<EntryAggregationNode>(arguments);
  }

private:
  std::vector<llvm::Argument *> arguments_;
};

class ExitAggregationNode final : public AggregationNode
{
  typedef std::vector<const Variable *>::const_iterator const_iterator;

public:
  ~ExitAggregationNode() noexcept override;

  explicit ExitAggregationNode(const std::vector<const Variable *> & results)
      : results_(results)
  {}

  const_iterator
  begin() const
  {
    return results_.begin();
  }

  const_iterator
  end() const
  {
    return results_.end();
  }

  const Variable *
  result(size_t index) const noexcept
  {
    JLM_ASSERT(index < nresults());
    return results_[index];
  }

  size_t
  nresults() const noexcept
  {
    return results_.size();
  }

  [[nodiscard]] std::string
  debug_string() const override;

  static inline std::unique_ptr<AggregationNode>
  create(const std::vector<const Variable *> & results)
  {
    return std::make_unique<ExitAggregationNode>(results);
  }

private:
  std::vector<const Variable *> results_;
};

class BasicBlockAggregationNode final : public AggregationNode
{
public:
  ~BasicBlockAggregationNode() noexcept override;

  BasicBlockAggregationNode() = default;

  explicit BasicBlockAggregationNode(ThreeAddressCodeList && bb)
      : bb_(std::move(bb))
  {}

  [[nodiscard]] std::string
  debug_string() const override;

  const ThreeAddressCodeList &
  tacs() const noexcept
  {
    return bb_;
  }

  static std::unique_ptr<AggregationNode>
  create()
  {
    return std::make_unique<BasicBlockAggregationNode>();
  }

  static std::unique_ptr<AggregationNode>
  create(ThreeAddressCodeList && bb)
  {
    return std::make_unique<BasicBlockAggregationNode>(std::move(bb));
  }

private:
  ThreeAddressCodeList bb_;
};

class LinearAggregationNode final : public AggregationNode
{
public:
  ~LinearAggregationNode() noexcept override;

  LinearAggregationNode(std::unique_ptr<AggregationNode> n1, std::unique_ptr<AggregationNode> n2)
  {
    add_child(std::move(n1));
    add_child(std::move(n2));
  }

  [[nodiscard]] std::string
  debug_string() const override;

  static std::unique_ptr<AggregationNode>
  create(std::unique_ptr<AggregationNode> n1, std::unique_ptr<AggregationNode> n2)
  {
    return std::make_unique<LinearAggregationNode>(std::move(n1), std::move(n2));
  }
};

class BranchAggregationNode final : public AggregationNode
{
public:
  ~BranchAggregationNode() noexcept override;

  BranchAggregationNode() = default;

  [[nodiscard]] std::string
  debug_string() const override;

  static inline std::unique_ptr<AggregationNode>
  create()
  {
    return std::make_unique<BranchAggregationNode>();
  }
};

class LoopAggregationNode final : public AggregationNode
{
public:
  ~LoopAggregationNode() noexcept override;

  explicit LoopAggregationNode(std::unique_ptr<AggregationNode> body)
  {
    add_child(std::move(body));
  }

  [[nodiscard]] std::string
  debug_string() const override;

  static inline std::unique_ptr<AggregationNode>
  create(std::unique_ptr<AggregationNode> body)
  {
    return std::make_unique<LoopAggregationNode>(std::move(body));
  }
};

/** \brief Aggregate a properly structured CFG to a aggregation tree.
 *
 * This function reduces a properly structured CFG to an aggregation tree. The CFG is only
 * allowed to consist of the following subgraphs:
 *
 * 1. Linear subgraphs, such as:
 * \dot
 * 	digraph linear {
 * 		A -> B;
 * 	}
 * \enddot
 *
 * 2. Branch subgraphs, such as:
 * \dot
 *   digraph branches {
 * 		Split -> A;
 * 		Split -> B;
 * 		Split -> C;
 * 		A -> Join;
 * 		B -> Join;
 * 		C -> Join;
 * 	}
 * \enddot
 *
 * 3. Tail-Controlled Loops, such as:
 * \dot
 * 	digraph tcloop {
 * 		A -> Loop;
 * 		Loop -> Loop;
 * 		Loop -> B;
 * 	}
 * \enddot
 *
 * These subgraphs can be arbitrarily nested. Please refer to Reissmann et al. - RVSDG: An
 * Intermediate Representation for Optimizing Compilers [https://doi.org/10.1145/3391902] for more
 * information.
 */
std::unique_ptr<AggregationNode>
aggregate(ControlFlowGraph & cfg);

size_t
ntacs(const AggregationNode & root);

class Variable;

class VariableSet final
{

  class ConstIterator final
  {
  public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = const llvm::Variable *;
    using difference_type = std::ptrdiff_t;
    using pointer = const llvm::Variable **;
    using reference = const llvm::Variable *&;

    explicit ConstIterator(const std::unordered_set<const llvm::Variable *>::const_iterator & it)
        : It_(it)
    {}

  public:
    const llvm::Variable &
    GetVariable() const noexcept
    {
      return **It_;
    }

    const llvm::Variable &
    operator*() const
    {
      return GetVariable();
    }

    const llvm::Variable *
    operator->() const
    {
      return &GetVariable();
    }

    ConstIterator &
    operator++()
    {
      ++It_;
      return *this;
    }

    ConstIterator
    operator++(int)
    {
      ConstIterator tmp = *this;
      ++*this;
      return tmp;
    }

    bool
    operator==(const ConstIterator & other) const
    {
      return It_ == other.It_;
    }

    bool
    operator!=(const ConstIterator & other) const
    {
      return !operator==(other);
    }

  private:
    std::unordered_set<const llvm::Variable *>::const_iterator It_;
  };

  using ConstRange = util::IteratorRange<ConstIterator>;

public:
  VariableSet() = default;

  VariableSet(std::initializer_list<const Variable *> init)
      : Set_(init)
  {}

  ConstRange
  Variables() const noexcept
  {
    return { ConstIterator(Set_.begin()), ConstIterator(Set_.end()) };
  }

  bool
  Contains(const Variable & v) const
  {
    return Set_.find(&v) != Set_.end();
  }

  bool
  Contains(const VariableSet & variableSet) const
  {
    if (variableSet.Size() > Size())
      return false;

    return std::all_of(
        variableSet.Set_.begin(),
        variableSet.Set_.end(),
        [&](const Variable * v)
        {
          return Contains(*v);
        });
  }

  size_t
  Size() const noexcept
  {
    return Set_.size();
  }

  void
  Insert(const Variable & v)
  {
    Set_.insert(&v);
  }

  void
  Insert(const VariableSet & variableSet)
  {
    Set_.insert(variableSet.Set_.begin(), variableSet.Set_.end());
  }

  void
  Remove(const Variable & v)
  {
    Set_.erase(&v);
  }

  void
  Remove(const VariableSet & variableSet)
  {
    for (auto & v : variableSet.Variables())
      Remove(v);
  }

  void
  Intersect(const VariableSet & variableSet)
  {
    for (auto it = Set_.begin(); it != Set_.end();)
    {
      if (!variableSet.Contains(**it))
        it = Set_.erase(it);
      else
        it++;
    }
  }

  bool
  operator==(const VariableSet & other) const
  {
    if (Size() != other.Size())
      return false;

    return std::all_of(
        Set_.begin(),
        Set_.end(),
        [&](const Variable * v)
        {
          return Contains(*v);
        });
  }

  bool
  operator!=(const VariableSet & other) const
  {
    return !(*this == other);
  }

  std::string
  DebugString() const noexcept;

private:
  std::unordered_set<const Variable *> Set_;
};

class AnnotationSet
{
public:
  virtual ~AnnotationSet() noexcept;

  AnnotationSet(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
      : ReadSet_(std::move(readSet)),
        AllWriteSet_(std::move(allWriteSet)),
        FullWriteSet_(std::move(fullWriteSet))
  {}

  AnnotationSet(const AnnotationSet &) = delete;

  AnnotationSet(AnnotationSet &&) noexcept = delete;

  AnnotationSet &
  operator=(const AnnotationSet &) = delete;

  AnnotationSet &
  operator=(AnnotationSet &&) = delete;

  const VariableSet &
  ReadSet() const noexcept
  {
    return ReadSet_;
  }

  const VariableSet &
  AllWriteSet() const noexcept
  {
    return AllWriteSet_;
  }

  const VariableSet &
  FullWriteSet() const noexcept
  {
    return FullWriteSet_;
  }

  virtual bool
  operator==(const AnnotationSet & other) const
  {
    return ReadSet_ == other.ReadSet_ && AllWriteSet_ == other.AllWriteSet_
        && FullWriteSet_ == other.FullWriteSet_;
  }

  bool
  operator!=(const AnnotationSet & other) const
  {
    return !(*this == other);
  }

  virtual std::string
  DebugString() const noexcept = 0;

private:
  VariableSet ReadSet_;
  VariableSet AllWriteSet_;
  VariableSet FullWriteSet_;
};

class EntryAnnotationSet final : public AnnotationSet
{
public:
  ~EntryAnnotationSet() noexcept override;

  EntryAnnotationSet(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
      : AnnotationSet(std::move(readSet), std::move(allWriteSet), std::move(fullWriteSet))
  {}

  EntryAnnotationSet(
      VariableSet readSet,
      VariableSet allWriteSet,
      VariableSet fullWriteSet,
      VariableSet topSet)
      : AnnotationSet(std::move(readSet), std::move(allWriteSet), std::move(fullWriteSet)),
        TopSet_(std::move(topSet))
  {}

  static std::unique_ptr<EntryAnnotationSet>
  Create(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
  {
    return std::make_unique<EntryAnnotationSet>(
        std::move(readSet),
        std::move(allWriteSet),
        std::move(fullWriteSet));
  }

  std::string
  DebugString() const noexcept override;

  bool
  operator==(const AnnotationSet & other) const override;

  VariableSet TopSet_;
};

class ExitAnnotationSet final : public AnnotationSet
{
public:
  ~ExitAnnotationSet() noexcept override;

  ExitAnnotationSet(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
      : AnnotationSet(std::move(readSet), std::move(allWriteSet), std::move(fullWriteSet))
  {}

  static std::unique_ptr<ExitAnnotationSet>
  Create(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
  {
    return std::make_unique<ExitAnnotationSet>(
        std::move(readSet),
        std::move(allWriteSet),
        std::move(fullWriteSet));
  }

  std::string
  DebugString() const noexcept override;

  bool
  operator==(const AnnotationSet & other) const override;
};

class BasicBlockAnnotationSet final : public AnnotationSet
{
public:
  ~BasicBlockAnnotationSet() noexcept override;

  BasicBlockAnnotationSet(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
      : AnnotationSet(std::move(readSet), std::move(allWriteSet), std::move(fullWriteSet))
  {}

  static std::unique_ptr<BasicBlockAnnotationSet>
  Create(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
  {
    return std::make_unique<BasicBlockAnnotationSet>(
        std::move(readSet),
        std::move(allWriteSet),
        std::move(fullWriteSet));
  }

  std::string
  DebugString() const noexcept override;

  bool
  operator==(const AnnotationSet & other) const override;
};

class LinearAnnotationSet final : public AnnotationSet
{
public:
  ~LinearAnnotationSet() noexcept override;

  LinearAnnotationSet(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
      : AnnotationSet(std::move(readSet), std::move(allWriteSet), std::move(fullWriteSet))
  {}

  static std::unique_ptr<LinearAnnotationSet>
  Create(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
  {
    return std::make_unique<LinearAnnotationSet>(
        std::move(readSet),
        std::move(allWriteSet),
        std::move(fullWriteSet));
  }

  std::string
  DebugString() const noexcept override;

  bool
  operator==(const AnnotationSet & other) const override;
};

class BranchAnnotationSet final : public AnnotationSet
{
public:
  ~BranchAnnotationSet() noexcept override;

  BranchAnnotationSet(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
      : AnnotationSet(std::move(readSet), std::move(allWriteSet), std::move(fullWriteSet))
  {}

  BranchAnnotationSet(
      VariableSet readSet,
      VariableSet allWriteSet,
      VariableSet fullWriteSet,
      VariableSet inputVariables,
      VariableSet outputVariables)
      : AnnotationSet(std::move(readSet), std::move(allWriteSet), std::move(fullWriteSet)),
        InputVariables_(std::move(inputVariables)),
        OutputVariables_(std::move(outputVariables))
  {}

  static std::unique_ptr<BranchAnnotationSet>
  Create(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
  {
    return std::make_unique<BranchAnnotationSet>(
        std::move(readSet),
        std::move(allWriteSet),
        std::move(fullWriteSet));
  }

  std::string
  DebugString() const noexcept override;

  bool
  operator==(const AnnotationSet & other) const override;

  const VariableSet &
  InputVariables() const noexcept
  {
    return InputVariables_;
  }

  void
  SetInputVariables(VariableSet inputVariables) noexcept
  {
    InputVariables_ = std::move(inputVariables);
  }

  const VariableSet &
  OutputVariables() const noexcept
  {
    return OutputVariables_;
  }

  void
  SetOutputVariables(VariableSet outputVariables) noexcept
  {
    OutputVariables_ = std::move(outputVariables);
  }

private:
  VariableSet InputVariables_;
  VariableSet OutputVariables_;
};

class LoopAnnotationSet final : public AnnotationSet
{
public:
  ~LoopAnnotationSet() noexcept override;

  LoopAnnotationSet(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
      : AnnotationSet(std::move(readSet), std::move(allWriteSet), std::move(fullWriteSet))
  {}

  LoopAnnotationSet(
      VariableSet readSet,
      VariableSet allWriteSet,
      VariableSet fullWriteSet,
      VariableSet loopVariables)
      : AnnotationSet(std::move(readSet), std::move(allWriteSet), std::move(fullWriteSet)),
        LoopVariables_(std::move(loopVariables))
  {}

  static std::unique_ptr<LoopAnnotationSet>
  Create(VariableSet readSet, VariableSet allWriteSet, VariableSet fullWriteSet)
  {
    return std::make_unique<LoopAnnotationSet>(
        std::move(readSet),
        std::move(allWriteSet),
        std::move(fullWriteSet));
  }

  std::string
  DebugString() const noexcept override;

  bool
  operator==(const AnnotationSet & other) const override;

  const VariableSet &
  LoopVariables() const noexcept
  {
    return LoopVariables_;
  }

  void
  SetLoopVariables(VariableSet loopVariables) noexcept
  {
    LoopVariables_ = std::move(loopVariables);
  }

private:
  VariableSet LoopVariables_;
};

class AnnotationMap final
{
public:
  AnnotationMap() = default;

  AnnotationMap(const AnnotationMap &) = delete;

  AnnotationMap(AnnotationMap &&) noexcept = delete;

  AnnotationMap &
  operator=(const AnnotationMap &) = delete;

  AnnotationMap &
  operator=(AnnotationMap &&) noexcept = delete;

  bool
  Contains(const AggregationNode & aggregationNode) const noexcept
  {
    return Map_.find(&aggregationNode) != Map_.end();
  }

  template<class T>
  T &
  Lookup(const AggregationNode & aggregationNode) const noexcept
  {
    JLM_ASSERT(Contains(aggregationNode));
    auto & demandSet = Map_.find(&aggregationNode)->second;
    return *jlm::util::assertedCast<T>(demandSet.get());
  }

  void
  Insert(const AggregationNode & aggregationNode, std::unique_ptr<AnnotationSet> annotationSet)
  {
    JLM_ASSERT(!Contains(aggregationNode));
    Map_[&aggregationNode] = std::move(annotationSet);
  }

  static std::unique_ptr<AnnotationMap>
  Create()
  {
    return std::make_unique<AnnotationMap>();
  }

private:
  std::unordered_map<const AggregationNode *, std::unique_ptr<AnnotationSet>> Map_;
};

std::unique_ptr<AnnotationMap>
Annotate(const AggregationNode & aggregationTreeRoot);

}

#endif
