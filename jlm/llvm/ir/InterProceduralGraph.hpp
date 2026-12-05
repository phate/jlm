/*
 * Copyright 2013 2014 2015 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_IR_INTER_PROCEDURAL_GRAPH_HPP
#define JLM_LLVM_IR_INTER_PROCEDURAL_GRAPH_HPP

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/BasicBlock.hpp>
#include <jlm/llvm/ir/CallingConvention.hpp>
#include <jlm/llvm/ir/ControlFlowGraph.hpp>
#include <jlm/llvm/ir/ThreeAddressCode.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/llvm/ir/variable.hpp>

#include <unordered_set>

namespace jlm::llvm
{

class InterProceduralGraphNode;

class InterProceduralGraph final
{
  using const_iterator = util::PtrIterator<
      const InterProceduralGraphNode,
      std::vector<std::unique_ptr<InterProceduralGraphNode>>::const_iterator>;

public:
  ~InterProceduralGraph() noexcept = default;

  InterProceduralGraph() noexcept = default;

  InterProceduralGraph(const InterProceduralGraph &) = delete;

  InterProceduralGraph(InterProceduralGraph &&) = delete;

  InterProceduralGraph &
  operator=(const InterProceduralGraph &) = delete;

  InterProceduralGraph &
  operator=(InterProceduralGraph &&) = delete;

  inline const_iterator
  begin() const noexcept
  {
    return const_iterator(nodes_.begin());
  }

  inline const_iterator
  end() const noexcept
  {
    return const_iterator(nodes_.end());
  }

  void
  add_node(std::unique_ptr<InterProceduralGraphNode> node);

  inline size_t
  nnodes() const noexcept
  {
    return nodes_.size();
  }

  [[nodiscard]] std::vector<std::unordered_set<const InterProceduralGraphNode *>>
  find_sccs() const;

  [[nodiscard]] const InterProceduralGraphNode *
  find(const std::string & name) const noexcept;

  /**
   * Converts the inter-procedural graph to a DOT graph.
   *
   * @param writer A graph writer for converting the \p interProceduralGraph to DOT.
   * @param interProceduralGraph Inter-procedural graph that is converted.
   * @return A DOT graph
   */
  static util::graph::Graph &
  toDot(util::graph::Writer & writer, const InterProceduralGraph & interProceduralGraph);

  /**
   * Converts the inter-procedural graph to a string.
   *
   * @param interProceduralGraph Inter-procedural graph that is converted.
   * @return A string representation of the inter-procedural graph.
   */
  static std::string
  toAscii(const InterProceduralGraph & interProceduralGraph);

  /**
   * This function is meant to be used from the debugger. You can just
   * invoke it and a xdot window should pop up with a DOT visualization of the control flow graph.
   * This depends on xdot being in the PATH.
   */
  void
  view() const;

private:
  std::vector<std::unique_ptr<InterProceduralGraphNode>> nodes_;
};

class output;

class InterProceduralGraphNode
{
  typedef std::unordered_set<const InterProceduralGraphNode *>::const_iterator const_iterator;

public:
  virtual ~InterProceduralGraphNode() noexcept;

protected:
  explicit InterProceduralGraphNode(InterProceduralGraph & clg)
      : clg_(clg)
  {}

public:
  InterProceduralGraph &
  clg() const noexcept
  {
    return clg_;
  }

  void
  add_dependency(const InterProceduralGraphNode * dep)
  {
    dependencies_.insert(dep);
  }

  inline const_iterator
  begin() const
  {
    return dependencies_.begin();
  }

  inline const_iterator
  end() const
  {
    return dependencies_.end();
  }

  bool
  is_selfrecursive() const noexcept
  {
    if (dependencies_.find(this) != dependencies_.end())
      return true;

    return false;
  }

  virtual const std::string &
  name() const noexcept = 0;

  virtual const jlm::rvsdg::Type &
  type() const noexcept = 0;

  virtual std::shared_ptr<const jlm::rvsdg::Type>
  Type() const = 0;

  virtual const llvm::Linkage &
  linkage() const noexcept = 0;

  virtual bool
  hasBody() const noexcept = 0;

  [[nodiscard]] size_t
  numDependencies() const noexcept
  {
    return dependencies_.size();
  }

private:
  InterProceduralGraph & clg_;
  std::unordered_set<const InterProceduralGraphNode *> dependencies_;
};

class FunctionNode final : public InterProceduralGraphNode
{
public:
  ~FunctionNode() noexcept override;

private:
  FunctionNode(
      InterProceduralGraph & clg,
      const std::string & name,
      std::shared_ptr<const rvsdg::FunctionType> type,
      const llvm::Linkage & linkage,
      const llvm::CallingConvention & callingConvention,
      AttributeList attributeList)
      : InterProceduralGraphNode(clg),
        FunctionType_(type),
        name_(name),
        linkage_(linkage),
        callingConvention_(callingConvention),
        attributeList_(std::move(attributeList))
  {}

public:
  inline llvm::ControlFlowGraph *
  cfg() const noexcept
  {
    return cfg_.get();
  }

  [[nodiscard]] const jlm::rvsdg::Type &
  type() const noexcept override;

  std::shared_ptr<const jlm::rvsdg::Type>
  Type() const override;

  const rvsdg::FunctionType &
  fcttype() const noexcept
  {
    return *FunctionType_;
  }

  const std::shared_ptr<const rvsdg::FunctionType> &
  GetFunctionType() const noexcept
  {
    return FunctionType_;
  }

  [[nodiscard]] const llvm::Linkage &
  linkage() const noexcept override;

  [[nodiscard]] const std::string &
  name() const noexcept override;

  [[nodiscard]] bool
  hasBody() const noexcept override;

  [[nodiscard]] const CallingConvention &
  callingConvention() const noexcept
  {
    return callingConvention_;
  }

  const AttributeList &
  attributeList() const noexcept
  {
    return attributeList_;
  }

  /**
  * \brief Adds \p cfg to the function node. If the function node already has a CFG, then it is
    replaced with \p cfg.
  **/
  void
  add_cfg(std::unique_ptr<ControlFlowGraph> cfg);

  static FunctionNode *
  create(
      InterProceduralGraph & ipg,
      const std::string & name,
      std::shared_ptr<const rvsdg::FunctionType> type,
      const llvm::Linkage & linkage,
      const CallingConvention & callingConvention,
      AttributeList attributeList)
  {
    auto func = new FunctionNode(
        ipg,
        name,
        std::move(type),
        linkage,
        callingConvention,
        std::move(attributeList));
    ipg.add_node(std::unique_ptr<FunctionNode>(func));
    return func;
  }

  /**
   * Helper for creating function nodes with default calling convention and no attributes
   */
  static FunctionNode *
  create(
      InterProceduralGraph & ipg,
      const std::string & name,
      std::shared_ptr<const rvsdg::FunctionType> type,
      const llvm::Linkage & linkage)
  {
    return create(
        ipg,
        name,
        std::move(type),
        linkage,
        llvm::CallingConvention::Default,
        AttributeList::createEmptyList());
  }

private:
  std::shared_ptr<const rvsdg::FunctionType> FunctionType_;
  std::string name_;
  llvm::Linkage linkage_;
  llvm::CallingConvention callingConvention_;
  AttributeList attributeList_;
  std::unique_ptr<ControlFlowGraph> cfg_;
};

class FunctionVariable final : public GlobalVariable
{
public:
  ~FunctionVariable() noexcept override;

  explicit FunctionVariable(FunctionNode * node)
      : GlobalVariable(node->Type(), node->name()),
        node_(node)
  {}

  FunctionNode *
  function() const noexcept
  {
    return node_;
  }

private:
  FunctionNode * node_;
};

class DataNodeInit final
{
public:
  explicit DataNodeInit(const Variable * value)
      : value_(value)
  {}

  explicit DataNodeInit(tacsvector_t tacs)
      : tacs_(std::move(tacs))
  {
    if (tacs_.empty())
      throw util::Error("Initialization cannot be empty.");

    auto & tac = tacs_.back();
    if (tac->nresults() != 1)
      throw util::Error("Last TAC of initialization needs exactly one result.");

    value_ = tac->result(0);
  }

  DataNodeInit(const DataNodeInit &) = delete;

  DataNodeInit(DataNodeInit && other) noexcept
      : tacs_(std::move(other.tacs_)),
        value_(other.value_)
  {}

  DataNodeInit &
  operator=(const DataNodeInit &) = delete;

  DataNodeInit &
  operator=(DataNodeInit &&) = delete;

  const Variable *
  value() const noexcept
  {
    return value_;
  }

  const tacsvector_t &
  tacs() const noexcept
  {
    return tacs_;
  }

private:
  tacsvector_t tacs_{};
  const Variable * value_;
};

class DataNode final : public InterProceduralGraphNode
{
public:
  ~DataNode() noexcept override;

private:
  DataNode(
      InterProceduralGraph & clg,
      const std::string & name,
      std::shared_ptr<const jlm::rvsdg::Type> valueType,
      const llvm::Linkage & linkage,
      std::string section,
      const bool constant,
      const size_t alignment)
      : InterProceduralGraphNode(clg),
        constant_(constant),
        name_(name),
        Section_(std::move(section)),
        linkage_(linkage),
        ValueType_(std::move(valueType)),
        alignment_(alignment)
  {}

public:
  [[nodiscard]] const PointerType &
  type() const noexcept override;

  std::shared_ptr<const jlm::rvsdg::Type>
  Type() const override;

  [[nodiscard]] const std::shared_ptr<const jlm::rvsdg::Type> &
  GetValueType() const noexcept
  {
    return ValueType_;
  }

  [[nodiscard]] const std::string &
  name() const noexcept override;

  [[nodiscard]] const llvm::Linkage &
  linkage() const noexcept override;

  [[nodiscard]] bool
  hasBody() const noexcept override;

  [[nodiscard]] size_t
  getAlignment() const noexcept
  {
    return alignment_;
  }

  inline bool
  constant() const noexcept
  {
    return constant_;
  }

  const std::string &
  Section() const noexcept
  {
    return Section_;
  }

  const DataNodeInit *
  initialization() const noexcept
  {
    return init_.get();
  }

  void
  set_initialization(std::unique_ptr<DataNodeInit> init)
  {
    if (!init)
      return;

    if (init->value()->type() != *GetValueType())
      throw util::Error("Invalid type.");

    init_ = std::move(init);
  }

  static DataNode *
  Create(
      InterProceduralGraph & clg,
      const std::string & name,
      std::shared_ptr<const jlm::rvsdg::Type> valueType,
      const llvm::Linkage & linkage,
      std::string section,
      const bool constant,
      const size_t alignment)
  {
    std::unique_ptr<DataNode> node(new DataNode(
        clg,
        name,
        std::move(valueType),
        linkage,
        std::move(section),
        constant,
        alignment));
    const auto ptr = node.get();
    clg.add_node(std::move(node));
    return ptr;
  }

private:
  bool constant_;
  std::string name_;
  std::string Section_;
  llvm::Linkage linkage_;
  std::shared_ptr<const jlm::rvsdg::Type> ValueType_;
  std::unique_ptr<DataNodeInit> init_;
  size_t alignment_;
};

}

#endif
