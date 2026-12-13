/*
 * Copyright 2014 Helge Bahmann <hcb@chaoticmind.net>
 * Copyright 2013 2014 2015 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/BasicBlock.hpp>
#include <jlm/llvm/ir/InterProceduralGraph.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/ThreeAddressCodeBuilder.hpp>
#include <jlm/util/Program.hpp>

#include <algorithm>
#include <deque>
#include <fstream>
#include <unordered_map>

namespace jlm::llvm
{

ControlFlowGraphEdge::ControlFlowGraphEdge(
    ControlFlowGraphNode * source,
    ControlFlowGraphNode * sink,
    size_t index) noexcept
    : source_(source),
      sink_(sink),
      index_(index)
{}

void
ControlFlowGraphEdge::divert(ControlFlowGraphNode * new_sink)
{
  if (sink_ == new_sink)
    return;

  sink_->inedges_.erase(this);
  sink_ = new_sink;
  new_sink->inedges_.insert(this);
}

BasicBlock *
ControlFlowGraphEdge::split()
{
  auto sink = sink_;
  auto bb = BasicBlock::create(source_->cfg());
  divert(bb);
  bb->add_outedge(sink);
  return bb;
}

ControlFlowGraphNode::~ControlFlowGraphNode() noexcept = default;

size_t
ControlFlowGraphNode::NumOutEdges() const noexcept
{
  return outedges_.size();
}

void
ControlFlowGraphNode::remove_inedges()
{
  while (inedges_.size() != 0)
  {
    ControlFlowGraphEdge * edge = *inedges_.begin();
    JLM_ASSERT(edge->sink() == this);
    edge->source()->remove_outedge(edge->index());
  }
}

size_t
ControlFlowGraphNode::NumInEdges() const noexcept
{
  return inedges_.size();
}

bool
ControlFlowGraphNode::no_predecessor() const noexcept
{
  return NumInEdges() == 0;
}

bool
ControlFlowGraphNode::single_predecessor() const noexcept
{
  if (NumInEdges() == 0)
    return false;

  for (auto i = inedges_.begin(); i != inedges_.end(); i++)
  {
    JLM_ASSERT((*i)->sink() == this);
    if ((*i)->source() != (*inedges_.begin())->source())
      return false;
  }

  return true;
}

bool
ControlFlowGraphNode::no_successor() const noexcept
{
  return NumOutEdges() == 0;
}

bool
ControlFlowGraphNode::single_successor() const noexcept
{
  if (NumOutEdges() == 0)
    return false;

  for (auto & edge : OutEdges())
  {
    JLM_ASSERT(edge.source() == this);
    if (edge.sink() != OutEdge(0)->sink())
      return false;
  }

  return true;
}

bool
ControlFlowGraphNode::has_selfloop_edge() const noexcept
{
  for (auto & edge : OutEdges())
  {
    if (edge.is_selfloop())
      return true;
  }

  return false;
}

Argument::~Argument() noexcept = default;

EntryNode::~EntryNode() noexcept = default;

ExitNode::~ExitNode() noexcept = default;

ControlFlowGraph::ControlFlowGraph(InterProceduralGraphModule & im)
    : module_(im)
{
  entry_ = std::make_unique<EntryNode>(*this);
  exit_ = std::make_unique<ExitNode>(*this);
  entry_->add_outedge(exit_.get());
}

BasicBlock *
ControlFlowGraph::add_node(std::unique_ptr<BasicBlock> bb)
{
  auto tmp = bb.get();
  nodes_.insert(std::move(bb));
  return tmp;
}

ControlFlowGraph::iterator
ControlFlowGraph::find_node(BasicBlock * bb)
{
  std::unique_ptr<BasicBlock> up(bb);
  auto it = nodes_.find(up);
  up.release();
  return iterator(it);
}

ControlFlowGraph::iterator
ControlFlowGraph::remove_node(ControlFlowGraph::iterator & nodeit)
{
  auto & cfg = nodeit->cfg();

  for (auto & inedge : nodeit->InEdges())
  {
    if (inedge.source() != &*nodeit)
      throw util::Error("cannot remove node. It has still incoming edges.");
  }

  nodeit->remove_outedges();
  std::unique_ptr<BasicBlock> tmp(&*nodeit);
  auto rit = iterator(std::next(cfg.nodes_.find(tmp)));
  cfg.nodes_.erase(tmp);
  tmp.release();
  return rit;
}

ControlFlowGraph::iterator
ControlFlowGraph::remove_node(BasicBlock * bb)
{
  auto & cfg = bb->cfg();

  auto it = cfg.find_node(bb);
  return remove_node(it);
}

util::graph::Graph &
ControlFlowGraph::toDot(util::graph::Writer & writer, const ControlFlowGraph & controlFlowGraph)
{
  util::graph::Graph & dotGraph = writer.CreateGraph();
  dotGraph.SetProgramObject(controlFlowGraph);

  // Handle entry node
  const auto entryNode = controlFlowGraph.entry();
  auto & dotEntryNode = dotGraph.CreateInOutNode(0, entryNode->NumOutEdges());
  dotEntryNode.SetProgramObject(*entryNode);

  std::string label = "Entry\n";
  for (const auto argument : entryNode->arguments())
  {
    label += argument->name() + " <" + argument->type().debug_string() + ">\n";
  }
  dotEntryNode.SetLabel(label);

  // Handle exit node
  const auto exitNode = controlFlowGraph.exit();
  auto & dotExitNode = dotGraph.CreateInOutNode(exitNode->NumInEdges(), 0);
  dotExitNode.SetProgramObject(*exitNode);

  label = "Exit\n";
  for (const auto result : exitNode->results())
  {
    label += result->name() + " <" + result->type().debug_string() + ">\n";
  }
  dotExitNode.SetLabel(label);

  // Handle basic blocks
  for (auto & basicBlock : controlFlowGraph)
  {
    auto & dotBasicBlock =
        dotGraph.CreateInOutNode(basicBlock.NumInEdges(), basicBlock.NumOutEdges());
    dotBasicBlock.SetProgramObject(basicBlock);

    label = util::strfmt("BasicBlock ", &basicBlock, "\n");
    for (const auto & tac : basicBlock.tacs())
      label += ThreeAddressCode::ToAscii(*tac) + "\n";
    dotBasicBlock.SetLabel(label);
  }

  // Handle edges
  auto createEdge = [&dotGraph](const ControlFlowGraphEdge & edge, const size_t index)
  {
    auto & dotSourceNode = dotGraph.GetFromProgramObject<util::graph::InOutNode>(*edge.source());
    auto & dotSinkNode = dotGraph.GetFromProgramObject<util::graph::InOutNode>(*edge.sink());
    auto & sourcePort = dotSourceNode.GetOutputPort(edge.index());
    sourcePort.SetLabel(util::strfmt(edge.index()));
    auto & sinkPort = dotSinkNode.GetInputPort(index);
    dotGraph.CreateDirectedEdge(sourcePort, sinkPort);
  };

  auto createEdges = [&createEdge](const ControlFlowGraphNode & node)
  {
    size_t index = 0;
    for (auto & edge : node.InEdges())
    {
      createEdge(edge, index++);
    }
  };

  for (auto & basicBlock : controlFlowGraph)
  {
    createEdges(basicBlock);
  }
  createEdges(*exitNode);

  return dotGraph;
}

void
ControlFlowGraph::view() const
{
  util::graph::Writer graphWriter;
  toDot(graphWriter, *this);

  const util::FilePath outputFilePath =
      util::FilePath::createUniqueFileName(util::FilePath::TempDirectoryPath(), "cfg-", ".dot");

  std::ofstream outputFile(outputFilePath.to_str());
  graphWriter.outputAllGraphs(outputFile, util::graph::OutputFormat::Dot);

  util::executeProgramAndWait(util::getDotViewer(), { outputFilePath.to_str() });
}

std::string
ControlFlowGraph::ToAscii(const ControlFlowGraph & controlFlowGraph)
{
  std::string str;
  auto nodes = computeBreadthFirstOrder(controlFlowGraph);
  auto labels = CreateLabels(nodes);
  for (const auto & node : nodes)
  {
    str += labels.at(node) + ":";
    str += (is<BasicBlock>(node) ? "\n" : " ");

    if (const auto entryNode = dynamic_cast<const EntryNode *>(node))
    {
      str += ToAscii(*entryNode);
    }
    else if (const auto exitNode = dynamic_cast<const ExitNode *>(node))
    {
      str += ToAscii(*exitNode);
    }
    else if (auto basicBlock = dynamic_cast<const BasicBlock *>(node))
    {
      str += ToAscii(*basicBlock, labels);
    }
    else
    {
      JLM_UNREACHABLE("Unhandled control flow graph node type!");
    }
  }

  return str;
}

std::string
ControlFlowGraph::ToAscii(const EntryNode & entryNode)
{
  std::string str;
  for (size_t n = 0; n < entryNode.narguments(); n++)
  {
    str += entryNode.argument(n)->debug_string() + " ";
  }

  return str + "\n";
}

std::string
ControlFlowGraph::ToAscii(const ExitNode & exitNode)
{
  std::string str;
  for (size_t n = 0; n < exitNode.nresults(); n++)
  {
    str += exitNode.result(n)->debug_string() + " ";
  }

  return str;
}

std::string
ControlFlowGraph::ToAscii(
    const BasicBlock & basicBlock,
    const std::unordered_map<ControlFlowGraphNode *, std::string> & labels)
{
  auto & threeAddressCodes = basicBlock.tacs();

  std::string str;
  for (const auto & tac : threeAddressCodes)
  {
    str += "\t" + ThreeAddressCode::ToAscii(*tac);
    if (tac != threeAddressCodes.last())
      str += "\n";
  }

  if (threeAddressCodes.last())
  {
    if (is<BranchOperation>(threeAddressCodes.last()->operation()))
      str += " " + CreateTargets(basicBlock, labels);
    else
      str += "\n\t" + CreateTargets(basicBlock, labels);
  }
  else
  {
    str += "\t" + CreateTargets(basicBlock, labels);
  }

  return str + "\n";
}

std::string
ControlFlowGraph::CreateTargets(
    const ControlFlowGraphNode & node,
    const std::unordered_map<ControlFlowGraphNode *, std::string> & labels)
{
  size_t n = 0;
  std::string str("[");
  for (auto & outedge : node.OutEdges())
  {
    str += labels.at(outedge.sink());
    if (n != node.NumOutEdges() - 1)
      str += ", ";
  }
  str += "]";

  return str;
}

std::unordered_map<ControlFlowGraphNode *, std::string>
ControlFlowGraph::CreateLabels(const std::vector<ControlFlowGraphNode *> & nodes)
{
  std::unordered_map<ControlFlowGraphNode *, std::string> map;
  for (size_t n = 0; n < nodes.size(); n++)
  {
    auto node = nodes[n];
    if (is<EntryNode>(node))
    {
      map[node] = "entry";
    }
    else if (is<ExitNode>(node))
    {
      map[node] = "exit";
    }
    else if (is<BasicBlock>(node))
    {
      map[node] = util::strfmt("bb", n);
    }
    else
    {
      JLM_UNREACHABLE("Unhandled control flow graph node type!");
    }
  }

  return map;
}

std::unique_ptr<ControlFlowGraph>
ControlFlowGraph::create(InterProceduralGraphModule & im)
{
  return std::make_unique<ControlFlowGraph>(im);
}

std::vector<ControlFlowGraphNode *>
computePostOrder(const ControlFlowGraph & cfg)
{
  JLM_ASSERT(isClosed(cfg));

  std::function<void(
      ControlFlowGraphNode *,
      std::unordered_set<ControlFlowGraphNode *> &,
      std::vector<ControlFlowGraphNode *> &)>
      traverse = [&](ControlFlowGraphNode * node,
                     std::unordered_set<ControlFlowGraphNode *> & visited,
                     std::vector<ControlFlowGraphNode *> & nodes)
  {
    visited.insert(node);
    for (size_t n = 0; n < node->NumOutEdges(); n++)
    {
      auto edge = node->OutEdge(n);
      if (visited.find(edge->sink()) == visited.end())
        traverse(edge->sink(), visited, nodes);
    }

    nodes.push_back(node);
  };

  std::vector<ControlFlowGraphNode *> nodes;
  std::unordered_set<ControlFlowGraphNode *> visited;
  traverse(cfg.entry(), visited, nodes);

  return nodes;
}

std::vector<ControlFlowGraphNode *>
computeReversePostOrder(const ControlFlowGraph & cfg)
{
  auto nodes = computePostOrder(cfg);
  std::reverse(nodes.begin(), nodes.end());
  return nodes;
}

std::vector<ControlFlowGraphNode *>
computeBreadthFirstOrder(const ControlFlowGraph & cfg)
{
  std::deque<ControlFlowGraphNode *> next({ cfg.entry() });
  std::vector<ControlFlowGraphNode *> nodes({ cfg.entry() });
  std::unordered_set<ControlFlowGraphNode *> visited({ cfg.entry() });
  while (!next.empty())
  {
    auto node = next.front();
    next.pop_front();

    for (auto & outedge : node->OutEdges())
    {
      if (visited.find(outedge.sink()) == visited.end())
      {
        visited.insert(outedge.sink());
        next.push_back(outedge.sink());
        nodes.push_back(outedge.sink());
      }
    }
  }

  return nodes;
}

size_t
numThreeAddressCodes(const ControlFlowGraph & cfg)
{
  size_t ntacs = 0;
  for (auto & node : cfg)
  {
    if (auto bb = dynamic_cast<const BasicBlock *>(&node))
      ntacs += bb->ntacs();
  }

  return ntacs;
}

StronglyConnectedComponent::constiterator
StronglyConnectedComponent::begin() const
{
  return constiterator(nodes_.begin());
}

StronglyConnectedComponent::constiterator
StronglyConnectedComponent::end() const
{
  return constiterator(nodes_.end());
}

bool
StronglyConnectedComponentStructure::IsTailControlledLoop() const noexcept
{
  return NumEntryNodes() == 1 && NumRepetitionEdges() == 1 && NumExitEdges() == 1
      && (*RepetitionEdges().begin())->source() == (*ExitEdges().begin())->source();
}

std::unique_ptr<StronglyConnectedComponentStructure>
StronglyConnectedComponentStructure::Create(const StronglyConnectedComponent & scc)
{
  auto sccStructure = std::make_unique<StronglyConnectedComponentStructure>();

  for (auto & node : scc)
  {
    for (auto & inEdge : node.InEdges())
    {
      if (!scc.contains(inEdge.source()))
      {
        sccStructure->EntryEdges_.insert(&inEdge);
        if (!sccStructure->EntryNodes_.Contains(&node))
          sccStructure->EntryNodes_.insert(&node);
      }
    }

    for (auto & outEdge : node.OutEdges())
    {
      if (!scc.contains(outEdge.sink()))
      {
        sccStructure->ExitEdges_.insert(&outEdge);
        if (!sccStructure->ExitNodes_.Contains(outEdge.sink()))
          sccStructure->ExitNodes_.insert(outEdge.sink());
      }
    }
  }

  for (auto & node : scc)
  {
    for (auto & outEdge : node.OutEdges())
    {
      if (sccStructure->EntryNodes_.Contains(outEdge.sink()))
        sccStructure->RepetitionEdges_.insert(&outEdge);
    }
  }

  return sccStructure;
}

/**
 * Tarjan's SCC algorithm
 */
static void
strongconnect(
    ControlFlowGraphNode * node,
    ControlFlowGraphNode * exit,
    std::unordered_map<ControlFlowGraphNode *, std::pair<size_t, size_t>> & map,
    std::vector<ControlFlowGraphNode *> & node_stack,
    size_t & index,
    std::vector<StronglyConnectedComponent> & sccs)
{
  map.emplace(node, std::make_pair(index, index));
  node_stack.push_back(node);
  index++;

  if (node != exit)
  {
    for (auto & edge : node->OutEdges())
    {
      auto successor = edge.sink();
      if (map.find(successor) == map.end())
      {
        /* successor has not been visited yet; recurse on it */
        strongconnect(successor, exit, map, node_stack, index, sccs);
        map[node].second = std::min(map[node].second, map[successor].second);
      }
      else if (std::find(node_stack.begin(), node_stack.end(), successor) != node_stack.end())
      {
        /* successor is in stack and hence in the current SCC */
        map[node].second = std::min(map[node].second, map[successor].first);
      }
    }
  }

  if (map[node].second == map[node].first)
  {
    std::unordered_set<ControlFlowGraphNode *> set;
    ControlFlowGraphNode * w = nullptr;
    do
    {
      w = node_stack.back();
      node_stack.pop_back();
      set.insert(w);
    } while (w != node);

    if (set.size() != 1 || (*set.begin())->has_selfloop_edge())
      sccs.push_back(StronglyConnectedComponent(set));
  }
}

std::vector<StronglyConnectedComponent>
findSCCs(const ControlFlowGraph & cfg)
{
  JLM_ASSERT(isClosed(cfg));

  return findSCCs(cfg.entry(), cfg.exit());
}

std::vector<StronglyConnectedComponent>
findSCCs(ControlFlowGraphNode * entry, ControlFlowGraphNode * exit)
{
  size_t index = 0;
  std::vector<StronglyConnectedComponent> sccs;
  std::vector<ControlFlowGraphNode *> node_stack;
  std::unordered_map<ControlFlowGraphNode *, std::pair<size_t, size_t>> map;
  strongconnect(entry, exit, map, node_stack, index, sccs);

  return sccs;
}

static std::unique_ptr<ControlFlowGraph>
copy_structural(const ControlFlowGraph & in)
{
  JLM_ASSERT(isValid(in));

  std::unique_ptr<ControlFlowGraph> out(new ControlFlowGraph(in.module()));
  out->entry()->remove_outedge(0);

  /* create all nodes */
  std::unordered_map<const jlm::llvm::ControlFlowGraphNode *, jlm::llvm::ControlFlowGraphNode *>
      node_map({ { in.entry(), out->entry() }, { in.exit(), out->exit() } });

  for (const auto & node : in)
  {
    JLM_ASSERT(jlm::llvm::is<jlm::llvm::BasicBlock>(&node));
    node_map[&node] = jlm::llvm::BasicBlock::create(*out);
  }

  /* establish control flow */
  node_map[in.entry()]->add_outedge(node_map[in.entry()->OutEdge(0)->sink()]);
  for (const auto & node : in)
  {
    for (auto & outedge : node.OutEdges())
      node_map[&node]->add_outedge(node_map[outedge.sink()]);
  }

  return out;
}

static inline bool
is_loop(const jlm::llvm::ControlFlowGraphNode * node) noexcept
{
  return node->NumInEdges() == 2 && node->NumOutEdges() == 2 && node->has_selfloop_edge();
}

static inline bool
is_linear_reduction(const jlm::llvm::ControlFlowGraphNode * node) noexcept
{
  if (node->NumOutEdges() != 1)
    return false;

  if (node->OutEdge(0)->sink()->NumInEdges() != 1)
    return false;

  return true;
}

static inline jlm::llvm::ControlFlowGraphNode *
find_join(const jlm::llvm::ControlFlowGraphNode * split) noexcept
{
  JLM_ASSERT(split->NumOutEdges() > 1);
  auto s1 = split->OutEdge(0)->sink();
  auto s2 = split->OutEdge(1)->sink();

  jlm::llvm::ControlFlowGraphNode * join = nullptr;
  if (s1->NumOutEdges() == 1 && s1->OutEdge(0)->sink() == s2)
    join = s2;
  else if (s2->NumOutEdges() == 1 && s2->OutEdge(0)->sink() == s1)
    join = s1;
  else if (
      s1->NumOutEdges() == 1 && s2->NumOutEdges() == 1
      && (s1->OutEdge(0)->sink() == s2->OutEdge(0)->sink()))
    join = s1->OutEdge(0)->sink();

  return join;
}

static inline bool
is_branch(const jlm::llvm::ControlFlowGraphNode * split) noexcept
{
  if (split->NumOutEdges() < 2)
    return false;

  auto join = find_join(split);
  if (join == nullptr || join->NumInEdges() != split->NumOutEdges())
    return false;

  for (auto & outedge : split->OutEdges())
  {
    if (outedge.sink() == join)
      continue;

    auto node = outedge.sink();
    if (node->NumInEdges() != 1)
      return false;
    if (node->NumOutEdges() != 1 || node->OutEdge(0)->sink() != join)
      return false;
  }

  return true;
}

static inline bool
is_proper_branch(const jlm::llvm::ControlFlowGraphNode * split) noexcept
{
  if (split->NumOutEdges() < 2)
    return false;

  if (split->OutEdge(0)->sink()->NumOutEdges() != 1)
    return false;

  auto join = split->OutEdge(0)->sink()->OutEdge(0)->sink();
  for (auto & outedge : split->OutEdges())
  {
    if (outedge.sink()->NumInEdges() != 1)
      return false;
    if (outedge.sink()->NumOutEdges() != 1)
      return false;
    if (outedge.sink()->OutEdge(0)->sink() != join)
      return false;
  }

  return true;
}

static inline bool
is_T1(const jlm::llvm::ControlFlowGraphNode * node) noexcept
{
  for (auto & outedge : node->OutEdges())
  {
    if (outedge.source() == outedge.sink())
      return true;
  }

  return false;
}

static inline bool
is_T2(const jlm::llvm::ControlFlowGraphNode * node) noexcept
{
  if (node->NumInEdges() == 0)
    return false;

  auto source = node->InEdges().begin()->source();
  for (auto & inedge : node->InEdges())
  {
    if (inedge.source() != source)
      return false;
  }

  return true;
}

static inline jlm::llvm::ControlFlowGraphNode *
reduce_loop(
    jlm::llvm::ControlFlowGraphNode * node,
    std::unordered_set<jlm::llvm::ControlFlowGraphNode *> & to_visit)
{
  JLM_ASSERT(is_loop(node));
  auto & cfg = node->cfg();

  auto reduction = jlm::llvm::BasicBlock::create(cfg);
  for (auto & outedge : node->OutEdges())
  {
    if (outedge.is_selfloop())
    {
      node->remove_outedge(outedge.index());
      break;
    }
  }

  reduction->add_outedge(node->OutEdge(0)->sink());
  node->remove_outedges();
  node->divert_inedges(reduction);

  to_visit.erase(node);
  to_visit.insert(reduction);
  return reduction;
}

static inline jlm::llvm::ControlFlowGraphNode *
reduce_linear(
    jlm::llvm::ControlFlowGraphNode * entry,
    std::unordered_set<jlm::llvm::ControlFlowGraphNode *> & to_visit)
{
  JLM_ASSERT(is_linear_reduction(entry));
  auto exit = entry->OutEdge(0)->sink();
  auto & cfg = entry->cfg();

  auto reduction = jlm::llvm::BasicBlock::create(cfg);
  entry->divert_inedges(reduction);
  for (auto & outedge : exit->OutEdges())
    reduction->add_outedge(outedge.sink());
  exit->remove_outedges();

  to_visit.erase(entry);
  to_visit.erase(exit);
  to_visit.insert(reduction);
  return reduction;
}

static inline jlm::llvm::ControlFlowGraphNode *
reduce_branch(
    jlm::llvm::ControlFlowGraphNode * split,
    std::unordered_set<jlm::llvm::ControlFlowGraphNode *> & to_visit)
{
  JLM_ASSERT(is_branch(split));
  auto join = find_join(split);
  auto & cfg = split->cfg();

  auto reduction = jlm::llvm::BasicBlock::create(cfg);
  split->divert_inedges(reduction);
  reduction->add_outedge(join);
  for (auto & outedge : split->OutEdges())
  {
    if (outedge.sink() != join)
    {
      outedge.sink()->remove_outedges();
      to_visit.erase(outedge.sink());
    }
  }
  split->remove_outedges();

  to_visit.erase(split);
  to_visit.insert(reduction);
  return reduction;
}

static inline jlm::llvm::ControlFlowGraphNode *
reduce_proper_branch(
    jlm::llvm::ControlFlowGraphNode * split,
    std::unordered_set<jlm::llvm::ControlFlowGraphNode *> & to_visit)
{
  JLM_ASSERT(is_proper_branch(split));
  auto join = split->OutEdge(0)->sink()->OutEdge(0)->sink();

  auto reduction = jlm::llvm::BasicBlock::create(split->cfg());
  split->divert_inedges(reduction);
  join->remove_inedges();
  reduction->add_outedge(join);
  for (auto & outedge : split->OutEdges())
    to_visit.erase(outedge.sink());

  to_visit.erase(split);
  to_visit.insert(reduction);
  return reduction;
}

static inline jlm::llvm::ControlFlowGraphNode *
reduce_T1(jlm::llvm::ControlFlowGraphNode * node)
{
  JLM_ASSERT(is_T1(node));

  for (auto & outedge : node->OutEdges())
  {
    if (outedge.source() == outedge.sink())
    {
      node->remove_outedge(outedge.index());
      break;
    }
  }
  return node;
}

static inline jlm::llvm::ControlFlowGraphNode *
reduce_T2(
    jlm::llvm::ControlFlowGraphNode * node,
    std::unordered_set<jlm::llvm::ControlFlowGraphNode *> & to_visit)
{
  JLM_ASSERT(is_T2(node));

  auto p = node->InEdges().begin()->source();
  p->divert_inedges(node);
  p->remove_outedges();
  to_visit.erase(p);
  return node;
}

static inline jlm::llvm::ControlFlowGraphNode *
reduce_proper_structured(
    jlm::llvm::ControlFlowGraphNode * node,
    std::unordered_set<jlm::llvm::ControlFlowGraphNode *> & to_visit)
{
  if (is_loop(node))
    return reduce_loop(node, to_visit);

  if (is_proper_branch(node))
    return reduce_proper_branch(node, to_visit);

  if (is_linear_reduction(node))
    return reduce_linear(node, to_visit);

  return nullptr;
}

static inline jlm::llvm::ControlFlowGraphNode *
reduce_structured(
    jlm::llvm::ControlFlowGraphNode * node,
    std::unordered_set<jlm::llvm::ControlFlowGraphNode *> & to_visit)
{
  if (is_loop(node))
    return reduce_loop(node, to_visit);

  if (is_branch(node))
    return reduce_branch(node, to_visit);

  if (is_linear_reduction(node))
    return reduce_linear(node, to_visit);

  return nullptr;
}

static inline jlm::llvm::ControlFlowGraphNode *
reduce_reducible(
    jlm::llvm::ControlFlowGraphNode * node,
    std::unordered_set<jlm::llvm::ControlFlowGraphNode *> & to_visit)
{
  if (is_T1(node))
    return reduce_T1(node);

  if (is_T2(node))
    return reduce_T2(node, to_visit);

  return nullptr;
}

static bool
has_valid_phis(const BasicBlock & bb)
{
  for (auto it = bb.begin(); it != bb.end(); it++)
  {
    const auto tac = *it;
    const auto phi = dynamic_cast<const SsaPhiOperation *>(&tac->operation());
    if (!phi)
      continue;

    // Ensure all phi nodes are at the beginning of a basic block
    if (tac != bb.first() && !is<SsaPhiOperation>(*std::prev(it)))
      return false;

    // Ensure there are no duplicated incoming blocks in the phi node
    util::HashSet<ControlFlowGraphNode *> phiIncoming;
    for (size_t i = 0; i < phi->narguments(); i++)
    {
      phiIncoming.insert(phi->GetIncomingNode(i));
    }
    if (phiIncoming.Size() != phi->narguments())
      return false;

    // Ensure the set of incoming blocks matches the actual predecessors of this basic block
    util::HashSet<ControlFlowGraphNode *> predecessors;
    for (auto & inEdge : bb.InEdges())
    {
      predecessors.insert(inEdge.source());
    }
    if (phiIncoming != predecessors)
      return false;
  }

  return true;
}

static bool
is_valid_basic_block(const BasicBlock & bb)
{
  if (bb.no_successor())
    return false;

  if (!has_valid_phis(bb))
    return false;

  return true;
}

static bool
has_valid_entry(const ControlFlowGraph & cfg)
{
  if (!cfg.entry()->no_predecessor())
    return false;

  if (cfg.entry()->NumOutEdges() != 1)
    return false;

  return true;
}

static bool
has_valid_exit(const ControlFlowGraph & cfg)
{
  return cfg.exit()->no_successor();
}

bool
isValid(const ControlFlowGraph & cfg)
{
  if (!has_valid_entry(cfg))
    return false;

  if (!has_valid_exit(cfg))
    return false;

  // check all basic blocks
  for (const auto & bb : cfg)
  {
    if (!is_valid_basic_block(bb))
      return false;
  }

  return true;
}

bool
isClosed(const ControlFlowGraph & cfg)
{
  JLM_ASSERT(isValid(cfg));

  for (const auto & node : cfg)
  {
    if (node.no_predecessor())
      return false;
  }

  return true;
}

bool
isLinear(const ControlFlowGraph & cfg)
{
  JLM_ASSERT(isClosed(cfg));

  for (const auto & node : cfg)
  {
    if (!node.single_successor() || !node.single_predecessor())
      return false;
  }

  return true;
}

static inline bool
reduce(
    const ControlFlowGraph & cfg,
    const std::function<llvm::ControlFlowGraphNode *(
        llvm::ControlFlowGraphNode *,
        std::unordered_set<llvm::ControlFlowGraphNode *> &)> & f)
{
  JLM_ASSERT(isClosed(cfg));
  auto c = copy_structural(cfg);

  std::unordered_set<ControlFlowGraphNode *> to_visit({ c->entry(), c->exit() });
  for (auto & node : *c)
    to_visit.insert(&node);

  // Worklist of nodes whose reducibility still needs to be checked. A reduction
  // only changes the graph in the immediate neighborhood of the reduced node,
  // so only the reduction node itself and its immediate neighbors need to be
  // re-examined, instead of restarting the scan from the beginning after every
  // reduction, which is quadratic in the number of nodes.
  std::deque<ControlFlowGraphNode *> worklist(to_visit.begin(), to_visit.end());

  while (!worklist.empty())
  {
    auto node = worklist.front();
    worklist.pop_front();

    // The node may have been consumed by a reduction since it was enqueued
    if (to_visit.find(node) == to_visit.end())
      continue;

    auto reduction = f(node, to_visit);
    if (reduction == nullptr)
      continue;

    // The reduction may have made the reduction node itself or any of its
    // immediate neighbors reducible, so enqueue them for re-examination
    worklist.push_back(reduction);
    for (auto & inEdge : reduction->InEdges())
      worklist.push_back(inEdge.source());
    for (auto & outEdge : reduction->OutEdges())
      worklist.push_back(outEdge.sink());
  }

  return to_visit.size() == 1;
}

bool
isStructured(const ControlFlowGraph & cfg)
{
  return reduce(cfg, reduce_structured);
}

bool
isProperlyStructured(const ControlFlowGraph & cfg)
{
  return reduce(cfg, reduce_proper_structured);
}

bool
isReducible(const ControlFlowGraph & cfg)
{
  return reduce(cfg, reduce_reducible);
}

void
mergeLinearBasicBlocks(ControlFlowGraph & cfg)
{
  auto it = cfg.begin();
  while (it != cfg.end())
  {
    BasicBlock * bb = &*it;

    // Check if bb only has one successor, and that the successor only has one predecessor
    if (!is_linear_reduction(bb))
    {
      it++;
      continue;
    }

    auto successor = dynamic_cast<BasicBlock *>(it->OutEdge(0)->sink());
    if (!successor || successor->HasSsaPhiOperation())
    {
      it++;
      continue;
    }

    // successor becomes the single basic block
    successor->append_first(bb->tacs());
    bb->divert_inedges(successor);
    it = cfg.remove_node(it);
  }
}

void
removeEmptyBasicBlocks(ControlFlowGraph & cfg)
{
  JLM_ASSERT(isValid(cfg));

  auto it = cfg.begin();
  while (it != cfg.end())
  {
    auto bb = &*it;

    /*
      Ignore basic blocks with instructions
    */
    if (bb->ntacs() != 0)
    {
      it++;
      continue;
    }

    JLM_ASSERT(bb->NumOutEdges() == 1);
    auto outedge = bb->OutEdge(0);
    /*
      Ignore endless loops
    */
    if (outedge->sink() == bb)
    {
      it++;
      continue;
    }

    bb->divert_inedges(outedge->sink());
    it = cfg.remove_node(it);
  }

  JLM_ASSERT(isValid(cfg));
}

/*
 * @brief Find all nodes dominated by the entry node.
 */
static std::unordered_set<const ControlFlowGraphNode *>
compute_livenodes(const ControlFlowGraph & cfg)
{
  std::unordered_set<const ControlFlowGraphNode *> visited;
  std::unordered_set<ControlFlowGraphNode *> to_visit({ cfg.entry() });
  while (!to_visit.empty())
  {
    auto node = *to_visit.begin();
    to_visit.erase(to_visit.begin());
    JLM_ASSERT(visited.find(node) == visited.end());
    visited.insert(node);
    for (auto & outedge : node->OutEdges())
    {
      if (visited.find(outedge.sink()) == visited.end()
          && to_visit.find(outedge.sink()) == to_visit.end())
        to_visit.insert(outedge.sink());
    }
  }

  return visited;
}

/*
 * @brief Find all nodes that are NOT dominated by the entry node.
 */
static std::unordered_set<ControlFlowGraphNode *>
compute_deadnodes(ControlFlowGraph & cfg)
{
  auto livenodes = compute_livenodes(cfg);

  std::unordered_set<ControlFlowGraphNode *> deadnodes;
  for (auto & node : cfg)
  {
    if (livenodes.find(&node) == livenodes.end())
      deadnodes.insert(&node);
  }

  JLM_ASSERT(deadnodes.find(cfg.entry()) == deadnodes.end());
  JLM_ASSERT(deadnodes.find(cfg.exit()) == deadnodes.end());
  return deadnodes;
}

/*
 * @brief Returns all basic blocks that are live and a sink
 *	of a dead node.
 */
static std::unordered_set<BasicBlock *>
compute_live_sinks(const std::unordered_set<ControlFlowGraphNode *> & deadnodes)
{
  std::unordered_set<BasicBlock *> sinks;
  for (auto & node : deadnodes)
  {
    for (size_t n = 0; n < node->NumOutEdges(); n++)
    {
      auto sink = dynamic_cast<BasicBlock *>(node->OutEdge(n)->sink());
      if (sink && deadnodes.find(sink) == deadnodes.end())
        sinks.insert(sink);
    }
  }

  return sinks;
}

static void
update_phi_operands(
    llvm::ThreeAddressCode & phitac,
    const std::unordered_set<ControlFlowGraphNode *> & deadnodes)
{
  const auto phi = util::assertedCast<const SsaPhiOperation>(&phitac.operation());

  std::vector<ControlFlowGraphNode *> incomingNodes;
  std::vector<const Variable *> operands;
  for (size_t n = 0; n < phitac.noperands(); n++)
  {
    if (deadnodes.find(phi->GetIncomingNode(n)) == deadnodes.end())
    {
      operands.push_back(phitac.operand(n));
      incomingNodes.push_back(phi->GetIncomingNode(n));
    }
  }

  phitac.replace(SsaPhiOperation(std::move(incomingNodes), phi->Type()), operands);
}

static void
update_phi_operands(
    const std::unordered_set<BasicBlock *> & sinks,
    const std::unordered_set<ControlFlowGraphNode *> & deadnodes)
{
  for (auto & sink : sinks)
  {
    for (auto & tac : *sink)
    {
      if (!is<SsaPhiOperation>(tac))
        break;

      update_phi_operands(*tac, deadnodes);
    }
  }
}

static void
remove_deadnodes(const std::unordered_set<ControlFlowGraphNode *> & deadnodes)
{
  for (auto & node : deadnodes)
  {
    node->remove_inedges();
    JLM_ASSERT(is<BasicBlock>(node));
    node->cfg().remove_node(static_cast<BasicBlock *>(node));
  }
}

void
removeUnreachableBasicBlocks(ControlFlowGraph & cfg)
{
  JLM_ASSERT(isValid(cfg));

  auto deadnodes = compute_deadnodes(cfg);
  auto sinks = compute_live_sinks(deadnodes);
  update_phi_operands(sinks, deadnodes);
  remove_deadnodes(deadnodes);

  JLM_ASSERT(isClosed(cfg));
}

void
destructSSAForm(ControlFlowGraph & cfg)
{
  JLM_ASSERT(isValid(cfg));

  auto collect_phi_blocks = [](ControlFlowGraph & cfg)
  {
    std::unordered_set<BasicBlock *> phi_blocks;
    for (auto & bb : cfg)
    {
      if (is<SsaPhiOperation>(bb.first()))
        phi_blocks.insert(&bb);
    }

    return phi_blocks;
  };

  auto eliminate_phis =
      [](ControlFlowGraph & cfg, const std::unordered_set<BasicBlock *> & phi_blocks)
  {
    if (phi_blocks.empty())
      return;

    auto firstbb = static_cast<BasicBlock *>(cfg.entry()->OutEdge(0)->sink());

    for (auto phi_block : phi_blocks)
    {
      auto ass_block = BasicBlock::create(cfg);
      auto & tacs = phi_block->tacs();

      // For each incoming basic block, create a new basic block where phi operands are stored
      // All incoming edges get routed through the corresponding intermediate basic block

      // Mapping from original incoming block to intermediate block
      std::unordered_map<ControlFlowGraphNode *, BasicBlock *> intermediateBlocks;

      // Make a copy of the original inEdges to avoid iterator invalidation
      std::vector<ControlFlowGraphEdge *> originalInEdges;
      for (auto & inEdge : phi_block->InEdges())
        originalInEdges.push_back(&inEdge);

      // For each inEdge, route it through a corresponding intermediate block instead
      for (auto inEdge : originalInEdges)
      {
        auto source = inEdge->source();
        BasicBlock * intermediate = nullptr;

        if (intermediateBlocks.find(source) == intermediateBlocks.end())
        {
          intermediate = BasicBlock::create(cfg);
          intermediate->add_outedge(ass_block);
          intermediateBlocks[source] = intermediate;
        }
        else
        {
          intermediate = intermediateBlocks[source];
        }

        // Re-route this in-edge through the intermediate
        inEdge->divert(intermediate);
      }
      // Finally give the phi_block a single input
      ass_block->add_outedge(phi_block);
      JLM_ASSERT(phi_block->NumInEdges() == 1);

      // For each phi operation, move its operands to the corresponding intermediate blocks instead
      while (tacs.first())
      {
        auto phitac = tacs.first();
        if (!is<SsaPhiOperation>(phitac))
          break;

        const auto phi = static_cast<const SsaPhiOperation *>(&phitac->operation());

        // Instead of having a phi operation, extract its result and give it to an undef operation
        auto phiresult = std::move(phitac->results()[0]);
        auto undef =
            firstbb->append_first(ThreeAddressCodeBuilder::createUndefValue(std::move(phiresult)));

        // Create a mutable variable that will hold the value of the phi result
        auto variable = cfg.module().create_variable(phi->Type());

        JLM_ASSERT(phitac->noperands() == intermediateBlocks.size());
        for (size_t n = 0; n < phitac->noperands(); n++)
        {
          auto incoming = phi->GetIncomingNode(n);
          auto intermediate = intermediateBlocks[incoming];
          JLM_ASSERT(intermediate != nullptr);

          intermediate->append_last(
              ThreeAddressCodeBuilder::createAssignment(phitac->operand(n), variable));
        }

        // In the assignment block, store the variable into the result of the undef operation
        ass_block->append_last(
            ThreeAddressCodeBuilder::createAssignment(variable, undef->result(0)));

        // Remove the phi three address code
        tacs.drop_first();
      }
    }
  };

  auto phi_blocks = collect_phi_blocks(cfg);
  eliminate_phis(cfg, phi_blocks);
}

}
