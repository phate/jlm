/*
 * Copyright 2010 2011 2012 2014 Helge Bahmann <hcb@chaoticmind.net>
 * Copyright 2014 2015 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/rvsdg/graph.hpp>
#include <jlm/rvsdg/RvsdgObserver.hpp>
#include <jlm/rvsdg/TestNodes.hpp>
#include <jlm/rvsdg/TestOperations.hpp>
#include <jlm/rvsdg/TestType.hpp>
#include <jlm/rvsdg/view.hpp>

namespace jlm::rvsdg
{

namespace
{

class GraphRecordingObserver final : public RvsdgObserver
{
public:
  ~GraphRecordingObserver() noexcept override = default;

  explicit GraphRecordingObserver(const Graph & graph)
      : RvsdgObserver(graph)
  {}

  void
  onInputDestroy(Input * input) override
  {
    destroyedInputIndices_.push_back(input->index());
  }

  const std::vector<size_t> &
  destroyedInputIndices() const noexcept
  {
    return destroyedInputIndices_;
  }

  void
  onNodeCreate(Node * node) override
  {
    createNodes_.push_back(node->GetNodeId());
  }

  const std::vector<Node::Id> &
  createdNodes() const noexcept
  {
    return createNodes_;
  }

  void
  onNodeDestroy(Node * node) override
  {
    destroyedNodes_.push_back(node->GetNodeId());
  }

  const std::vector<Node::Id> &
  destroyedNodes() const noexcept
  {
    return destroyedNodes_;
  }

  void
  onInputCreate(Input * input) override
  {
    createdInputIndices_.push_back(input->index());
  }

  const std::vector<size_t> &
  createdInputIndices() const noexcept
  {
    return createdInputIndices_;
  }

  void
  onInputChange(Input * input, Output *, Output *) override
  {
    changedInputIndices_.push_back(input->index());
  }

  const std::vector<size_t> &
  changedInputIndices() const noexcept
  {
    return changedInputIndices_;
  }

private:
  std::vector<Node::Id> createNodes_{};
  std::vector<Node::Id> destroyedNodes_{};
  std::vector<size_t> createdInputIndices_{};
  std::vector<size_t> changedInputIndices_{};
  std::vector<size_t> destroyedInputIndices_{};
};

}

static bool
region_contains_node(const jlm::rvsdg::Region * region, const jlm::rvsdg::Node * n)
{
  for (const auto & node : region->Nodes())
  {
    if (&node == n)
      return true;
  }

  return false;
}

TEST(GraphTests, ObserverNotifications)
{
  auto valueType = TestType::createValueType();

  Graph graph;
  const GraphRecordingObserver observer(graph);

  auto & import0 = GraphImport::Create(graph, valueType, "import0");
  auto & import1 = GraphImport::Create(graph, valueType, "import1");

  // Inputs created as part of a node are not reported separately. The node
  // creation notification is sent after those inputs have been created.
  auto node0 = TestOperation::createNode(&graph.GetRootRegion(), { &import0 }, { valueType });
  auto node1 = TestOperation::createNode(
      &graph.GetRootRegion(),
      { node0->output(0), &import0 },
      { valueType });
  EXPECT_EQ(observer.createdNodes(), std::vector({ node0->GetNodeId(), node1->GetNodeId() }));
  EXPECT_TRUE(observer.createdInputIndices().empty());

  // Adding a result to the existing root region is an input-create event.
  GraphExport::Create(*node1->output(0), "export");
  EXPECT_EQ(observer.createdInputIndices(), std::vector<size_t>({ 0 }));

  // Diverting and explicitly removing an existing input reports change and
  // destruction, while deleting the node itself does not report its inputs.
  node1->input(0)->divert_to(&import1);
  EXPECT_EQ(observer.changedInputIndices(), std::vector<size_t>({ 0 }));

  node1->RemoveInputs({ 0 });
  EXPECT_EQ(observer.destroyedInputIndices(), std::vector<size_t>({ 0 }));
  node1->RemoveInputs({});
  node1->RemoveInputs({ 15 });
  EXPECT_EQ(observer.destroyedInputIndices(), std::vector<size_t>({ 0 }));

  // Graph observers receive notifications originating in nested regions too.
  auto structuralNode = TestStructuralNode::create(&graph.GetRootRegion(), 1);
  auto nestedNode = TestOperation::createNode(structuralNode->subregion(0), {}, { valueType });
  EXPECT_EQ(
      observer.createdNodes(),
      std::vector({ node0->GetNodeId(),
                    node1->GetNodeId(),
                    structuralNode->GetNodeId(),
                    nestedNode->GetNodeId() }));

  auto & structuralInput = structuralNode->addInputOnly(import0);
  structuralNode->addInputOnly(import1);
  EXPECT_EQ(observer.createdInputIndices(), std::vector<size_t>({ 0, 0, 1 }));

  structuralInput.divert_to(&import1);
  EXPECT_EQ(observer.changedInputIndices(), std::vector<size_t>({ 0, 0 }));

  structuralNode->RemoveInputs({ 0 });
  EXPECT_EQ(observer.destroyedInputIndices(), std::vector<size_t>({ 0, 0 }));

  const auto nestedNodeId = nestedNode->GetNodeId();
  const auto structuralNodeId = structuralNode->GetNodeId();
  structuralNode->subregion(0)->removeNode(nestedNode);
  EXPECT_EQ(observer.destroyedNodes(), std::vector({ nestedNodeId }));

  graph.GetRootRegion().removeNode(structuralNode);
  EXPECT_EQ(observer.destroyedNodes(), std::vector({ nestedNodeId, structuralNodeId }));

  // Removing the result is reported, but empty and invalid requests are not.
  graph.GetRootRegion().RemoveResults({ 0 });
  EXPECT_EQ(observer.destroyedInputIndices(), std::vector<size_t>({ 0, 0, 0 }));
  graph.GetRootRegion().RemoveResults({});
  graph.GetRootRegion().RemoveResults({ 15 });
  EXPECT_EQ(observer.destroyedInputIndices(), std::vector<size_t>({ 0, 0, 0 }));

  graph.GetRootRegion().prune(true);
  EXPECT_EQ(observer.destroyedNodes().size(), 4u);
  EXPECT_EQ(graph.GetRootRegion().numNodes(), 0u);
  EXPECT_EQ(graph.GetRootRegion().numTopNodes(), 0u);
}

TEST(GraphTests, test_recursive_prune)
{
  using namespace jlm::rvsdg;

  auto t = TestType::createValueType();

  Graph graph;
  auto & imp = jlm::rvsdg::GraphImport::Create(graph, t, "i");

  auto n1 = TestOperation::createNode(&graph.GetRootRegion(), { &imp }, { t });
  auto n2 = TestOperation::createNode(&graph.GetRootRegion(), { &imp }, { t });

  auto n3 = TestStructuralNode::create(&graph.GetRootRegion(), 1);
  auto input0 = n3->addInputWithArguments(imp);
  auto & a1 = *n3->addArguments(t).argument[0];
  auto n4 = TestOperation::createNode(n3->subregion(0), { &a1 }, { t });
  auto n5 = TestOperation::createNode(n3->subregion(0), { &a1 }, { t });
  auto o1 = n3->addOutputWithResults({ n4->output(0) });

  auto n6 = TestStructuralNode::create(n3->subregion(0), 1);

  GraphExport::Create(*n2->output(0), "n2");
  GraphExport::Create(*o1.output, "n3");

  jlm::rvsdg::view(&graph.GetRootRegion(), stdout);
  graph.PruneNodes();
  jlm::rvsdg::view(&graph.GetRootRegion(), stdout);

  EXPECT_FALSE(region_contains_node(&graph.GetRootRegion(), n1));
  EXPECT_TRUE(region_contains_node(&graph.GetRootRegion(), n2));
  EXPECT_TRUE(region_contains_node(&graph.GetRootRegion(), n3));
  EXPECT_TRUE(region_contains_node(n3->subregion(0), n4));
  EXPECT_FALSE(region_contains_node(n3->subregion(0), n5));
  EXPECT_FALSE(region_contains_node(n3->subregion(0), n6));
}

TEST(GraphTests, test_empty_graph_pruning)
{
  jlm::rvsdg::Graph graph;

  jlm::rvsdg::view(&graph.GetRootRegion(), stdout);

  graph.PruneNodes();

  EXPECT_EQ(graph.GetRootRegion().numNodes(), 0u);

  jlm::rvsdg::view(&graph.GetRootRegion(), stdout);
}

TEST(GraphTests, test_prune_replace)
{
  using namespace jlm::rvsdg;

  auto type = TestType::createValueType();

  Graph graph;
  auto n1 = TestOperation::createNode(&graph.GetRootRegion(), {}, { type });
  auto n2 = TestOperation::createNode(&graph.GetRootRegion(), { n1->output(0) }, { type });
  auto n3 = TestOperation::createNode(&graph.GetRootRegion(), { n2->output(0) }, { type });

  GraphExport::Create(*n2->output(0), "n2");
  GraphExport::Create(*n3->output(0), "n3");

  auto n4 = TestOperation::createNode(&graph.GetRootRegion(), { n1->output(0) }, { type });

  n2->output(0)->divert_users(n4->output(0));
  EXPECT_EQ(n2->output(0)->nusers(), 0u);

  graph.PruneNodes();

  EXPECT_FALSE(region_contains_node(&graph.GetRootRegion(), n2));
}

TEST(GraphTests, Copy)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto valueType = TestType::createValueType();

  Graph graph;
  auto & argument = jlm::rvsdg::GraphImport::Create(graph, valueType, "import");
  auto node = TestOperation::createNode(&graph.GetRootRegion(), { &argument }, { valueType });
  GraphExport::Create(*node->output(0), "export");

  // Act
  auto newGraph = graph.Copy();

  // Assert
  EXPECT_EQ(newGraph->GetRootRegion().narguments(), 1u);
  auto copiedArgument = newGraph->GetRootRegion().argument(0);
  EXPECT_TRUE(is<jlm::rvsdg::GraphImport>(copiedArgument));

  EXPECT_EQ(newGraph->GetRootRegion().numNodes(), 1u);
  auto copiedNode = newGraph->GetRootRegion().Nodes().begin().ptr();
  EXPECT_EQ(copiedNode->ninputs() == 1 && copiedNode->noutputs(), 1u);
  EXPECT_EQ(copiedNode->input(0)->origin(), copiedArgument);

  EXPECT_EQ(newGraph->GetRootRegion().nresults(), 1u);
  auto copiedResult = newGraph->GetRootRegion().result(0);
  EXPECT_TRUE(is<jlm::rvsdg::GraphExport>(*copiedResult));
  EXPECT_EQ(copiedResult->origin(), copiedNode->output(0));
}

}
