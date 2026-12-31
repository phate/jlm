/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/MatchOperation.hpp>
#include <jlm/llvm/opt/NodeNormalizations.hpp>
#include <jlm/rvsdg/graph.hpp>
#include <jlm/rvsdg/NodeNormalization.hpp>
#include <jlm/rvsdg/view.hpp>

namespace jlm::llvm
{

TEST(NodeNormalizationsTests, tryFoldMatchConstant)
{
  using namespace jlm::rvsdg;

  // Arrange
  Graph graph;
  auto & zeroNode = IntegerConstantOperation::createNode(
      graph.GetRootRegion(),
      IntegerValueRepresentation(32, 0));
  auto & matchNode1 = MatchOperation::CreateNode(*zeroNode.output(0), { { 0, 0 } }, 1, 2);

  auto & fourNode = IntegerConstantOperation::createNode(
      graph.GetRootRegion(),
      IntegerValueRepresentation(32, 4));
  auto & matchNode2 = MatchOperation::CreateNode(*fourNode.output(0), { { 0, 0 } }, 1, 2);

  auto & x1 = GraphExport::Create(*matchNode1.output(0), "x1");
  auto & x2 = GraphExport::Create(*matchNode2.output(0), "x2");

  view(graph, stdout);

  // Act
  ReduceNode<MatchOperation>(
      NodeNormalizations::tryFoldMatchConstant,
      dynamic_cast<SimpleNode &>(matchNode1));

  ReduceNode<MatchOperation>(
      NodeNormalizations::tryFoldMatchConstant,
      dynamic_cast<SimpleNode &>(matchNode2));

  graph.PruneNodes();

  view(graph, stdout);

  // Assert
  {
    auto [_, op] = TryGetSimpleNodeAndOptionalOp<ControlConstantOperation>(*x1.origin());
    EXPECT_TRUE(op);
    EXPECT_EQ(op->value().nalternatives(), 2u);
    EXPECT_EQ(op->value().alternative(), 0u);
  }

  {
    auto [_, op] = TryGetSimpleNodeAndOptionalOp<ControlConstantOperation>(*x2.origin());
    EXPECT_TRUE(op);
    EXPECT_EQ(op->value().nalternatives(), 2u);
    EXPECT_EQ(op->value().alternative(), 1u);
  }
}

TEST(NodeNormalizationsTests, tryFoldSExtConstant)
{
  using namespace jlm::rvsdg;

  // Arrange
  Graph graph;

  auto & zero =
      IntegerConstantOperation::createNode(graph.GetRootRegion(), IntegerValueRepresentation(1, 0));
  auto & one =
      IntegerConstantOperation::createNode(graph.GetRootRegion(), IntegerValueRepresentation(1, 1));

  auto & node1 = SExtOperation::createNode(32, *zero.output(0));
  auto & node2 = SExtOperation::createNode(32, *one.output(0));

  EXPECT_EQ(node1.input(0)->origin(), zero.output(0));
  EXPECT_EQ(node2.input(0)->origin(), one.output(0));
  EXPECT_NE(std::dynamic_pointer_cast<const IntegerType>(node1.output(0)->Type()), nullptr);
  EXPECT_NE(std::dynamic_pointer_cast<const IntegerType>(node2.output(0)->Type()), nullptr);

  auto & x1 = GraphExport::Create(*node1.output(0), "x1");
  auto & x2 = GraphExport::Create(*node2.output(0), "x2");

  view(graph, stdout);

  // Act
  ReduceNode<SExtOperation>(NodeNormalizations::tryFoldSExtConstant, node1);
  ReduceNode<SExtOperation>(NodeNormalizations::tryFoldSExtConstant, node2);

  graph.PruneNodes();

  view(graph, stdout);

  // Assert
  {
    EXPECT_NE(std::dynamic_pointer_cast<const IntegerType>(x1.origin()->Type()), nullptr);
    auto [_, op] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*x1.origin());
    ASSERT_TRUE(op);
    EXPECT_EQ(op->Representation().to_uint(), 0u);
    EXPECT_EQ(op->Representation().nbits(), 32u);
  }

  {
    EXPECT_NE(std::dynamic_pointer_cast<const IntegerType>(x2.origin()->Type()), nullptr);
    auto [_, op] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*x2.origin());
    ASSERT_TRUE(op);
    EXPECT_EQ(op->Representation().to_int(), -1);
    EXPECT_EQ(op->Representation().nbits(), 32u);
  }
}

TEST(NodeNormalizationsTests, tryFoldZExtConstant)
{
  using namespace jlm::rvsdg;

  // Arrange
  Graph graph;

  auto & zero =
      IntegerConstantOperation::createNode(graph.GetRootRegion(), IntegerValueRepresentation(1, 0));
  auto & one =
      IntegerConstantOperation::createNode(graph.GetRootRegion(), IntegerValueRepresentation(1, 1));

  auto & node1 = ZExtOperation::createNode(32, *zero.output(0));
  auto & node2 = ZExtOperation::createNode(32, *one.output(0));

  EXPECT_EQ(node1.input(0)->origin(), zero.output(0));
  EXPECT_EQ(node2.input(0)->origin(), one.output(0));
  EXPECT_NE(std::dynamic_pointer_cast<const IntegerType>(node1.output(0)->Type()), nullptr);
  EXPECT_NE(std::dynamic_pointer_cast<const IntegerType>(node2.output(0)->Type()), nullptr);

  auto & x1 = GraphExport::Create(*node1.output(0), "x1");
  auto & x2 = GraphExport::Create(*node2.output(0), "x2");

  view(graph, stdout);

  // Act
  ReduceNode<ZExtOperation>(NodeNormalizations::tryFoldZExtConstant, node1);
  ReduceNode<ZExtOperation>(NodeNormalizations::tryFoldZExtConstant, node2);

  graph.PruneNodes();

  view(graph, stdout);

  // Assert
  {
    EXPECT_NE(std::dynamic_pointer_cast<const IntegerType>(x1.origin()->Type()), nullptr);
    auto [_, op] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*x1.origin());
    ASSERT_TRUE(op);
    EXPECT_EQ(op->Representation().to_uint(), 0u);
    EXPECT_EQ(op->Representation().nbits(), 32u);
  }

  {
    EXPECT_NE(std::dynamic_pointer_cast<const IntegerType>(x2.origin()->Type()), nullptr);
    auto [_, op] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*x2.origin());
    ASSERT_TRUE(op);
    EXPECT_EQ(op->Representation().to_int(), 1);
    EXPECT_EQ(op->Representation().nbits(), 32u);
  }
}

}
