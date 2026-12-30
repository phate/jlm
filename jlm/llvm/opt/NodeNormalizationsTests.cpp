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

TEST(NodeNormalizationsTests, tryFoldMatchConstant)
{
  using namespace jlm::llvm;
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
