/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/MatchOperation.hpp>
#include <jlm/rvsdg/graph.hpp>
#include <jlm/rvsdg/NodeNormalization.hpp>
#include <jlm/rvsdg/view.hpp>

namespace jlm::llvm
{

TEST(MatchOperationTests, usesIntegerTypeForPredicate)
{
  rvsdg::Graph graph;
  auto & bitConstant =
      IntegerConstantOperation::createNode(graph.GetRootRegion(), IntegerValueRepresentation(8, 5));
  auto & integerNode =
      BitToIntegerTypeOperation::createNode(*bitConstant.output(0), IntegerType::create(8));

  auto & matchNode = MatchOperation::CreateNode(*integerNode.output(0), { { 5, 1 } }, 0, 2);
  const auto [node, matchOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<MatchOperation>(*matchNode.output(0));

  ASSERT_NE(node, nullptr);
  ASSERT_NE(matchOperation, nullptr);
  EXPECT_EQ(matchOperation->integerType(), IntegerType::create(8));
  EXPECT_EQ(matchOperation->alternative(5), 1u);
  EXPECT_EQ(matchOperation->alternative(4), 0u);
}

TEST(MatchOperationTests, convertsBitTypePredicateToIntegerType)
{
  rvsdg::Graph graph;
  auto & bitConstant =
      IntegerConstantOperation::createNode(graph.GetRootRegion(), IntegerValueRepresentation(8, 5));
  auto & bitValue =
      IntegerToBitTypeOperation::createNode(*bitConstant.output(0), rvsdg::BitType::Create(8));

  auto & matchNode = MatchOperation::CreateNode(*bitValue.output(0), { { 5, 1 } }, 0, 2);
  const auto [conversionNode, conversionOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<BitToIntegerTypeOperation>(
          *matchNode.input(0)->origin());

  ASSERT_NE(conversionNode, nullptr);
  ASSERT_NE(conversionOperation, nullptr);
  EXPECT_EQ(conversionOperation->getIntegerType(), IntegerType::create(8));
  EXPECT_EQ(*matchNode.input(0)->origin()->Type(), *IntegerType::create(8));
}

TEST(MatchOperationTests, foldConstants)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  Graph graph;
  auto bitType32 = BitType::Create(32);

  auto & zeroNode = IntegerConstantOperation::createNode(
      graph.GetRootRegion(),
      IntegerValueRepresentation(32, 0));
  auto & matchNode1 =
      jlm::llvm::MatchOperation::CreateNode(*zeroNode.output(0), { { 0, 0 } }, 1, 2);

  auto & fourNode = IntegerConstantOperation::createNode(
      graph.GetRootRegion(),
      IntegerValueRepresentation(32, 4));
  auto & matchNode2 =
      jlm::llvm::MatchOperation::CreateNode(*fourNode.output(0), { { 0, 0 } }, 1, 2);

  auto & x1 = GraphExport::Create(*matchNode1.output(0), "x1");
  auto & x2 = GraphExport::Create(*matchNode2.output(0), "x2");

  view(graph, stdout);

  // Act
  ReduceNode<MatchOperation>(MatchOperation::foldConstant, dynamic_cast<SimpleNode &>(matchNode1));

  ReduceNode<MatchOperation>(MatchOperation::foldConstant, dynamic_cast<SimpleNode &>(matchNode2));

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

}
