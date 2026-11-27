/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/MatchOperation.hpp>
#include <jlm/rvsdg/NodeNormalization.hpp>
#include <jlm/rvsdg/graph.hpp>

namespace jlm::llvm
{

TEST(MatchOperationTests, usesIntegerTypeForPredicate)
{
  rvsdg::Graph graph;
  auto & bitConstant = IntegerConstantOperation::Create(
      graph.GetRootRegion(),
      IntegerValueRepresentation(8, 5));
  auto & integerNode = BitToIntegerTypeOperation::createNode(
      *bitConstant.output(0),
      IntegerType::create(8));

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
  auto & bitConstant = IntegerConstantOperation::Create(
      graph.GetRootRegion(),
      IntegerValueRepresentation(8, 5));

  auto & matchNode = MatchOperation::CreateNode(*bitConstant.output(0), { { 5, 1 } }, 0, 2);
  const auto [conversionNode, conversionOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<BitToIntegerTypeOperation>(
          *matchNode.input(0)->origin());

  ASSERT_NE(conversionNode, nullptr);
  ASSERT_NE(conversionOperation, nullptr);
  EXPECT_EQ(conversionOperation->getIntegerType(), IntegerType::create(8));
  EXPECT_EQ(*matchNode.input(0)->origin()->Type(), *IntegerType::create(8));
}

}