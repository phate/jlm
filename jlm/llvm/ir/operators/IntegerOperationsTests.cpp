/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/rvsdg/NodeNormalization.hpp>
#include <jlm/rvsdg/TestNodes.hpp>
#include <jlm/rvsdg/view.hpp>

namespace jlm::llvm
{

namespace
{
struct FoldConstantsTestInput
{
  std::int64_t c1;
  std::uint64_t numBitsC1;

  std::int64_t c2;
  std::uint64_t numBitsC2;

  std::int64_t expected;
  std::int64_t numBitsExpected;
};
}

template<typename Operation>
static void
TestFoldConstants(const FoldConstantsTestInput & input)
{
  using namespace jlm::rvsdg;

  // Arrange
  Graph graph;

  auto & c1 = IntegerConstantOperation::createNode(
      graph.GetRootRegion(),
      IntegerValueRepresentation(input.numBitsC1, input.c1));
  auto & c2 = IntegerConstantOperation::createNode(
      graph.GetRootRegion(),
      IntegerValueRepresentation(input.numBitsC2, input.c2));

  auto & node1 = Operation::createNode(32, *c1.output(0), *c2.output(0));

  auto & x1 = GraphExport::Create(*node1.output(0), "x1");

  view(graph, stdout);

  // Act
  auto operationNode = dynamic_cast<SimpleNode *>(&node1);
  if (is<IntegerToBitTypeOperation>(operationNode->GetOperation()))
    operationNode = TryGetOwnerNode<SimpleNode>(*node1.input(0)->origin());
  ASSERT_NE(operationNode, nullptr);
  ReduceNode<Operation>(Operation::foldConstants, *operationNode);

  graph.PruneNodes();

  view(graph, stdout);

  // Assert
  {
    auto origin = x1.origin();
    while (const auto conversionNode = TryGetOwnerNode<SimpleNode>(*origin))
    {
      if (!is<IntegerToBitTypeOperation>(conversionNode->GetOperation())
          && !is<BitToIntegerTypeOperation>(conversionNode->GetOperation()))
        break;
      origin = conversionNode->input(0)->origin();
    }
    auto [_, op] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*origin);
    EXPECT_TRUE(op);
    EXPECT_EQ(op->Representation().to_int(), input.expected);
    EXPECT_EQ(op->Representation().nbits(), static_cast<size_t>(input.numBitsExpected));
  }
}

template<typename Operation>
static void
TestIntegerBinaryCreatorUsesNativeTypes(const std::size_t resultBits = 32)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto & lhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 6);
  auto & rhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 2);

  auto & operation = Operation::createNode(32, *lhs.output(0), *rhs.output(0));

  EXPECT_EQ(operation.input(0)->origin(), lhs.output(0));
  EXPECT_EQ(operation.input(1)->origin(), rhs.output(0));
  const auto resultType = std::dynamic_pointer_cast<const IntegerType>(operation.output(0)->Type());
  ASSERT_NE(resultType, nullptr);
  EXPECT_EQ(resultType->numBits(), resultBits);

  auto & bitInput = GraphImport::Create(graph, BitType::Create(32), "legacy");
  EXPECT_ANY_THROW(Operation::createNode(32, bitInput, *rhs.output(0)));
}

template<typename Operation>
static void
testNormalizeIdenticalOperands(const std::uint64_t expected)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto iType = BitType::Create(32);

  Graph graph;

  auto & i0 = GraphImport::Create(graph, iType, "i0");
  auto & i1 = GraphImport::Create(graph, iType, "i1");

  auto & node1 = createIntegerBinaryNodeWithBitInputBridges<Operation>(32, 1, i0, i0);
  auto & node2 = createIntegerBinaryNodeWithBitInputBridges<Operation>(32, 1, i0, i1);

  auto & x1 = GraphExport::Create(*node1.output(0), "x1");
  auto & x2 = GraphExport::Create(*node2.output(0), "x2");

  // Act
  auto unwrapOperation = [](rvsdg::Node & node)
  {
    auto * operationNode = dynamic_cast<SimpleNode *>(&node);
    if (is<IntegerToBitTypeOperation>(operationNode->GetOperation()))
      operationNode = TryGetOwnerNode<SimpleNode>(*node.input(0)->origin());
    return operationNode;
  };
  auto * node1Operation = unwrapOperation(node1);
  auto * node2Operation = unwrapOperation(node2);
  ReduceNode<Operation>(Operation::normalizeIdenticalOperands, *node1Operation);
  ReduceNode<Operation>(Operation::normalizeIdenticalOperands, *node2Operation);

  graph.PruneNodes();

  // Assert
  {
    auto origin = x1.origin();
    while (const auto conversionNode = TryGetOwnerNode<SimpleNode>(*origin))
    {
      if (!is<IntegerToBitTypeOperation>(conversionNode->GetOperation())
          && !is<BitToIntegerTypeOperation>(conversionNode->GetOperation()))
        break;
      origin = conversionNode->input(0)->origin();
    }
    auto [_, op] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*origin);
    EXPECT_TRUE(op);
    EXPECT_EQ(op->Representation().nbits(), 1u);
    EXPECT_EQ(op->Representation().to_uint(), expected);
  }

  {
    auto origin = x2.origin();
    while (const auto conversionNode = TryGetOwnerNode<SimpleNode>(*origin))
    {
      if (!is<IntegerToBitTypeOperation>(conversionNode->GetOperation())
          && !is<BitToIntegerTypeOperation>(conversionNode->GetOperation()))
        break;
      origin = conversionNode->input(0)->origin();
    }
    auto [node, op] = TryGetSimpleNodeAndOptionalOp<Operation>(*origin);
    EXPECT_TRUE(op);
    EXPECT_EQ(node, node2Operation);
  }
}

TEST(IntegerEqOperationTest, foldConstants)
{
  TestFoldConstants<IntegerEqOperation>({ 4, 32, 4, 32, -1, 1 });
  TestFoldConstants<IntegerEqOperation>({ 4, 32, -4, 32, 0, 1 });
}

TEST(IntegerEqOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerEqOperation>(1);
}

TEST(IntegerNeOperationTest, foldConstants)
{
  TestFoldConstants<IntegerNeOperation>({ 4, 32, 4, 32, 0, 1 });
  TestFoldConstants<IntegerNeOperation>({ 4, 32, -4, 32, -1, 1 });
}

TEST(IntegerNeOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerNeOperation>(1);
}

TEST(IntegerSgeOperationTest, foldConstants)
{
  TestFoldConstants<IntegerSgeOperation>({ 4, 32, 4, 32, -1, 1 });
  TestFoldConstants<IntegerSgeOperation>({ 4, 32, -4, 32, -1, 1 });
}

TEST(IntegerSgeOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerSgeOperation>(1);
}

TEST(IntegerSgtOperationTest, foldConstants)
{
  TestFoldConstants<IntegerSgtOperation>({ 4, 32, 4, 32, 0, 1 });
  TestFoldConstants<IntegerSgtOperation>({ 4, 32, -4, 32, -1, 1 });
}

TEST(IntegerSgtOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerSgtOperation>(1);
}

TEST(IntegerSleOperationTest, foldConstants)
{
  TestFoldConstants<IntegerSleOperation>({ 4, 32, 4, 32, -1, 1 });
  TestFoldConstants<IntegerSleOperation>({ 4, 32, -4, 32, 0, 1 });
}

TEST(IntegerSleOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerSleOperation>(1);
}

TEST(IntegerSltOperationTest, foldConstants)
{
  TestFoldConstants<IntegerSltOperation>({ 4, 32, 4, 32, 0, 1 });
  TestFoldConstants<IntegerSltOperation>({ 4, 32, -4, 32, 0, 1 });
}

TEST(IntegerSltOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerSltOperation>(1);
}

TEST(IntegerUgeOperationTest, foldConstants)
{
  TestFoldConstants<IntegerUgeOperation>({ 4, 32, 4, 32, -1, 1 });
  TestFoldConstants<IntegerUgeOperation>({ 4, 32, -4, 32, 0, 1 });
}

TEST(IntegerUgeOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerUgeOperation>(1);
}

TEST(IntegerUgtOperationTest, foldConstants)
{
  TestFoldConstants<IntegerUgtOperation>({ 4, 32, 4, 32, 0, 1 });
  TestFoldConstants<IntegerUgtOperation>({ 4, 32, -4, 32, 0, 1 });
}

TEST(IntegerUgtOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerUgtOperation>(1);
}

TEST(IntegerUleOperationTest, foldConstants)
{
  TestFoldConstants<IntegerUleOperation>({ 4, 32, 4, 32, -1, 1 });
  TestFoldConstants<IntegerUleOperation>({ 4, 32, -4, 32, -1, 1 });
}

TEST(IntegerUleOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerUleOperation>(1);
}

TEST(IntegerUltOperationTest, foldConstants)
{
  TestFoldConstants<IntegerUltOperation>({ 4, 32, 4, 32, 0, 1 });
  TestFoldConstants<IntegerUltOperation>({ 4, 32, -4, 32, -1, 1 });
}

TEST(IntegerUltOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerUltOperation>(1);
}

TEST(IntegerOrOperationTest, foldConstants)
{
  TestFoldConstants<IntegerOrOperation>({ 4, 32, 4, 32, 4, 32 });
  TestFoldConstants<IntegerOrOperation>({ 0, 32, -1, 32, -1, 32 });
  TestFoldConstants<IntegerOrOperation>({ 1, 32, 2, 32, 3, 32 });
}

TEST(IntegerOrOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerOrOperation>();
}

TEST(IntegerOrOperationTest, normalizeIdempotent)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto i32Type = BitType::Create(32);

  Graph graph;

  auto & i0 = GraphImport::Create(graph, i32Type, "i0");

  auto & zeroNode = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 0);
  auto & oneNode = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 1);

  auto & subNode1 =
      createIntegerBinaryNodeWithBitBridges<IntegerOrOperation>(32, i0, *zeroNode.output(0));
  auto & subNode2 =
      createIntegerBinaryNodeWithBitBridges<IntegerOrOperation>(32, *zeroNode.output(0), i0);
  auto & subNode3 =
      createIntegerBinaryNodeWithBitBridges<IntegerOrOperation>(32, i0, *oneNode.output(0));
  auto & subNode4 =
      createIntegerBinaryNodeWithBitBridges<IntegerOrOperation>(32, *oneNode.output(0), i0);

  auto & x1 = GraphExport::Create(*subNode1.output(0), "x1");
  auto & x2 = GraphExport::Create(*subNode2.output(0), "x2");
  auto & x3 = GraphExport::Create(*subNode3.output(0), "x3");
  auto & x4 = GraphExport::Create(*subNode4.output(0), "x4");

  // Act
  auto unwrapOperation = [](rvsdg::Node & node) -> rvsdg::SimpleNode &
  {
    auto * operationNode = dynamic_cast<SimpleNode *>(&node);
    if (is<IntegerToBitTypeOperation>(operationNode->GetOperation()))
      operationNode = TryGetOwnerNode<SimpleNode>(*node.input(0)->origin());
    return *operationNode;
  };
  ReduceNode<IntegerOrOperation>(
      IntegerOrOperation::normalizeIdempotent,
      unwrapOperation(subNode1));
  ReduceNode<IntegerOrOperation>(
      IntegerOrOperation::normalizeIdempotent,
      unwrapOperation(subNode2));
  ReduceNode<IntegerOrOperation>(
      IntegerOrOperation::normalizeIdempotent,
      unwrapOperation(subNode3));
  ReduceNode<IntegerOrOperation>(
      IntegerOrOperation::normalizeIdempotent,
      unwrapOperation(subNode4));

  graph.PruneNodes();

  view(graph, stdout);

  // Assert
  auto unwrapConversion = [](rvsdg::Output * origin)
  {
    while (auto conversionNode = TryGetOwnerNode<SimpleNode>(*origin))
    {
      if (!is<IntegerToBitTypeOperation>(conversionNode->GetOperation())
          && !is<BitToIntegerTypeOperation>(conversionNode->GetOperation()))
        break;
      origin = conversionNode->input(0)->origin();
    }
    return origin;
  };
  EXPECT_EQ(unwrapConversion(x1.origin()), &i0);
  EXPECT_EQ(unwrapConversion(x2.origin()), &i0);
  EXPECT_EQ(x3.origin(), subNode3.output(0));
  EXPECT_EQ(x4.origin(), subNode4.output(0));
}

TEST(IntegerAndOperationTest, foldConstants)
{
  TestFoldConstants<IntegerAndOperation>({ 4, 32, 4, 32, 4, 32 });
  TestFoldConstants<IntegerAndOperation>({ 0, 32, -1, 32, 0, 32 });
}

TEST(IntegerAndOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerAndOperation>();
}

TEST(IntegerXorOperationTest, foldConstants)
{
  TestFoldConstants<IntegerXorOperation>({ 4, 32, 4, 32, 0, 32 });
  TestFoldConstants<IntegerXorOperation>({ 0, 32, -1, 32, -1, 32 });
}

TEST(IntegerXorOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerXorOperation>();
}

TEST(IntegerAddOperationTest, foldConstants)
{
  TestFoldConstants<IntegerAddOperation>({ 12, 32, 7, 32, 19, 32 });
  TestFoldConstants<IntegerAddOperation>({ -1, 32, 2, 32, 1, 32 });
}

TEST(IntegerAddOperationTest, createNodeUsesNativeIntegerTypes)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto & lhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 1);
  auto & rhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 2);

  auto & addNode = IntegerAddOperation::createNode(32, *lhs.output(0), *rhs.output(0));

  EXPECT_EQ(addNode.input(0)->origin(), lhs.output(0));
  EXPECT_EQ(addNode.input(1)->origin(), rhs.output(0));
  const auto resultType = std::dynamic_pointer_cast<const IntegerType>(addNode.output(0)->Type());
  ASSERT_NE(resultType, nullptr);
  EXPECT_EQ(resultType->numBits(), 32);

  auto & bitInput = GraphImport::Create(graph, BitType::Create(32), "legacy");
  EXPECT_ANY_THROW(IntegerAddOperation::createNode(32, bitInput, *rhs.output(0)));
}

TEST(IntegerSubOperationTest, foldConstants)
{
  TestFoldConstants<IntegerSubOperation>({ 12, 32, 7, 32, 5, 32 });
  TestFoldConstants<IntegerSubOperation>({ 0, 32, 1, 32, -1, 32 });
}

TEST(IntegerSubOperationTest, createNodeUsesNativeIntegerTypes)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto & lhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 7);
  auto & rhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 2);

  auto & subNode = IntegerSubOperation::createNode(32, *lhs.output(0), *rhs.output(0));

  EXPECT_EQ(subNode.input(0)->origin(), lhs.output(0));
  EXPECT_EQ(subNode.input(1)->origin(), rhs.output(0));
  const auto resultType = std::dynamic_pointer_cast<const IntegerType>(subNode.output(0)->Type());
  ASSERT_NE(resultType, nullptr);
  EXPECT_EQ(resultType->numBits(), 32);

  auto & bitInput = GraphImport::Create(graph, BitType::Create(32), "legacy");
  EXPECT_ANY_THROW(IntegerSubOperation::createNode(32, bitInput, *rhs.output(0)));
}

TEST(IntegerMulOperationTest, foldConstants)
{
  TestFoldConstants<IntegerMulOperation>({ 6, 32, 7, 32, 42, 32 });
  TestFoldConstants<IntegerMulOperation>({ -6, 32, 7, 32, -42, 32 });
}

TEST(IntegerMulOperationTest, createNodeUsesNativeIntegerTypes)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto & lhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 6);
  auto & rhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 7);

  auto & mulNode = IntegerMulOperation::createNode(32, *lhs.output(0), *rhs.output(0));

  EXPECT_EQ(mulNode.input(0)->origin(), lhs.output(0));
  EXPECT_EQ(mulNode.input(1)->origin(), rhs.output(0));
  const auto resultType = std::dynamic_pointer_cast<const IntegerType>(mulNode.output(0)->Type());
  ASSERT_NE(resultType, nullptr);
  EXPECT_EQ(resultType->numBits(), 32);

  auto & bitInput = GraphImport::Create(graph, BitType::Create(32), "legacy");
  EXPECT_ANY_THROW(IntegerMulOperation::createNode(32, bitInput, *rhs.output(0)));
}

TEST(IntegerSDivOperationTest, foldConstants)
{
  TestFoldConstants<IntegerSDivOperation>({ -13, 32, 3, 32, -4, 32 });
  TestFoldConstants<IntegerSDivOperation>({ 13, 32, -3, 32, -4, 32 });
}

TEST(IntegerSDivOperationTest, createNodeUsesNativeIntegerTypes)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto & lhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, -12);
  auto & rhs = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 3);

  auto & divNode = IntegerSDivOperation::createNode(32, *lhs.output(0), *rhs.output(0));

  EXPECT_EQ(divNode.input(0)->origin(), lhs.output(0));
  EXPECT_EQ(divNode.input(1)->origin(), rhs.output(0));
  const auto resultType = std::dynamic_pointer_cast<const IntegerType>(divNode.output(0)->Type());
  ASSERT_NE(resultType, nullptr);
  EXPECT_EQ(resultType->numBits(), 32);

  auto & bitInput = GraphImport::Create(graph, BitType::Create(32), "legacy");
  EXPECT_ANY_THROW(IntegerSDivOperation::createNode(32, bitInput, *rhs.output(0)));
}

TEST(IntegerUDivOperationTest, foldConstants)
{
  TestFoldConstants<IntegerUDivOperation>({ 13, 32, 3, 32, 4, 32 });
  TestFoldConstants<IntegerUDivOperation>({ -1, 32, 2, 32, 2147483647, 32 });
}

TEST(IntegerUDivOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerUDivOperation>();
}

TEST(IntegerSRemOperationTest, foldConstants)
{
  TestFoldConstants<IntegerSRemOperation>({ -13, 32, 3, 32, -1, 32 });
  TestFoldConstants<IntegerSRemOperation>({ 13, 32, -3, 32, 1, 32 });
}

TEST(IntegerSRemOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerSRemOperation>();
}

TEST(IntegerURemOperationTest, foldConstants)
{
  TestFoldConstants<IntegerURemOperation>({ 13, 32, 3, 32, 1, 32 });
  TestFoldConstants<IntegerURemOperation>({ -1, 32, 10, 32, 5, 32 });
}

TEST(IntegerURemOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerURemOperation>();
}

TEST(IntegerAShrOperationTest, foldConstants)
{
  TestFoldConstants<IntegerAShrOperation>({ -0x10, 32, 2, 32, -0x4, 32 });
  TestFoldConstants<IntegerAShrOperation>({ 0x10, 32, 2, 32, 0x4, 32 });
}

TEST(IntegerAShrOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerAShrOperation>();
}

TEST(IntegerShlOperationTest, foldConstants)
{
  TestFoldConstants<IntegerShlOperation>({ 0x3, 32, 2, 32, 0xc, 32 });
  TestFoldConstants<IntegerShlOperation>({ 0x400, 32, 2, 32, 0x1000, 32 });
}

TEST(IntegerShlOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerShlOperation>();
}

TEST(IntegerShlOperationTest, foldWideShiftAmount)
{
  using namespace jlm::rvsdg;
  Graph graph;
  auto & region = graph.GetRootRegion();
  auto & value = IntegerConstantOperation::createNode(region, 128, 1);
  auto amount = IntegerValueRepresentation(128, 1).shl(100);
  auto & shift = IntegerConstantOperation::createNode(region, amount);
  auto & node = IntegerShlOperation::createNode(128, *value.output(0), *shift.output(0));
  auto * operationNode = TryGetOwnerNode<SimpleNode>(*node.input(0)->origin());
  auto result = IntegerShlOperation::foldConstants(
      static_cast<const IntegerShlOperation &>(operationNode->GetOperation()),
      { value.output(0), shift.output(0) });
  ASSERT_TRUE(result);
  auto [_, operation] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*result->at(0));
  ASSERT_TRUE(operation);
  EXPECT_EQ(operation->Representation(), IntegerValueRepresentation(128, 0));
}

TEST(IntegerLShrOperationTest, foldConstants)
{
  TestFoldConstants<IntegerLShrOperation>({ -0x1, 32, 2, 32, 0x3fffffff, 32 });
  TestFoldConstants<IntegerLShrOperation>({ 0x10, 32, 2, 32, 0x4, 32 });
}

TEST(IntegerLShrOperationTest, createNodeUsesNativeIntegerTypes)
{
  TestIntegerBinaryCreatorUsesNativeTypes<IntegerLShrOperation>();
}

TEST(IntegerSubOperationTests, normalizeAdditiveInverse)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto i32Type = BitType::Create(32);

  Graph graph;

  auto & i0 = GraphImport::Create(graph, i32Type, "i0");

  auto structuralNode = TestStructuralNode::create(&graph.GetRootRegion(), 1);
  auto inputVar = structuralNode->addInputWithArguments(i0);

  auto & subNode = createIntegerBinaryNodeWithBitBridges<IntegerSubOperation>(
      32,
      *inputVar.argument[0],
      *inputVar.argument[0]);

  auto outputVar = structuralNode->addOutputWithResults({ subNode.output(0) });

  GraphExport::Create(*outputVar.output, "x0");

  // Act
  auto * operationNode = TryGetOwnerNode<SimpleNode>(*subNode.input(0)->origin());
  ReduceNode<IntegerSubOperation>(IntegerSubOperation::normalizeAdditiveInverse, *operationNode);

  graph.PruneNodes();

  view(graph, stdout);

  // Assert
  {
    auto * origin = outputVar.result[0]->origin();
    while (auto conversionNode = TryGetOwnerNode<SimpleNode>(*origin))
    {
      if (!is<IntegerToBitTypeOperation>(conversionNode->GetOperation())
          && !is<BitToIntegerTypeOperation>(conversionNode->GetOperation()))
        break;
      origin = conversionNode->input(0)->origin();
    }
    auto [_, op] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*origin);
    ASSERT_TRUE(op);
    EXPECT_EQ(op->Representation().to_int(), 0u);
    EXPECT_EQ(op->Representation().nbits(), 32u);
  }
}

TEST(IntegerEqOperationTests, normalizeIdenticalOperands)
{
  testNormalizeIdenticalOperands<IntegerEqOperation>(1);
}

TEST(IntegerNeOperationTests, normalizeIdenticalOperands)
{
  testNormalizeIdenticalOperands<IntegerNeOperation>(0);
}

TEST(IntegerSgeOperationTests, normalizeIdenticalOperands)
{
  testNormalizeIdenticalOperands<IntegerSgeOperation>(1);
}

TEST(IntegerSgtOperationTests, normalizeIdenticalOperands)
{
  testNormalizeIdenticalOperands<IntegerSgtOperation>(0);
}

TEST(IntegerSleOperationTests, normalizeIdenticalOperands)
{
  testNormalizeIdenticalOperands<IntegerSleOperation>(1);
}

TEST(IntegerSltOperationTests, normalizeIdenticalOperands)
{
  testNormalizeIdenticalOperands<IntegerSltOperation>(0);
}

TEST(IntegerUgeOperationTests, normalizeIdenticalOperands)
{
  testNormalizeIdenticalOperands<IntegerUgeOperation>(1);
}

TEST(IntegerUgtOperationTests, normalizeIdenticalOperands)
{
  testNormalizeIdenticalOperands<IntegerUgtOperation>(0);
}

TEST(IntegerUltOperationTests, normalizeIdenticalOperands)
{
  testNormalizeIdenticalOperands<IntegerUltOperation>(0);
}

}
