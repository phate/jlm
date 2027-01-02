/*
 * Copyright 2024 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/StdLibIntrinsicOperations.hpp>
#include <jlm/rvsdg/TestOperations.hpp>
#include <jlm/rvsdg/TestType.hpp>

TEST(StdLibIntrinsicOperationsTests, memcpyOperationEqualityTest)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto valueType = jlm::rvsdg::TestType::createValueType();
  auto integer32Type = IntegerType::create(32);
  auto integer64Type = IntegerType::create(64);

  MemCpyNonVolatileOperation operation1(integer32Type, 1);
  MemCpyNonVolatileOperation operation2(integer64Type, 4);
  TestOperation operation3({ valueType }, { valueType });

  // Act & Assert
  EXPECT_EQ(operation1, operation1);
  EXPECT_NE(operation1, operation2); // length type differs
  EXPECT_NE(operation1, operation3); // number of memory states differs
}

TEST(StdLibIntrinsicOperationsTests, memcpyAccessorsTest)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto integer32Type = IntegerType::create(32);
  auto memStateType = jlm::llvm::MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & address1 = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address1");
  auto & address2 = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address2");
  auto & memState = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState");
  auto & length = jlm::rvsdg::GraphImport::Create(graph, integer32Type, "length");

  auto & memCpy = jlm::rvsdg::CreateOpNode<MemCpyNonVolatileOperation>(
      { &address1, &address2, &length, &memState },
      integer32Type,
      1);

  // Act & Assert
  EXPECT_EQ(MemCpyOperation::destinationInput(memCpy).origin(), &address1);
  EXPECT_EQ(MemCpyOperation::sourceInput(memCpy).origin(), &address2);
  EXPECT_EQ(MemCpyOperation::countInput(memCpy).origin(), &length);
}

TEST(StdLibIntrinsicOperationsTests, memcpyMapMemoryStateInputToOutput)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & address1 = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address1");
  auto & address2 = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address2");
  auto & ioState = jlm::rvsdg::GraphImport::Create(graph, ioStateType, "ioState");
  auto & memState1 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState1");
  auto & memState2 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState2");
  auto & length = jlm::rvsdg::GraphImport::Create(graph, IntegerType::create(32), "length");

  auto & memCpyNonVolatile = MemCpyNonVolatileOperation::createNode(
      address1,
      address2,
      length,
      { &memState1, &memState2 });

  auto & memCpyVolatile = MemCpyVolatileOperation::CreateNode(
      address1,
      address2,
      length,
      ioState,
      { &memState1, &memState2 });

  // Act & Assert
  EXPECT_EQ(
      &MemCpyOperation::mapMemoryStateInputToOutput(*memCpyNonVolatile.input(3)),
      memCpyNonVolatile.output(0));
  EXPECT_EQ(
      &MemCpyOperation::mapMemoryStateInputToOutput(*memCpyNonVolatile.input(4)),
      memCpyNonVolatile.output(1));

  EXPECT_EQ(
      &MemCpyOperation::mapMemoryStateInputToOutput(*memCpyVolatile.input(4)),
      memCpyVolatile.output(1));
  EXPECT_EQ(
      &MemCpyOperation::mapMemoryStateInputToOutput(*memCpyVolatile.input(5)),
      memCpyVolatile.output(2));
}

TEST(StdLibIntrinsicOperationsTests, memcpyMapMemoryStateOutputToInput)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & address1 = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address1");
  auto & address2 = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address2");
  auto & ioState = jlm::rvsdg::GraphImport::Create(graph, ioStateType, "ioState");
  auto & memState1 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState1");
  auto & memState2 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState2");
  auto & length = jlm::rvsdg::GraphImport::Create(graph, IntegerType::create(32), "length");

  auto & memCpyNonVolatile = MemCpyNonVolatileOperation::createNode(
      address1,
      address2,
      length,
      { &memState1, &memState2 });

  auto & memCpyVolatile = MemCpyVolatileOperation::CreateNode(
      address1,
      address2,
      length,
      ioState,
      { &memState1, &memState2 });

  // Act & Assert
  EXPECT_EQ(
      MemCpyOperation::mapMemoryStateOutputToInput(*memCpyNonVolatile.output(0)).origin(),
      &memState1);
  EXPECT_EQ(
      MemCpyOperation::mapMemoryStateOutputToInput(*memCpyNonVolatile.output(1)).origin(),
      &memState2);

  EXPECT_EQ(
      MemCpyOperation::mapMemoryStateOutputToInput(*memCpyVolatile.output(1)).origin(),
      &memState1);
  EXPECT_EQ(
      MemCpyOperation::mapMemoryStateOutputToInput(*memCpyVolatile.output(2)).origin(),
      &memState2);
}

TEST(StdLibIntrinsicOperationsTests, memsetOperationEquality)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto valueType = TestType::createValueType();
  auto integer32Type = IntegerType::create(32);
  auto integer64Type = IntegerType::create(64);

  MemSetNonVolatileOperation operation1(integer32Type, 1);
  MemSetNonVolatileOperation operation2(integer64Type, 4);
  TestOperation operation3({ valueType }, { valueType });

  // Act & Assert
  EXPECT_EQ(operation1, operation1);
  EXPECT_NE(operation1, operation2); // length type differs
  EXPECT_NE(operation1, operation3); // number of memory states differs
}

TEST(StdLibIntrinsicOperationsTests, memsetAccessorsTest)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto integer8Type = IntegerType::create(8);
  auto integer32Type = IntegerType::create(32);
  auto memStateType = MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & address = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address1");
  auto & value = jlm::rvsdg::GraphImport::Create(graph, integer8Type, "value");
  auto & memState = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState");
  auto & length = jlm::rvsdg::GraphImport::Create(graph, integer32Type, "length");

  auto & memsetNode = jlm::rvsdg::CreateOpNode<MemSetNonVolatileOperation>(
      { &address, &value, &length, &memState },
      integer32Type,
      1);

  // Act & Assert
  EXPECT_EQ(MemSetOperation::destinationInput(memsetNode).origin(), &address);
  EXPECT_EQ(MemSetOperation::valueInput(memsetNode).origin(), &value);
  EXPECT_EQ(MemSetOperation::lengthInput(memsetNode).origin(), &length);
}

TEST(StdLibIntrinsicOperationsTests, memsetMapMemoryStateInputToOutput)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto integer8Type = IntegerType::create(8);
  auto integer32Type = IntegerType::create(32);
  auto memStateType = MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & address = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address1");
  auto & value = jlm::rvsdg::GraphImport::Create(graph, integer8Type, "value");
  auto & memState1 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState1");
  auto & memState2 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState2");

  auto & length = jlm::rvsdg::GraphImport::Create(graph, integer32Type, "length");

  auto & memsetNode =
      MemSetNonVolatileOperation::createNode(address, value, length, { &memState1, &memState2 });

  // Act & Assert
  EXPECT_EQ(
      &MemSetOperation::mapMemoryStateInputToOutput(*memsetNode.input(3)),
      memsetNode.output(0));
  EXPECT_EQ(
      &MemSetOperation::mapMemoryStateInputToOutput(*memsetNode.input(4)),
      memsetNode.output(1));
}

TEST(StdLibIntrinsicOperationsTests, memsetMapMemoryStateOutputToInput)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto integer8Type = IntegerType::create(8);
  auto integer32Type = IntegerType::create(32);
  auto memStateType = MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & address = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address1");
  auto & value = jlm::rvsdg::GraphImport::Create(graph, integer8Type, "value");
  auto & memState1 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState1");
  auto & memState2 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState2");

  auto & length = jlm::rvsdg::GraphImport::Create(graph, integer32Type, "length");

  auto & memsetNode =
      MemSetNonVolatileOperation::createNode(address, value, length, { &memState1, &memState2 });

  // Act & Assert
  EXPECT_EQ(
      MemSetOperation::mapMemoryStateOutputToInput(*memsetNode.output(0)).origin(),
      &memState1);
  EXPECT_EQ(
      MemSetOperation::mapMemoryStateOutputToInput(*memsetNode.output(1)).origin(),
      &memState2);
}

TEST(StdLibIntrinsicOperationsTests, memsetVolatileOperationEquality)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto valueType = TestType::createValueType();
  auto integer32Type = IntegerType::create(32);
  auto integer64Type = IntegerType::create(64);

  MemSetVolatileOperation operation1(integer32Type, 1);
  MemSetVolatileOperation operation2(integer64Type, 4);
  TestOperation operation3({ valueType }, { valueType });

  // Act & Assert
  EXPECT_EQ(operation1, operation1);
  EXPECT_NE(operation1, operation2); // Volatile operations are never equal
  EXPECT_NE(operation1, operation3);
}

TEST(StdLibIntrinsicOperationsTests, memsetVolatileAccessorsTest)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto integer8Type = IntegerType::create(8);
  auto integer32Type = IntegerType::create(32);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & address = jlm::rvsdg::GraphImport::Create(graph, pointerType, "address1");
  auto & value = jlm::rvsdg::GraphImport::Create(graph, integer8Type, "value");
  auto & ioState = jlm::rvsdg::GraphImport::Create(graph, ioStateType, "ioState");
  auto & memState = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState");
  auto & length = jlm::rvsdg::GraphImport::Create(graph, integer32Type, "length");

  auto & memsetNode =
      MemSetVolatileOperation::createNode(address, value, length, ioState, { &memState });

  // Act & Assert
  EXPECT_EQ(MemSetOperation::destinationInput(memsetNode).origin(), &address);
  EXPECT_EQ(MemSetOperation::valueInput(memsetNode).origin(), &value);
  EXPECT_EQ(MemSetOperation::lengthInput(memsetNode).origin(), &length);
  EXPECT_EQ(MemSetVolatileOperation::getIOStateInput(memsetNode).origin(), &ioState);
  EXPECT_EQ(&MemSetVolatileOperation::getIOStateOutput(memsetNode), memsetNode.output(0));
}

TEST(StdLibIntrinsicOperationsTests, memmoveVolatileOperationEquality)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto valueType = TestType::createValueType();
  auto integer32Type = IntegerType::create(32);
  auto integer64Type = IntegerType::create(64);

  MemMoveVolatileOperation operation1(integer32Type, 1);
  MemMoveVolatileOperation operation2(integer64Type, 4);
  TestOperation operation3({ valueType }, { valueType });

  // Act & Assert
  EXPECT_EQ(operation1, operation1);
  EXPECT_NE(operation1, operation2);
  EXPECT_NE(operation1, operation3);
}

TEST(StdLibIntrinsicOperationsTests, memmoveVolatileAccessorsTest)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto integer32Type = IntegerType::create(32);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & destination = jlm::rvsdg::GraphImport::Create(graph, pointerType, "destination");
  auto & source = jlm::rvsdg::GraphImport::Create(graph, pointerType, "source");
  auto & length = jlm::rvsdg::GraphImport::Create(graph, integer32Type, "length");
  auto & ioState = jlm::rvsdg::GraphImport::Create(graph, ioStateType, "ioState");
  auto & memState = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState");

  auto & memmoveNode =
      MemMoveVolatileOperation::createNode(destination, source, length, ioState, { &memState });

  // Act & Assert
  EXPECT_EQ(MemMoveOperation::destinationInput(memmoveNode).origin(), &destination);
  EXPECT_EQ(MemMoveOperation::sourceInput(memmoveNode).origin(), &source);
  EXPECT_EQ(MemMoveOperation::lengthInput(memmoveNode).origin(), &length);
  EXPECT_EQ(MemMoveVolatileOperation::getIOStateInput(memmoveNode).origin(), &ioState);
  EXPECT_EQ(&MemMoveVolatileOperation::getIOStateOutput(memmoveNode), memmoveNode.output(0));
}

TEST(StdLibIntrinsicOperationsTests, memmoveVolatileMapMemoryStateInputToOutput)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & destination = jlm::rvsdg::GraphImport::Create(graph, pointerType, "destination");
  auto & source = jlm::rvsdg::GraphImport::Create(graph, pointerType, "source");
  auto & length = jlm::rvsdg::GraphImport::Create(graph, IntegerType::create(32), "length");
  auto & ioState = jlm::rvsdg::GraphImport::Create(graph, ioStateType, "ioState");
  auto & memState1 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState1");
  auto & memState2 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState2");

  auto & memmoveNode = MemMoveVolatileOperation::createNode(
      destination,
      source,
      length,
      ioState,
      { &memState1, &memState2 });

  // Act & Assert
  EXPECT_EQ(
      &MemMoveOperation::mapMemoryStateInputToOutput(*memmoveNode.input(4)),
      memmoveNode.output(1));
  EXPECT_EQ(
      &MemMoveOperation::mapMemoryStateInputToOutput(*memmoveNode.input(5)),
      memmoveNode.output(2));
}

TEST(StdLibIntrinsicOperationsTests, memmoveVolatileMapMemoryStateOutputToInput)
{
  using namespace jlm::llvm;

  // Arrange
  auto pointerType = PointerType::Create();
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();

  jlm::rvsdg::Graph graph;
  auto & destination = jlm::rvsdg::GraphImport::Create(graph, pointerType, "destination");
  auto & source = jlm::rvsdg::GraphImport::Create(graph, pointerType, "source");
  auto & length = jlm::rvsdg::GraphImport::Create(graph, IntegerType::create(32), "length");
  auto & ioState = jlm::rvsdg::GraphImport::Create(graph, ioStateType, "ioState");
  auto & memState1 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState1");
  auto & memState2 = jlm::rvsdg::GraphImport::Create(graph, memStateType, "memState2");

  auto & memmoveNode = MemMoveVolatileOperation::createNode(
      destination,
      source,
      length,
      ioState,
      { &memState1, &memState2 });

  // Act & Assert
  EXPECT_EQ(
      MemMoveOperation::mapMemoryStateOutputToInput(*memmoveNode.output(1)).origin(),
      &memState1);
  EXPECT_EQ(
      MemMoveOperation::mapMemoryStateOutputToInput(*memmoveNode.output(2)).origin(),
      &memState2);
}
