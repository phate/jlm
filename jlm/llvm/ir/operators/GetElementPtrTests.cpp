/*
 * Copyright 2023 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/rvsdg/graph.hpp>
#include <jlm/rvsdg/NodeNormalization.hpp>

namespace jlm::llvm
{

TEST(GetElemenPtrOperationTests, typeChecks)
{
  using namespace jlm::rvsdg;

  // Assert
  auto i32Type = IntegerType::create(32);
  auto integer32Type = IntegerType::create(32);
  auto integer32FixedVectorType = FixedVectorType::Create(integer32Type, 4);
  auto integer32ScalableVectorType = ScalableVectorType::Create(integer32Type, 4);
  auto controlType = ControlType::Create(2);

  auto pointerType = PointerType::Create();
  auto ptrFixedVectorType = FixedVectorType::Create(pointerType, 4);
  auto ptrScalableVectorType = ScalableVectorType::Create(pointerType, 4);

  Graph graph;

  auto & i32Import = GraphImport::Create(graph, i32Type, "");
  auto & integer32FixedVectorImport = GraphImport::Create(graph, integer32FixedVectorType, "");
  auto & integer32ScalableVectorImport =
      GraphImport::Create(graph, integer32ScalableVectorType, "");
  auto & integer32Import = GraphImport::Create(graph, integer32Type, "");
  auto & controlImport = GraphImport::Create(graph, controlType, "");

  auto & pointerImport = GraphImport::Create(graph, pointerType, "");
  auto & ptrFixedVectorImport = GraphImport::Create(graph, ptrFixedVectorType, "");
  auto & ptrScalableVectorImport = GraphImport::Create(graph, ptrScalableVectorType, "");

  // Act & Assert
  {
    auto & gepNode = GetElementPtrOperation::createNode(pointerImport, {}, i32Type);
    EXPECT_TRUE(is<PointerType>(gepNode.output(0)->Type()));
  }

  {
    auto & gepNode = GetElementPtrOperation::createNode(ptrFixedVectorImport, {}, i32Type);
    auto resultType = gepNode.output(0)->Type();
    EXPECT_TRUE(is<FixedVectorType>(resultType));
    EXPECT_TRUE(isVectorOf<PointerType>(*resultType));
  }

  {
    auto & gepNode = GetElementPtrOperation::createNode(ptrScalableVectorImport, {}, i32Type);
    auto resultType = gepNode.output(0)->Type();
    EXPECT_TRUE(is<ScalableVectorType>(resultType));
    EXPECT_TRUE(isVectorOf<PointerType>(*resultType));
  }

  {
    // The base address must be a pointer or vector of pointers
    EXPECT_THROW(GetElementPtrOperation::createNode(i32Import, {}, i32Type), std::logic_error);
  }

  {
    EXPECT_FALSE(std::dynamic_pointer_cast<const IntegerType>(controlImport.Type()));
    EXPECT_THROW(
        GetElementPtrOperation::createOperation(pointerType, { controlType }, i32Type),
        std::logic_error);
    EXPECT_THROW(
        GetElementPtrOperation::createNode(pointerImport, { &controlImport }, i32Type),
        std::logic_error);
  }

  {
    auto & gepNode =
        GetElementPtrOperation::createNode(pointerImport, { &integer32Import }, i32Type);
    EXPECT_EQ(gepNode.input(1)->origin(), &integer32Import);
    EXPECT_TRUE(is<PointerType>(gepNode.output(0)->Type()));
  }

  {
    // One of the indices is a vector, so the result type must be a vector type
    auto & gepNode =
        GetElementPtrOperation::createNode(pointerImport, { &integer32FixedVectorImport }, i32Type);
    auto resultType = gepNode.output(0)->Type();
    const auto indexType = std::dynamic_pointer_cast<const VectorType>(gepNode.input(1)->Type());
    ASSERT_NE(indexType, nullptr);
    EXPECT_EQ(indexType->size(), 4);
    const auto elementType = std::dynamic_pointer_cast<const IntegerType>(indexType->Type());
    ASSERT_NE(elementType, nullptr);
    EXPECT_EQ(elementType->numBits(), 32);
    EXPECT_TRUE(is<FixedVectorType>(resultType));
    EXPECT_TRUE(isVectorOf<PointerType>(*resultType));
  }

  {
    // One of the indices is a vector, so the result type must be a vector type
    auto & gepNode = GetElementPtrOperation::createNode(
        pointerImport,
        { &integer32ScalableVectorImport },
        i32Type);
    auto resultType = gepNode.output(0)->Type();
    const auto indexType = std::dynamic_pointer_cast<const VectorType>(gepNode.input(1)->Type());
    ASSERT_NE(indexType, nullptr);
    EXPECT_EQ(indexType->size(), 4);
    const auto elementType = std::dynamic_pointer_cast<const IntegerType>(indexType->Type());
    ASSERT_NE(elementType, nullptr);
    EXPECT_EQ(elementType->numBits(), 32);
    EXPECT_TRUE(is<ScalableVectorType>(resultType));
    EXPECT_TRUE(isVectorOf<PointerType>(*resultType));
  }
}

TEST(GetElementPtrOperationTests, TestOperationEquality)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto pointerType = PointerType::Create();
  auto arrayType = ArrayType::Create(IntegerType::create(8), 11);

  auto structType1 =
      StructType::CreateLiteral({ IntegerType::create(64), IntegerType::create(64) }, false);
  auto structType2 =
      StructType::CreateIdentified("myStructType", { arrayType, IntegerType::create(32) }, false);

  auto operation1 = GetElementPtrOperation::createOperation(
      pointerType,
      { IntegerType::create(32), IntegerType::create(32) },
      structType1);

  auto operation2 = GetElementPtrOperation::createOperation(
      pointerType,
      { IntegerType::create(32), IntegerType::create(32) },
      structType2);

  // Assert
  EXPECT_NE(operation1, operation2);

  // Arrange 2: create a new type that is structurally identical to structType1
  auto copyOfStructType1 =
      StructType::CreateLiteral({ IntegerType::create(64), IntegerType::create(64) }, false);
  auto operation3 = GetElementPtrOperation::createOperation(
      pointerType,
      { IntegerType::create(32), IntegerType::create(32) },
      copyOfStructType1);

  // Assert 2

  // The struct types have distinct pointers
  EXPECT_NE(structType1, copyOfStructType1);
  // Yet the GEPs compare equal
  EXPECT_EQ(*operation1, *operation3);
}

TEST(GetElementPtrTests, TryGetAsConstantTest)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  const auto bits8Type = IntegerType::create(32);
  const auto bits16Type = IntegerType::create(32);
  const auto bits32Type = IntegerType::create(32);
  const auto pointerType = PointerType::Create();

  auto structType =
      StructType::CreateIdentified("struct", { bits8Type, bits16Type, bits32Type }, false);
  auto arrayType = ArrayType::Create(IntegerType::create(32), 11);

  Graph rvsdg;
  auto & baseAddress = GraphImport::Create(rvsdg, pointerType, "base");
  auto & i32 = GraphImport::Create(rvsdg, IntegerType::create(32), "i32");

  auto & zeroNode = IntegerConstantOperation::createNode(rvsdg.GetRootRegion(), 32, 0);
  auto & oneNode = IntegerConstantOperation::createNode(rvsdg.GetRootRegion(), 32, 1);

  auto & gepNode0 = GetElementPtrOperation::createNode(
      baseAddress,
      { zeroNode.output(0), oneNode.output(0) },
      structType);
  auto & gepNode1 =
      GetElementPtrOperation::createNode(baseAddress, { zeroNode.output(0), &i32 }, arrayType);
  auto & gepNode2 = GetElementPtrOperation::createNode(baseAddress, { &i32, &i32 }, arrayType);

  // Act
  auto gepConstant0 = GetElementPtrOperation::tryGetAsConstant(gepNode0);
  auto gepConstant1 = GetElementPtrOperation::tryGetAsConstant(gepNode1);
  auto gepConstant2 = GetElementPtrOperation::tryGetAsConstant(gepNode2);

  // Assert
  // We expect gepConstant0 to be present as the \ref GetElementPtrOperation is statically
  // completely known. All others should result in std::nullopt.
  EXPECT_TRUE(gepConstant0.has_value());
  EXPECT_EQ(gepConstant0.value().pointeeType, structType);
  EXPECT_EQ(gepConstant0.value().indices, std::vector<uint64_t>({ 0, 1 }));

  EXPECT_FALSE(gepConstant1.has_value());
  EXPECT_FALSE(gepConstant2.has_value());
}

TEST(GetElementPtrTests, TestGetElementPtrOperationConstant_OffestInBytes)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  const auto bits8Type = IntegerType::create(32);
  const auto bits16Type = IntegerType::create(32);
  const auto bits32Type = IntegerType::create(32);

  auto structType =
      StructType::CreateIdentified("struct", { bits8Type, bits16Type, bits32Type }, false);

  auto arrayType1 = ArrayType::Create(bits32Type, 4);
  auto arrayType2 = ArrayType::Create(structType, 4);

  GetElementPtrOperation::Constant constant0{ structType, { 0, 0 } };
  GetElementPtrOperation::Constant constant1{ structType, { 0, 2 } };
  GetElementPtrOperation::Constant constant2{ structType, { 1, 2 } };
  GetElementPtrOperation::Constant constant3{ arrayType1, { 0, 2 } };
  GetElementPtrOperation::Constant constant4{ arrayType1, { 1, 1 } };
  GetElementPtrOperation::Constant constant5{ arrayType2, { 0, 2, 2 } };

  // Act & Assert
  EXPECT_EQ(constant0.getOffsetInBytes(), 0u);
  EXPECT_EQ(constant1.getOffsetInBytes(), 8u);
  EXPECT_EQ(constant2.getOffsetInBytes(), 20u);
  EXPECT_EQ(constant3.getOffsetInBytes(), 8u);
  EXPECT_EQ(constant4.getOffsetInBytes(), 20u);
  EXPECT_EQ(constant5.getOffsetInBytes(), 32u);
}

TEST(GetElementPtrTests, normalizeIdempotentReduction)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto i32Type = IntegerType::create(32);
  auto pointerType = PointerType::Create();
  auto structType = StructType::CreateLiteral({ i32Type, i32Type }, false);

  Graph graph;

  auto & pointerImport = GraphImport::Create(graph, pointerType, "");

  auto & zero = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 0);
  auto & one = IntegerConstantOperation::createNode(graph.GetRootRegion(), 32, 1);

  auto & gepNode1 = GetElementPtrOperation::createNode(pointerImport, {}, i32Type);

  auto & gepNode2 = GetElementPtrOperation::createNode(
      pointerImport,
      { zero.output(0), zero.output(0) },
      structType);

  auto & gepNode3 = GetElementPtrOperation::createNode(
      pointerImport,
      { zero.output(0), one.output(0) },
      structType);

  auto & x1 = GraphExport::Create(*gepNode1.output(0), "x1");
  auto & x2 = GraphExport::Create(*gepNode2.output(0), "x2");
  auto & x3 = GraphExport::Create(*gepNode3.output(0), "x3");

  // Act
  rvsdg::ReduceNode<GetElementPtrOperation>(GetElementPtrOperation::normalizeIdempotent, gepNode1);
  rvsdg::ReduceNode<GetElementPtrOperation>(GetElementPtrOperation::normalizeIdempotent, gepNode2);
  const auto successReductionGepNode3 = rvsdg::ReduceNode<GetElementPtrOperation>(
      GetElementPtrOperation::normalizeIdempotent,
      gepNode3);

  // Assert
  {
    EXPECT_EQ(x1.origin(), &pointerImport);
  }

  {
    EXPECT_EQ(x2.origin(), &pointerImport);
  }

  {
    EXPECT_FALSE(successReductionGepNode3);
    auto [gepNode, gepOperation] =
        TryGetSimpleNodeAndOptionalOp<GetElementPtrOperation>(*x3.origin());
    EXPECT_NE(gepOperation, nullptr);
  }
}

}
