/*
 * Copyright 2017 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/delta.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/NodeNormalization.hpp>

namespace jlm::llvm
{

static const IntegerConstantOperation *
getIntegerConstant(const rvsdg::Output & output)
{
  auto [_, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(output);
  if (constantOperation != nullptr)
    return constantOperation;

  auto [conversionNode, conversionOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerToBitTypeOperation>(output);
  if (conversionOperation == nullptr)
    return nullptr;

  const auto wrappedConstant = rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
      *conversionNode->input(0)->origin());
  return wrappedConstant.second;
}

TEST(ConstantDataArrayOperationTests, RejectsUnsupportedElementTypes)
{
  EXPECT_THROW(
      ConstantDataArrayOperation(IntegerType::create(1), 1, std::vector<std::uint8_t>(1)),
      std::runtime_error);
  EXPECT_THROW(
      ConstantDataArrayOperation(
          FloatingPointType::Create(fpsize::x86fp80),
          1,
          std::vector<std::uint8_t>(10)),
      std::runtime_error);
  EXPECT_THROW(
      ConstantDataArrayOperation(
          StructType::CreateLiteral({}, false),
          1,
          std::vector<std::uint8_t>(1)),
      std::runtime_error);
}

TEST(ConstantDataArrayOperationTests, RejectsMismatchedDataSize)
{
  const auto type = IntegerType::create(32);

  EXPECT_THROW(ConstantDataArrayOperation(type, 1, {}), std::runtime_error);
  EXPECT_THROW(ConstantDataArrayOperation(type, 0, {}), std::runtime_error);
  EXPECT_THROW(
      ConstantDataArrayOperation(type, 2, std::vector<std::uint8_t>(sizeof(std::uint32_t))),
      std::runtime_error);
  EXPECT_THROW(
      ConstantDataArrayOperation(type, 2, std::vector<std::uint8_t>(3 * sizeof(std::uint32_t))),
      std::runtime_error);
}

TEST(ConstantDataArrayOperationTests, AcceptsSupportedElementTypesAndExactData)
{
  EXPECT_NO_THROW(
      ConstantDataArrayOperation(IntegerType::create(16), 2, std::vector<std::uint8_t>(4)));
  EXPECT_NO_THROW(ConstantDataArrayOperation(
      FloatingPointType::Create(fpsize::bfloat),
      2,
      std::vector<std::uint8_t>(4)));
}

TEST(SelectOperationTests, RequiresIntegerPredicateWithoutBridge)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto & region = graph.GetRootRegion();
  auto & predicate = IntegerConstantOperation::createNode(region, 1, 1);
  auto & trueValue = IntegerConstantOperation::createNode(region, 32, 1);
  auto & falseValue = IntegerConstantOperation::createNode(region, 32, 0);

  auto & selectNode = SelectOperation::createNode(
      *predicate.output(0),
      *trueValue.output(0),
      *falseValue.output(0));

  EXPECT_EQ(selectNode.input(0)->origin(), predicate.output(0));
  EXPECT_TRUE(is<IntegerType>(selectNode.output(0)->Type()));

  auto & bitPredicate =
      IntegerToBitTypeOperation::createNode(*predicate.output(0), BitType::Create(1));
  EXPECT_ANY_THROW(SelectOperation::createNode(
      *bitPredicate.output(0),
      *trueValue.output(0),
      *falseValue.output(0)));
}

TEST(AllocaOperationTests, RequiresIntegerCountWithoutBridge)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto & region = graph.GetRootRegion();
  auto & integerCount = IntegerConstantOperation::createNode(region, 32, 1);
  auto & allocaNode =
      AllocaOperation::createNode(IntegerType::create(32), *integerCount.output(0), 4);

  EXPECT_EQ(allocaNode.input(0)->origin(), integerCount.output(0));
  EXPECT_TRUE(is<IntegerType>(allocaNode.input(0)->Type()));

  auto & bitCount =
      IntegerToBitTypeOperation::createNode(*integerCount.output(0), BitType::Create(32));
  EXPECT_THROW(
      AllocaOperation::createNode(IntegerType::create(32), *bitCount.output(0), 4),
      util::Error);
}

TEST(MallocOperationTests, RequiresIntegerSizeWithoutBridge)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto & region = graph.GetRootRegion();
  auto & integerSize = IntegerConstantOperation::createNode(region, 64, 16);
  auto & ioState = GraphImport::Create(graph, IOStateType::Create(), "ioState");
  auto & mallocNode = MallocOperation::createNode(*integerSize.output(0), ioState);

  EXPECT_EQ(mallocNode.input(0)->origin(), integerSize.output(0));
  EXPECT_TRUE(is<IntegerType>(mallocNode.input(0)->Type()));

  auto & bitSize =
      IntegerToBitTypeOperation::createNode(*integerSize.output(0), BitType::Create(64));
  EXPECT_THROW(MallocOperation::createNode(*bitSize.output(0), ioState), util::Error);
}

template<ICmpPredicate Predicate>
static void
testPtrCmpNormalizeIdenticalOperands(const std::uint64_t expected)
{
  using namespace jlm::rvsdg;

  // Arrange
  Graph graph;
  auto region = &graph.GetRootRegion();

  auto i32Type = BitType::Create(32);
  auto & oneNode = IntegerConstantOperation::createNode(*region, 32, 1);

  auto & allocaNode1 = AllocaOperation::createNode(i32Type, *oneNode.output(0), 4);
  auto & allocaNode2 = AllocaOperation::createNode(i32Type, *oneNode.output(0), 4);

  auto & ptr1 = AllocaOperation::getPointerOutput(allocaNode1);
  auto & ptr2 = AllocaOperation::getPointerOutput(allocaNode2);

  auto & cmpNode1 = PtrCmpOperation::createNode(Predicate, ptr1, ptr1);
  auto & cmpNode2 = PtrCmpOperation::createNode(Predicate, ptr1, ptr2);
  ASSERT_TRUE(is<IntegerType>(cmpNode1.output(0)->Type()));
  ASSERT_TRUE(is<IntegerType>(cmpNode2.output(0)->Type()));

  auto & x1 = GraphExport::Create(*cmpNode1.output(0), "x1");
  GraphExport::Create(*cmpNode2.output(0), "x2");

  // Act
  ReduceNode<PtrCmpOperation>(PtrCmpOperation::normalizeIdenticalOperands, cmpNode1);
  ReduceNode<PtrCmpOperation>(PtrCmpOperation::normalizeIdenticalOperands, cmpNode2);

  graph.PruneNodes();

  // Assert
  {
    const auto op = getIntegerConstant(*x1.origin());
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->Representation().nbits(), 1u);
    EXPECT_EQ(op->Representation().to_uint(), expected);
  }

  {
    auto [node, op] = TryGetSimpleNodeAndOptionalOp<PtrCmpOperation>(*cmpNode2.output(0));
    EXPECT_NE(op, nullptr);
    EXPECT_EQ(node, &cmpNode2);
  }
}

TEST(PtrCmpOperationTests, testNormalizeNullPointerComparison)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto pointerType = PointerType::Create();
  auto i1Type = IntegerType::create(1);
  auto i32Type = BitType::Create(32);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType1 = FunctionType::Create(
      { ioStateType, memStateType },
      { pointerType, ioStateType, memStateType });
  auto functionType2 = FunctionType::Create(
      { ioStateType, memStateType },
      { i1Type, i1Type, i1Type, i1Type, i1Type, i1Type, i1Type, ioStateType, memStateType });

  Graph graph;

  auto & i0 = LlvmGlobalVariableImport::create(
      graph,
      i32Type,
      pointerType,
      "i0",
      Linkage::externalLinkage,
      true,
      4);

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      LlvmDeltaOperation::Create(pointerType, "delta", Linkage::externalLinkage, "", true, 4));
  auto & ptrNullDeltaNode = ConstantPointerNullOperation::createNode(*deltaNode->subregion());
  auto & deltaOutput = deltaNode->finalize(ptrNullDeltaNode.output(0));

  auto lambdaNode1 = LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType1, "lambda", Linkage::externalLinkage));
  auto & ptrNullLambdaNode = ConstantPointerNullOperation::createNode(*lambdaNode1->subregion());
  auto lambdaOutput =
      lambdaNode1->finalize({ ptrNullLambdaNode.output(0),
                              &LlvmLambdaOperation::getIOStateArgument(*lambdaNode1),
                              &LlvmLambdaOperation::getMemoryStateArgument(*lambdaNode1) });
  auto & fnToPtrNode = CreateOpNode<FunctionToPointerOperation>({ lambdaOutput }, functionType1);

  auto lambdaNode2 = LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType2, "lambda", Linkage::externalLinkage));
  auto i0CtxVar = lambdaNode2->AddContextVar(i0);
  auto deltaCtxVar = lambdaNode2->AddContextVar(deltaOutput);
  auto fnToPtrCtxVar = lambdaNode2->AddContextVar(*fnToPtrNode.output(0));

  auto & oneNode = IntegerConstantOperation::createNode(*lambdaNode2->subregion(), 32, 1);
  auto & allocaNode = AllocaOperation::createNode(i32Type, *oneNode.output(0), 4);

  auto & cPtrNullNode = ConstantPointerNullOperation::createNode(*lambdaNode2->subregion());

  auto & ptrCmpNode1 = PtrCmpOperation::createNode(
      ICmpPredicate::Eq,
      AllocaOperation::getPointerOutput(allocaNode),
      *cPtrNullNode.output(0));

  auto & ptrCmpNode2 = PtrCmpOperation::createNode(
      ICmpPredicate::Ne,
      AllocaOperation::getPointerOutput(allocaNode),
      *cPtrNullNode.output(0));

  auto & ptrCmpNode3 =
      PtrCmpOperation::createNode(ICmpPredicate::Ne, *i0CtxVar.inner, *cPtrNullNode.output(0));

  auto & ptrCmpNode4 =
      PtrCmpOperation::createNode(ICmpPredicate::Ne, *deltaCtxVar.inner, *cPtrNullNode.output(0));

  auto & ptrCmpNode5 =
      PtrCmpOperation::createNode(ICmpPredicate::Ne, *fnToPtrCtxVar.inner, *cPtrNullNode.output(0));

  auto & ptrCmpNode6 = PtrCmpOperation::createNode(
      ICmpPredicate::Eq,
      *cPtrNullNode.output(0),
      *cPtrNullNode.output(0));

  auto & ptrCmpNode7 = PtrCmpOperation::createNode(
      ICmpPredicate::Ne,
      *cPtrNullNode.output(0),
      *cPtrNullNode.output(0));

  lambdaNode2->finalize({ ptrCmpNode1.output(0),
                          ptrCmpNode2.output(0),
                          ptrCmpNode3.output(0),
                          ptrCmpNode4.output(0),
                          ptrCmpNode5.output(0),
                          ptrCmpNode6.output(0),
                          ptrCmpNode7.output(0),
                          &LlvmLambdaOperation::getIOStateArgument(*lambdaNode2),
                          &LlvmLambdaOperation::getMemoryStateArgument(*lambdaNode2) });

  // Act
  rvsdg::ReduceNode<PtrCmpOperation>(PtrCmpOperation::normalizeNullPointerComparison, ptrCmpNode1);
  rvsdg::ReduceNode<PtrCmpOperation>(PtrCmpOperation::normalizeNullPointerComparison, ptrCmpNode2);
  rvsdg::ReduceNode<PtrCmpOperation>(PtrCmpOperation::normalizeNullPointerComparison, ptrCmpNode3);
  rvsdg::ReduceNode<PtrCmpOperation>(PtrCmpOperation::normalizeNullPointerComparison, ptrCmpNode4);
  rvsdg::ReduceNode<PtrCmpOperation>(PtrCmpOperation::normalizeNullPointerComparison, ptrCmpNode5);
  rvsdg::ReduceNode<PtrCmpOperation>(PtrCmpOperation::normalizeNullPointerComparison, ptrCmpNode6);
  rvsdg::ReduceNode<PtrCmpOperation>(PtrCmpOperation::normalizeNullPointerComparison, ptrCmpNode7);

  // Assert
  {
    const auto constantOperation =
        getIntegerConstant(*lambdaNode2->GetFunctionResults()[0]->origin());
    ASSERT_NE(constantOperation, nullptr);
    EXPECT_EQ(constantOperation->Representation().nbits(), 1u);
    EXPECT_EQ(constantOperation->Representation().to_uint(), 0u);
  }

  {
    const auto constantOperation =
        getIntegerConstant(*lambdaNode2->GetFunctionResults()[1]->origin());
    ASSERT_NE(constantOperation, nullptr);
    EXPECT_EQ(constantOperation->Representation().nbits(), 1u);
    EXPECT_EQ(constantOperation->Representation().to_uint(), 1u);
  }

  {
    const auto constantOperation =
        getIntegerConstant(*lambdaNode2->GetFunctionResults()[2]->origin());
    ASSERT_NE(constantOperation, nullptr);
    EXPECT_EQ(constantOperation->Representation().nbits(), 1u);
    EXPECT_EQ(constantOperation->Representation().to_uint(), 1u);
  }

  {
    const auto constantOperation =
        getIntegerConstant(*lambdaNode2->GetFunctionResults()[3]->origin());
    ASSERT_NE(constantOperation, nullptr);
    EXPECT_EQ(constantOperation->Representation().nbits(), 1u);
    EXPECT_EQ(constantOperation->Representation().to_uint(), 1u);
  }

  {
    const auto constantOperation =
        getIntegerConstant(*lambdaNode2->GetFunctionResults()[4]->origin());
    ASSERT_NE(constantOperation, nullptr);
    EXPECT_EQ(constantOperation->Representation().nbits(), 1u);
    EXPECT_EQ(constantOperation->Representation().to_uint(), 1u);
  }

  {
    const auto constantOperation =
        getIntegerConstant(*lambdaNode2->GetFunctionResults()[5]->origin());
    ASSERT_NE(constantOperation, nullptr);
    EXPECT_EQ(constantOperation->Representation().nbits(), 1u);
    EXPECT_EQ(constantOperation->Representation().to_uint(), 1u);
  }

  {
    const auto constantOperation =
        getIntegerConstant(*lambdaNode2->GetFunctionResults()[6]->origin());
    ASSERT_NE(constantOperation, nullptr);
    EXPECT_EQ(constantOperation->Representation().nbits(), 1u);
    EXPECT_EQ(constantOperation->Representation().to_uint(), 0u);
  }
}

TEST(PtrCmpOperationTests, testNormalizeIdenticalOperands)
{
  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Eq>(1);
  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Sge>(1);
  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Sle>(1);
  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Uge>(1);
  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Ule>(1);

  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Ne>(0);
  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Sgt>(0);
  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Slt>(0);
  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Ugt>(0);
  testPtrCmpNormalizeIdenticalOperands<ICmpPredicate::Ult>(0);
}

TEST(FCmpOperationTests, testFoldConstants)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto region = &graph.GetRootRegion();

  auto fpt = FloatingPointType::Create(fpsize::dbl);

  {
    auto & cNeg1 = ConstantFP::createNode(*region, fpsize::dbl, ::llvm::APFloat(-1.0));
    auto & c0 = ConstantFP::createNode(*region, fpsize::dbl, ::llvm::APFloat(0.0));
    auto & c1 = ConstantFP::createNode(*region, fpsize::dbl, ::llvm::APFloat(1.0));
    auto & c2 = ConstantFP::createNode(*region, fpsize::dbl, ::llvm::APFloat(2.0));
    auto & cNaN = ConstantFP::createNode(
        *region,
        fpsize::dbl,
        ::llvm::APFloat::getNaN(::llvm::APFloat::IEEEdouble()));

    const auto expectFoldedTo =
        [&](fpcmp predicate, rvsdg::Output * lhs, rvsdg::Output * rhs, bool expected)
    {
      const FCmpOperation operation(predicate, fpt);
      const auto folded = FCmpOperation::foldConstants(operation, { lhs, rhs });
      ASSERT_TRUE(folded.has_value())
          << "Expected folding for predicate " << static_cast<int>(predicate);
      ASSERT_EQ(folded->size(), 1u);

      const auto * constantOperation = getIntegerConstant(*(*folded)[0]);
      ASSERT_NE(constantOperation, nullptr);
      EXPECT_EQ(constantOperation->Representation().nbits(), 1u);
      EXPECT_EQ(constantOperation->Representation().to_uint(), expected ? 1u : 0u)
          << "Predicate " << static_cast<int>(predicate);
    };

    // FALSE / TRUE
    expectFoldedTo(fpcmp::FALSE, c0.output(0), c1.output(0), false);
    expectFoldedTo(fpcmp::TRUE, c0.output(0), c1.output(0), true);

    // Ordered comparisons (no NaN)
    expectFoldedTo(fpcmp::oeq, c1.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::oeq, c1.output(0), c2.output(0), false);

    expectFoldedTo(fpcmp::ogt, c2.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::ogt, c1.output(0), c2.output(0), false);

    expectFoldedTo(fpcmp::oge, c2.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::oge, c1.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::oge, c1.output(0), c2.output(0), false);

    expectFoldedTo(fpcmp::olt, c1.output(0), c2.output(0), true);
    expectFoldedTo(fpcmp::olt, c2.output(0), c1.output(0), false);

    expectFoldedTo(fpcmp::ole, c1.output(0), c2.output(0), true);
    expectFoldedTo(fpcmp::ole, c1.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::ole, c2.output(0), c1.output(0), false);

    expectFoldedTo(fpcmp::one, c1.output(0), c2.output(0), true);
    expectFoldedTo(fpcmp::one, c1.output(0), c1.output(0), false);

    expectFoldedTo(fpcmp::ord, cNeg1.output(0), c2.output(0), true);
    expectFoldedTo(fpcmp::uno, cNeg1.output(0), c2.output(0), false);

    // Unordered comparisons (NaN)
    expectFoldedTo(fpcmp::ord, cNaN.output(0), c1.output(0), false);
    expectFoldedTo(fpcmp::uno, cNaN.output(0), c1.output(0), true);

    expectFoldedTo(fpcmp::ueq, cNaN.output(0), cNaN.output(0), true);
    expectFoldedTo(fpcmp::ueq, c1.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::ueq, c1.output(0), c2.output(0), false);

    expectFoldedTo(fpcmp::une, cNaN.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::une, c1.output(0), c1.output(0), false);
    expectFoldedTo(fpcmp::une, c1.output(0), c2.output(0), true);

    expectFoldedTo(fpcmp::ugt, cNaN.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::ugt, c2.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::ugt, c1.output(0), c2.output(0), false);

    expectFoldedTo(fpcmp::uge, cNaN.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::uge, c2.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::uge, c1.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::uge, c1.output(0), c2.output(0), false);

    expectFoldedTo(fpcmp::ult, cNaN.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::ult, c1.output(0), c2.output(0), true);
    expectFoldedTo(fpcmp::ult, c2.output(0), c1.output(0), false);

    expectFoldedTo(fpcmp::ule, cNaN.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::ule, c1.output(0), c2.output(0), true);
    expectFoldedTo(fpcmp::ule, c1.output(0), c1.output(0), true);
    expectFoldedTo(fpcmp::ule, c2.output(0), c1.output(0), false);
  }

  {
    auto & nonConst =
        LlvmGlobalVariableImport::create(graph, fpt, fpt, "x", Linkage::externalLinkage, false, 8);

    auto & c0Node = ConstantFP::createNode(*region, fpsize::dbl, ::llvm::APFloat(0.0));

    const FCmpOperation operation(fpcmp::oeq, fpt);
    const auto notFolded = FCmpOperation::foldConstants(
        operation,
        std::vector<rvsdg::Output *>({ &nonConst, c0Node.output(0) }));
    EXPECT_FALSE(notFolded.has_value());
  }
}

TEST(FBinaryOperationTests, testFoldConstants)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto region = &graph.GetRootRegion();

  auto fpt = FloatingPointType::Create(fpsize::dbl);

  auto & c1 = ConstantFP::createNode(*region, fpsize::dbl, ::llvm::APFloat(7.25));
  auto & c2 = ConstantFP::createNode(*region, fpsize::dbl, ::llvm::APFloat(2.0));

  const auto expectFoldedTo = [&](fpop op, Output * lhs, Output * rhs, double expected)
  {
    const FBinaryOperation operation(op, fpt);
    const auto folded = FBinaryOperation::foldConstants(operation, { lhs, rhs });
    ASSERT_TRUE(folded.has_value()) << "Expected folding for fpop " << static_cast<int>(op);
    ASSERT_EQ(folded->size(), 1u);

    auto [node, constantOperation] =
        rvsdg::TryGetSimpleNodeAndOptionalOp<ConstantFP>(*(*folded)[0]);
    ASSERT_NE(constantOperation, nullptr);
    EXPECT_EQ(&constantOperation->constant().getSemantics(), &::llvm::APFloat::IEEEdouble());
    EXPECT_TRUE(constantOperation->constant().bitwiseIsEqual(::llvm::APFloat(expected)))
        << "fpop " << static_cast<int>(op);
  };

  expectFoldedTo(fpop::add, c1.output(0), c2.output(0), 9.25);
  expectFoldedTo(fpop::sub, c1.output(0), c2.output(0), 5.25);
  expectFoldedTo(fpop::mul, c1.output(0), c2.output(0), 14.5);
  expectFoldedTo(fpop::div, c1.output(0), c2.output(0), 3.625);
  expectFoldedTo(fpop::mod, c1.output(0), c2.output(0), 1.25);

  {
    auto & nonConst =
        LlvmGlobalVariableImport::create(graph, fpt, fpt, "x", Linkage::externalLinkage, false, 8);

    const FBinaryOperation operation(fpop::add, fpt);
    const auto notFolded = FBinaryOperation::foldConstants(
        operation,
        std::vector<Output *>({ &nonConst, c1.output(0) }));
    EXPECT_FALSE(notFolded.has_value());
  }
}

}
