/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/Load.hpp>
#include <jlm/llvm/ir/operators/MemoryStateOperations.hpp>
#include <jlm/llvm/ir/operators/Store.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/llvm/opt/AggregateAllocaSplitting.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/Trace.hpp>

static void
assertAllocaWithType(const jlm::rvsdg::Output & output, const jlm::rvsdg::Type & type)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto [allocaNode, allocaOperation] =
      jlm::rvsdg::TryGetSimpleNodeAndOptionalOp<AllocaOperation>(output);
  EXPECT_TRUE(allocaNode && allocaOperation);
  EXPECT_EQ(*allocaOperation->allocatedType(), type);
}

TEST(AggregateAllocaSplittingTests, emptyStructIsNotSplit)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  const auto bit32Type = IntegerType::create(32);
  const auto emptyStruct = StructType::CreateIdentified({}, false);
  const auto nonEmptyStruct = StructType::CreateIdentified({ bit32Type }, false);
  const auto nestedEmptyStruct =
      StructType::CreateIdentified({ nonEmptyStruct, emptyStruct }, false);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType =
      FunctionType::Create({ ioStateType, memStateType }, { ioStateType, memStateType });

  // Act & Assert
  for (const auto & structType : { emptyStruct, nestedEmptyStruct })
  {
    LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
    auto lambdaNode = LambdaNode::Create(
        rvsdgModule.Rvsdg().GetRootRegion(),
        LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
    auto & oneNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 1);
    auto & allocaNode = AllocaOperation::createNode(structType, *oneNode.output(0), 4);
    auto lambdaOutput =
        lambdaNode->finalize({ &LlvmLambdaOperation::getIOStateArgument(*lambdaNode),
                               &AllocaOperation::getMemoryStateOutput(allocaNode) });
    GraphExport::Create(*lambdaOutput, "f");

    StatisticsCollector statisticsCollector;
    AggregateAllocaSplitting aggregateAllocaSplitting;
    aggregateAllocaSplitting.Run(rvsdgModule, statisticsCollector);

    assertAllocaWithType(
        *LlvmLambdaOperation::getMemoryStateResult(*lambdaNode).origin(),
        *structType);
  }
}

TEST(AggregateAllocaSplittingTests, getElementPtrTest)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  auto bit32Type = IntegerType::create(32);
  auto bit64Type = IntegerType::create(64);
  const auto pointerType = PointerType::Create();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto structType = StructType::CreateIdentified({ bit32Type, bit64Type }, false);
  const auto functionType =
      FunctionType::Create({ ioStateType, memoryStateType }, { ioStateType, memoryStateType });

  LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode = LambdaNode::Create(
      rvsdg.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));

  auto & zero32Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 0);
  auto & zero64Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 64, 0);
  auto & one32Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 1);
  auto & allocaNode = AllocaOperation::createNode(structType, *one32Node.output(0), 4);

  auto & gepXNode = GetElementPtrOperation::createNode(
      *allocaNode.output(0),
      { zero32Node.output(0), zero32Node.output(0) },
      structType);
  auto & storeGepXNode = StoreNonVolatileOperation::CreateNode(
      *gepXNode.output(0),
      *zero32Node.output(0),
      { &AllocaOperation::getMemoryStateOutput(allocaNode) },
      4);

  auto & gepYNode = GetElementPtrOperation::createNode(
      *allocaNode.output(0),
      { zero32Node.output(0), one32Node.output(0) },
      structType);
  auto & storeGepYNode = StoreNonVolatileOperation::CreateNode(
      *gepYNode.output(0),
      *zero64Node.output(0),
      { storeGepXNode.output(0) },
      4);

  auto lambdaOutput = lambdaNode->finalize(
      { &LlvmLambdaOperation::getIOStateArgument(*lambdaNode), storeGepYNode.output(0) });
  GraphExport::Create(*lambdaOutput, "f");

  // Act
  StatisticsCollector statisticsCollector;
  AggregateAllocaSplitting aggregateAllocaSplitting;
  aggregateAllocaSplitting.Run(rvsdgModule, statisticsCollector);

  // Assert
  EXPECT_EQ(lambdaNode->subregion()->numNodes(), 8u);

  assertAllocaWithType(*StoreOperation::AddressInput(storeGepXNode).origin(), *bit32Type);
  assertAllocaWithType(*StoreOperation::AddressInput(storeGepYNode).origin(), *bit64Type);

  // Check memstate
  {
    auto [memoryMergeNode, memoryMergeOperation] =
        TryGetSimpleNodeAndOptionalOp<MemoryStateMergeOperation>(
            *StoreOperation::getMemoryStateInputs(storeGepXNode).begin()->origin());
    EXPECT_TRUE(memoryMergeNode && memoryMergeOperation);

    EXPECT_EQ(memoryMergeNode->ninputs(), 2u);
  }
}

TEST(AggregateAllocaSplittingTests, gammaTest)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  auto bit16Type = IntegerType::create(16);
  auto bit32Type = IntegerType::create(32);
  auto bit64Type = IntegerType::create(64);
  const auto controlType = ControlType::Create(2);
  const auto pointerType = PointerType::Create();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto structType = StructType::CreateIdentified({ bit16Type, bit32Type, bit64Type }, false);
  const auto functionType = FunctionType::Create(
      { controlType, ioStateType, memoryStateType },
      { ioStateType, memoryStateType });

  LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode = LambdaNode::Create(
      rvsdg.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto controlArgument = lambdaNode->GetFunctionArguments()[0];

  auto & zero = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 0);
  auto & one = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 1);
  auto & two = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 2);
  auto & allocaNode = AllocaOperation::createNode(structType, *one.output(0), 4);

  auto gammaNode = GammaNode::create(controlArgument, 2);
  auto baseAddressEntryVar = gammaNode->AddEntryVar(&AllocaOperation::getPointerOutput(allocaNode));
  auto memoryStateEntryVar =
      gammaNode->AddEntryVar(&AllocaOperation::getMemoryStateOutput(allocaNode));

  Node *storeGep0Node = nullptr, *storeGep1Node = nullptr;
  // Subregion 0
  {
    auto & zero16Node = IntegerConstantOperation::createNode(*gammaNode->subregion(0), 16, 0);
    auto & zero32Node = IntegerConstantOperation::createNode(*gammaNode->subregion(0), 32, 0);

    auto & gep0Node = GetElementPtrOperation::createNode(
        *baseAddressEntryVar.branchArgument[0],
        { zero32Node.output(0), zero32Node.output(0) },
        structType);
    storeGep0Node = &StoreNonVolatileOperation::CreateNode(
        *gep0Node.output(0),
        *zero16Node.output(0),
        { memoryStateEntryVar.branchArgument[0] },
        4);
  }

  // Subregion 1
  {
    auto & zero32Node = IntegerConstantOperation::createNode(*gammaNode->subregion(1), 32, 0);
    auto & one32Node = IntegerConstantOperation::createNode(*gammaNode->subregion(1), 32, 1);

    auto & gep1Node = GetElementPtrOperation::createNode(
        *baseAddressEntryVar.branchArgument[1],
        { zero32Node.output(0), one32Node.output(0) },
        structType);
    storeGep1Node = &StoreNonVolatileOperation::CreateNode(
        *gep1Node.output(0),
        *zero32Node.output(0),
        { memoryStateEntryVar.branchArgument[1] },
        4);
  }
  auto baseAddressExitVar = gammaNode->AddExitVar(baseAddressEntryVar.branchArgument);
  auto memoryStateExitVar =
      gammaNode->AddExitVar({ storeGep0Node->output(0), storeGep1Node->output(0) });

  auto & gep2Node = GetElementPtrOperation::createNode(
      *baseAddressExitVar.output,
      { zero.output(0), two.output(0) },
      structType);

  auto & zero64Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 64, 0);
  auto & storeGep2Node = StoreNonVolatileOperation::CreateNode(
      *gep2Node.output(0),
      *zero64Node.output(0),
      { memoryStateExitVar.output },
      4);

  auto lambdaOutput = lambdaNode->finalize(
      { &LlvmLambdaOperation::getIOStateArgument(*lambdaNode), storeGep2Node.output(0) });
  GraphExport::Create(*lambdaOutput, "f");

  // Act
  StatisticsCollector statisticsCollector;
  AggregateAllocaSplitting aggregateAllocaSplitting;
  aggregateAllocaSplitting.Run(rvsdgModule, statisticsCollector);

  // Assert
  // Check gep0
  {
    auto & gammaInput =
        gammaNode->mapBranchArgumentToInput(*StoreOperation::AddressInput(*storeGep0Node).origin());
    assertAllocaWithType(*gammaInput.origin(), *bit16Type);
  }

  // Check gep1
  {
    auto & gammaInput =
        gammaNode->mapBranchArgumentToInput(*StoreOperation::AddressInput(*storeGep1Node).origin());
    assertAllocaWithType(*gammaInput.origin(), *bit32Type);
  }

  // Check gep2
  {
    assertAllocaWithType(*StoreOperation::AddressInput(storeGep2Node).origin(), *bit64Type);
  }

  // Check memState
  {
    auto [memoryMergeNode, memoryMergeOperation] =
        TryGetSimpleNodeAndOptionalOp<MemoryStateMergeOperation>(
            *memoryStateEntryVar.input->origin());
    EXPECT_TRUE(memoryMergeNode && memoryMergeOperation);

    EXPECT_EQ(memoryMergeNode->ninputs(), 3u);
  }
}

TEST(AggregateAllocaSplittingTests, thetaTest)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  auto bit16Type = IntegerType::create(16);
  auto bit32Type = IntegerType::create(32);
  const auto pointerType = PointerType::Create();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto structType = StructType::CreateIdentified({ bit16Type, bit32Type }, false);
  const auto functionType =
      FunctionType::Create({ ioStateType, memoryStateType }, { ioStateType, memoryStateType });

  LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode = LambdaNode::Create(
      rvsdg.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));

  auto & one = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 1);
  auto & allocaNode = AllocaOperation::createNode(structType, *one.output(0), 4);

  Node * storeGep0Node = nullptr;
  auto thetaNode = ThetaNode::create(lambdaNode->subregion());
  auto addressLoopVar = thetaNode->AddLoopVar(&AllocaOperation::getPointerOutput(allocaNode));
  auto memoryStateLoopVar =
      thetaNode->AddLoopVar(&AllocaOperation::getMemoryStateOutput(allocaNode));
  {
    auto & zero16Node = IntegerConstantOperation::createNode(*thetaNode->subregion(), 16, 0);
    auto & zero32Node = IntegerConstantOperation::createNode(*thetaNode->subregion(), 32, 0);
    auto & gep0Node = GetElementPtrOperation::createNode(
        *addressLoopVar.pre,
        { zero32Node.output(0), zero32Node.output(0) },
        structType);

    storeGep0Node = &StoreNonVolatileOperation::CreateNode(
        *gep0Node.output(0),
        *zero16Node.output(0),
        { memoryStateLoopVar.pre },
        4);

    memoryStateLoopVar.post->divert_to(storeGep0Node->output(0));
  }

  auto & zero32Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 0);
  auto & gep1Node = GetElementPtrOperation::createNode(
      *addressLoopVar.output,
      { zero32Node.output(0), one.output(0) },
      structType);
  auto & storeGep1Node = StoreNonVolatileOperation::CreateNode(
      *gep1Node.output(0),
      *zero32Node.output(0),
      { memoryStateLoopVar.output },
      4);

  auto lambdaOutput = lambdaNode->finalize(
      { &LlvmLambdaOperation::getIOStateArgument(*lambdaNode), storeGep1Node.output(0) });
  GraphExport::Create(*lambdaOutput, "f");

  // Act
  StatisticsCollector statisticsCollector;
  AggregateAllocaSplitting aggregateAllocaSplitting;
  aggregateAllocaSplitting.Run(rvsdgModule, statisticsCollector);

  // Assert
  // Check gep0
  {
    const auto & tracedOutput =
        traceOutput(*StoreOperation::AddressInput(*storeGep0Node).origin(), false);
    assertAllocaWithType(tracedOutput, *bit16Type);
  }

  // Check gep1
  {
    const auto & tracedOutput =
        traceOutput(*StoreOperation::AddressInput(storeGep1Node).origin(), false);
    assertAllocaWithType(tracedOutput, *bit32Type);
  }

  // Check memstate
  {
    auto [memoryMergeNode, memoryMergeOperation] =
        TryGetSimpleNodeAndOptionalOp<MemoryStateMergeOperation>(
            *memoryStateLoopVar.input->origin());
    EXPECT_TRUE(memoryMergeNode && memoryMergeOperation);

    EXPECT_EQ(memoryMergeNode->ninputs(), 2u);
  }
}

TEST(AggregateAllocaSplittingTest, nestedStructTest)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  auto bit8Type = IntegerType::create(8);
  auto bit12Type = IntegerType::create(12);
  auto bit16Type = IntegerType::create(16);
  auto bit20Type = IntegerType::create(20);
  auto bit32Type = IntegerType::create(32);
  auto bit64Type = IntegerType::create(64);
  auto bit128Type = IntegerType::create(128);

  auto structSmall = StructType::CreateIdentified({ bit12Type, bit16Type }, false);
  auto structBig = StructType::CreateIdentified({ bit32Type, bit64Type }, false);
  auto structType = StructType::CreateIdentified(
      { bit8Type, structSmall, bit20Type, structBig, bit128Type },
      false);

  const auto functionType =
      FunctionType::Create({ ioStateType, memoryStateType }, { ioStateType, memoryStateType });

  LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode = LambdaNode::Create(
      rvsdg.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));

  auto & zeroNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 0);
  auto & oneNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 1);
  auto & twoNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 2);
  auto & threeNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 3);
  auto & fourNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 4);

  auto & allocaNode = AllocaOperation::createNode(structType, *oneNode.output(0), 4);

  auto & gepBit8Node = GetElementPtrOperation::createNode(
      AllocaOperation::getPointerOutput(allocaNode),
      { zeroNode.output(0), zeroNode.output(0) },
      structType);
  auto & bit8ConstantNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 8, 8);
  auto storeGepBit8Node = &StoreNonVolatileOperation::CreateNode(
      *gepBit8Node.output(0),
      *bit8ConstantNode.output(0),
      { &AllocaOperation::getMemoryStateOutput(allocaNode) },
      4);

  auto & gepBit12Node = GetElementPtrOperation::createNode(
      AllocaOperation::getPointerOutput(allocaNode),
      { zeroNode.output(0), oneNode.output(0), zeroNode.output(0) },
      structType);
  auto & bit12ConstantNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 12, 12);
  auto storeGepBit12Node = &StoreNonVolatileOperation::CreateNode(
      *gepBit12Node.output(0),
      *bit12ConstantNode.output(0),
      { &AllocaOperation::getMemoryStateOutput(allocaNode) },
      4);

  auto & gepBit16Node = GetElementPtrOperation::createNode(
      AllocaOperation::getPointerOutput(allocaNode),
      { zeroNode.output(0), oneNode.output(0), oneNode.output(0) },
      structType);
  auto & bit16ConstantNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 16, 16);
  auto storeGepBit16Node = &StoreNonVolatileOperation::CreateNode(
      *gepBit16Node.output(0),
      *bit16ConstantNode.output(0),
      { &AllocaOperation::getMemoryStateOutput(allocaNode) },
      4);

  auto & gepBit20Node = GetElementPtrOperation::createNode(
      AllocaOperation::getPointerOutput(allocaNode),
      { zeroNode.output(0), twoNode.output(0) },
      structType);
  auto & bit20ConstantNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 20, 20);
  auto storeGepBit20Node = &StoreNonVolatileOperation::CreateNode(
      *gepBit20Node.output(0),
      *bit20ConstantNode.output(0),
      { &AllocaOperation::getMemoryStateOutput(allocaNode) },
      4);

  auto & gepBit32Node = GetElementPtrOperation::createNode(
      AllocaOperation::getPointerOutput(allocaNode),
      { zeroNode.output(0), threeNode.output(0), zeroNode.output(0) },
      structType);
  auto & bit32ConstantNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 32);
  auto storeGepBit32Node = &StoreNonVolatileOperation::CreateNode(
      *gepBit32Node.output(0),
      *bit32ConstantNode.output(0),
      { &AllocaOperation::getMemoryStateOutput(allocaNode) },
      4);

  auto & gepBit64Node = GetElementPtrOperation::createNode(
      AllocaOperation::getPointerOutput(allocaNode),
      { zeroNode.output(0), threeNode.output(0), oneNode.output(0) },
      structType);
  auto & bit64ConstantNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 64, 64);
  auto storeGepBit64Node = &StoreNonVolatileOperation::CreateNode(
      *gepBit64Node.output(0),
      *bit64ConstantNode.output(0),
      { &AllocaOperation::getMemoryStateOutput(allocaNode) },
      4);

  auto & gepBit128Node = GetElementPtrOperation::createNode(
      AllocaOperation::getPointerOutput(allocaNode),
      { zeroNode.output(0), fourNode.output(0) },
      structType);
  auto & bit128ConstantNode =
      IntegerConstantOperation::createNode(*lambdaNode->subregion(), 128, 128);
  auto storeGepBit128Node = &StoreNonVolatileOperation::CreateNode(
      *gepBit128Node.output(0),
      *bit128ConstantNode.output(0),
      { &AllocaOperation::getMemoryStateOutput(allocaNode) },
      4);

  auto memoryStateMerge = MemoryStateMergeOperation::Create({ storeGepBit8Node->output(0),
                                                              storeGepBit12Node->output(0),
                                                              storeGepBit16Node->output(0),
                                                              storeGepBit20Node->output(0),
                                                              storeGepBit32Node->output(0),
                                                              storeGepBit64Node->output(0),
                                                              storeGepBit128Node->output(0) });

  auto lambdaOutput = lambdaNode->finalize(
      { &LlvmLambdaOperation::getIOStateArgument(*lambdaNode), memoryStateMerge });
  GraphExport::Create(*lambdaOutput, "f");

  // Act
  StatisticsCollector statisticsCollector;
  AggregateAllocaSplitting aggregateAllocaSplitting;
  aggregateAllocaSplitting.Run(rvsdgModule, statisticsCollector);

  // Assert
  // gepBit8
  {
    const auto & tracedOutput =
        traceOutput(*StoreOperation::AddressInput(*storeGepBit8Node).origin(), false);
    assertAllocaWithType(tracedOutput, *bit8Type);
  }

  // gepBit12
  {
    const auto & tracedOutput =
        traceOutput(*StoreOperation::AddressInput(*storeGepBit12Node).origin(), false);
    assertAllocaWithType(tracedOutput, *bit12Type);
  }

  // gepBit16
  {
    const auto & tracedOutput =
        traceOutput(*StoreOperation::AddressInput(*storeGepBit16Node).origin(), false);
    assertAllocaWithType(tracedOutput, *bit16Type);
  }

  // gepBit20
  {
    const auto & tracedOutput =
        traceOutput(*StoreOperation::AddressInput(*storeGepBit20Node).origin(), false);
    assertAllocaWithType(tracedOutput, *bit20Type);
  }

  // gepBit32
  {
    const auto & tracedOutput =
        traceOutput(*StoreOperation::AddressInput(*storeGepBit32Node).origin(), false);
    assertAllocaWithType(tracedOutput, *bit32Type);
  }

  // gepBit64
  {
    const auto & tracedOutput =
        traceOutput(*StoreOperation::AddressInput(*storeGepBit64Node).origin(), false);
    assertAllocaWithType(tracedOutput, *bit64Type);
  }

  // gepBit128
  {
    const auto & tracedOutput =
        traceOutput(*StoreOperation::AddressInput(*storeGepBit128Node).origin(), false);
    assertAllocaWithType(tracedOutput, *bit128Type);
  }

  // Check memstate
  {
    auto [memoryMergeNode, memoryMergeOperation] =
        TryGetSimpleNodeAndOptionalOp<MemoryStateMergeOperation>(
            *LlvmLambdaOperation::getMemoryStateResult(*lambdaNode).origin());
    EXPECT_TRUE(memoryMergeNode && memoryMergeOperation);

    EXPECT_EQ(memoryMergeNode->ninputs(), 7u);
  }
}

TEST(AggregateAllocaSplittingTests, allocaWithCountBiggerThanOne)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  auto bit32Type = IntegerType::create(32);
  auto bit64Type = IntegerType::create(64);
  const auto pointerType = PointerType::Create();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto structType = StructType::CreateIdentified({ bit32Type, bit64Type }, false);
  const auto functionType =
      FunctionType::Create({ ioStateType, memoryStateType }, { ioStateType, memoryStateType });

  LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode = LambdaNode::Create(
      rvsdg.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));

  auto & zero32Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 0);
  auto & zero64Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 64, 0);
  auto & one32Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 1);
  auto & two32Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 2);
  auto & allocaNode = AllocaOperation::createNode(structType, *two32Node.output(0), 4);

  auto & gepNode = GetElementPtrOperation::createNode(
      *allocaNode.output(0),
      { zero32Node.output(0), one32Node.output(0) },
      structType);
  auto & storeGepNode = StoreNonVolatileOperation::CreateNode(
      *gepNode.output(0),
      *zero64Node.output(0),
      { &AllocaOperation::getMemoryStateOutput(allocaNode) },
      4);

  auto lambdaOutput = lambdaNode->finalize(
      { &LlvmLambdaOperation::getIOStateArgument(*lambdaNode), storeGepNode.output(0) });
  GraphExport::Create(*lambdaOutput, "f");

  // Act
  StatisticsCollector statisticsCollector;
  AggregateAllocaSplitting aggregateAllocaSplitting;
  aggregateAllocaSplitting.Run(rvsdgModule, statisticsCollector);

  // Assert
  // We expect that the GetElementPtrOperation node was not replaced as it has a count that is
  // bigger than one.
  EXPECT_TRUE(Region::containsOperation<GetElementPtrOperation>(*lambdaNode->subregion(), false));
}

TEST(AggregateAllocaSplittingTests, allocaAccessedThroughDifferentGepPointeeType)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  // A struct alloca that is accessed both field-wise through the struct's own type, and through a
  // GEP with a different pointee type, like when multiple small fields are combined into a single
  // larger load, e.g., for passing the struct by value to a function. Such an alloca must not be
  // split, as the wider accesses cannot be mapped onto the individual field allocas.
  auto bit32Type = IntegerType::create(32);
  auto bit64Type = IntegerType::create(64);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto structType = StructType::CreateIdentified({ bit32Type, bit32Type, bit64Type }, false);
  const auto eightbyteType = StructType::CreateIdentified({ bit64Type, bit64Type }, false);
  const auto functionType = FunctionType::Create(
      { ioStateType, memoryStateType },
      { bit64Type, ioStateType, memoryStateType });

  LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode = LambdaNode::Create(
      rvsdg.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));

  auto & zero32Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 0);
  auto & one32Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 1);
  auto & two32Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 2);
  auto & zero64Node = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 64, 0);
  auto & allocaNode = AllocaOperation::createNode(structType, *one32Node.output(0), 8);
  auto & allocaMemoryState = AllocaOperation::getMemoryStateOutput(allocaNode);

  // Field-wise accesses through the struct's own type
  auto & gepTypeNode = GetElementPtrOperation::createNode(
      *allocaNode.output(0),
      { zero32Node.output(0), zero32Node.output(0) },
      structType);
  auto & storeTypeNode = StoreNonVolatileOperation::CreateNode(
      *gepTypeNode.output(0),
      *zero32Node.output(0),
      { &allocaMemoryState },
      4);

  auto & gepVarNode = GetElementPtrOperation::createNode(
      *allocaNode.output(0),
      { zero32Node.output(0), one32Node.output(0) },
      structType);
  auto & storeVarNode = StoreNonVolatileOperation::CreateNode(
      *gepVarNode.output(0),
      *one32Node.output(0),
      { storeTypeNode.output(0) },
      4);

  auto & gepOffsetNode = GetElementPtrOperation::createNode(
      *allocaNode.output(0),
      { zero32Node.output(0), two32Node.output(0) },
      structType);
  auto & storeOffsetNode = StoreNonVolatileOperation::CreateNode(
      *gepOffsetNode.output(0),
      *zero64Node.output(0),
      { storeVarNode.output(0) },
      8);

  // A wider access through a GEP with a different pointee type, combining the two 32-bit fields
  auto & gepEightbyteNode = GetElementPtrOperation::createNode(
      *allocaNode.output(0),
      { zero32Node.output(0), zero32Node.output(0) },
      eightbyteType);
  auto & loadEightbyteNode =
      LoadNonVolatileOperation::CreateNode(*gepEightbyteNode.output(0), {}, bit64Type, 8);

  auto lambdaOutput = lambdaNode->finalize({ &LoadOperation::LoadedValueOutput(loadEightbyteNode),
                                             &LlvmLambdaOperation::getIOStateArgument(*lambdaNode),
                                             storeOffsetNode.output(0) });
  GraphExport::Create(*lambdaOutput, "f");

  // Act
  StatisticsCollector statisticsCollector;
  AggregateAllocaSplitting aggregateAllocaSplitting;
  aggregateAllocaSplitting.Run(rvsdgModule, statisticsCollector);

  // Assert
  // The alloca must not have been split, as the wider access through the differently typed GEP
  // cannot be mapped onto the individual field allocas.
  EXPECT_FALSE(
      Region::containsOperation<MemoryStateMergeOperation>(*lambdaNode->subregion(), false));
  EXPECT_TRUE(Region::containsOperation<GetElementPtrOperation>(*lambdaNode->subregion(), false));

  // The wider load must still read from the original alloca through the eightbyte GEP
  auto [loadNode, loadOperation] = TryGetSimpleNodeAndOptionalOp<LoadNonVolatileOperation>(
      *lambdaNode->GetFunctionResults()[0]->origin());
  EXPECT_NE(loadOperation, nullptr);
  EXPECT_EQ(LoadOperation::AddressInput(*loadNode).origin(), gepEightbyteNode.output(0));
}
