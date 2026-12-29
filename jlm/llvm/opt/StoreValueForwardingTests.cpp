/*
 * Copyright 2026 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/Load.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/operators/Store.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/llvm/ir/Trace.hpp>
#include <jlm/llvm/opt/StoreValueForwarding.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/delta.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/node.hpp>
#include <jlm/rvsdg/Phi.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/SimpleNode.hpp>
#include <jlm/rvsdg/TestType.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/UnitType.hpp>
#include <jlm/rvsdg/view.hpp>
#include <jlm/util/Statistics.hpp>

static void
RunStoreValueForwarding(jlm::llvm::LlvmRvsdgModule & rvsdgModule)
{
  jlm::util::StatisticsCollector statisticsCollector;
  jlm::llvm::StoreValueForwarding storeValueForwarding;
  storeValueForwarding.Run(rvsdgModule, statisticsCollector);
}

TEST(StoreValueForwardingTests, NestedAllocas)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Create a function that looks like
   * int func(io0, mem0) {
   *   p, memP0 = ALLOCA[ptr]
   *   a, memA0 = ALLOCA[int]
   *   memP1, memA1 = STORE p, a, memP0, memA0
   *   memP2, memA2 = STORE a, 20, memP1, memA1
   *   a0, memP3, memA3 = LOAD p, memP2, memA2
   *   v1, memP4, memA4 = LOAD a0, memP3, memA3
   *   return v1, io0, mem0
   * }
   *
   * After StoreValueForwarding, both ALLOCAs should be gone, and the return value should be 20
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto intType = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { intType, ioStateType, memoryStateType });

  // Setup the function "func"
  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  const auto io0 = lambdaNode.GetFunctionArguments()[0];
  const auto mem0 = lambdaNode.GetFunctionArguments()[1];

  auto & constantOne = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 1);
  auto allocaPOutputs = AllocaOperation::create(intType, constantOne.output(0), 4);
  auto allocaAOutputs = AllocaOperation::create(intType, constantOne.output(0), 4);

  // Create constant 20 for the second STORE
  auto & constantTwenty = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 20);

  // STORE p, a, memP0, memA0
  auto & storePANode = StoreNonVolatileOperation::CreateNode(
      *allocaPOutputs[0],
      *allocaAOutputs[0],
      { allocaPOutputs[1], allocaAOutputs[1] },
      4);

  // STORE a, 20, memP1, memA1
  auto & storeA20Node = StoreNonVolatileOperation::CreateNode(
      *allocaAOutputs[0],
      *constantTwenty.output(0),
      { storePANode.output(0), storePANode.output(1) },
      4);

  // LOAD p, memP2, memA2
  auto & loadPNode = LoadNonVolatileOperation::CreateNode(
      *allocaPOutputs[0],
      { storeA20Node.output(0), storeA20Node.output(1) },
      pointerType,
      8);

  // LOAD a0, memP3, memA3
  auto & loadA0Node = LoadNonVolatileOperation::CreateNode(
      *loadPNode.output(0),
      { loadPNode.output(1), loadPNode.output(2) },
      intType,
      4);

  lambdaNode.finalize({ loadA0Node.output(0), io0, mem0 });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Assert

  // Both ALLOCAs should be gone, and only the LOAD of q should remain.
  size_t allocaCount = 0;
  size_t storeCount = 0;
  size_t loadCount = 0;

  for (auto & node : lambdaNode.subregion()->Nodes())
  {
    if (is<AllocaOperation>(&node))
      allocaCount++;
    else if (is<StoreOperation>(&node))
      storeCount++;
    else if (is<LoadOperation>(&node))
      loadCount++;
  }
  EXPECT_EQ(allocaCount, 0u);
  EXPECT_EQ(storeCount, 0u);
  EXPECT_EQ(loadCount, 0u);

  // Verify that the return value is a constant 20
  const auto & result = *lambdaNode.GetFunctionResults()[0]->origin();
  const auto resultValue = tryGetConstantSignedInteger(result);
  EXPECT_EQ(resultValue, 20u);
}

TEST(StoreValueForwardingTests, GetElementPointerOffsets)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Create a function that looks like
   * int func(io0, mem0) {
   *   a, memA0 = ALLOCA[bits32], 2
   *   memA1 = STORE[bits32] a, 40, memA0
   *   b = GetElementPointer a, bits32[1]
   *   memA2 = STORE[bits32] b, 20, memA1
   *   l1, memA3 = LOAD[bits64] a , memA2
   *   l2, memA4 = LOAD[bits32] a , memA3
   *   c = GetElementPointer[byte] a, 4
   *   l3, memA5 = LOAD[bits32] c, memA4
   *   return l1, l2, l3, io0, mem0
   * }
   *
   * After StoreValueForwarding, the LOAD of l2 and l3 should be gone,
   * and be replaced by constant values 40 and 20, respectively
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto bits32Type = IntegerType::create(32);
  const auto bits64Type = IntegerType::create(64);
  const auto byteType = IntegerType::create(8);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits64Type, bits32Type, bits32Type, ioStateType, memoryStateType });

  // Setup the function "func"
  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  const auto io0 = lambdaNode.GetFunctionArguments()[0];
  const auto mem0 = lambdaNode.GetFunctionArguments()[1];

  auto & constantTwo = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 2);
  auto allocaAOutputs = AllocaOperation::create(bits32Type, constantTwo.output(0), 4);

  // Create constant 40 and 20 for the STOREs
  auto & constantTwenty = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 20);
  auto & constantForty = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 40);

  // STORE a, 40, memA0
  auto & storeA40Node = StoreNonVolatileOperation::CreateNode(
      *allocaAOutputs[0],
      *constantForty.output(0),
      { allocaAOutputs[1] },
      4);

  // b = GetElementPointer a, bits32[1]
  auto & constantOne = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 1);
  auto gepBOutput =
      GetElementPtrOperation::create(allocaAOutputs[0], { constantOne.output(0) }, bits32Type);

  // STORE b, 20, memA1
  auto & storeB20Node = StoreNonVolatileOperation::CreateNode(
      *gepBOutput,
      *constantTwenty.output(0),
      { storeA40Node.output(0) },
      4);

  // l1, memA3 = LOAD[bits64] a, memA2
  auto & loadL1Node = LoadNonVolatileOperation::CreateNode(
      *allocaAOutputs[0],
      { storeB20Node.output(0) },
      bits64Type,
      8);

  // l2, memA4 = LOAD[bits32] a, memA3
  auto & loadL2Node = LoadNonVolatileOperation::CreateNode(
      *allocaAOutputs[0],
      { loadL1Node.output(1) },
      bits32Type,
      4);

  // c = GetElementPointer[byte] a, 4
  auto & constantFour = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 4);
  auto gepCOutput =
      GetElementPtrOperation::create(allocaAOutputs[0], { constantFour.output(0) }, byteType);

  // l3, memA5 = LOAD[bits32] c, memA4
  auto & loadL3Node =
      LoadNonVolatileOperation::CreateNode(*gepCOutput, { loadL2Node.output(1) }, bits32Type, 4);

  lambdaNode.finalize(
      { loadL1Node.output(0), loadL2Node.output(0), loadL3Node.output(0), io0, mem0 });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Assert

  // The two stores should still be there, but only l1 should be the only LOAD
  size_t storeCount = 0;
  size_t loadCount = 0;

  for (auto & node : lambdaNode.subregion()->Nodes())
  {
    if (is<StoreOperation>(&node))
      storeCount++;
    else if (is<LoadOperation>(&node))
      loadCount++;
  }
  EXPECT_EQ(storeCount, 2u);
  EXPECT_EQ(loadCount, 1u);

  // Verify that the last two return values are constants 40 and 20
  const auto results = lambdaNode.GetFunctionResults();
  const auto r1 = tryGetConstantSignedInteger(*results[0]->origin());
  const auto r2 = tryGetConstantSignedInteger(*results[1]->origin());
  const auto r3 = tryGetConstantSignedInteger(*results[2]->origin());
  EXPECT_FALSE(r1.has_value());
  EXPECT_EQ(r2, 40u);
  EXPECT_EQ(r3, 20u);
}

TEST(StoreValueForwardingTests, RoutingIn)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Create a function that looks like
   * int func(q[ptr], io0, mem0) {
   *   mem1 = STORE[bits32] q, 40, mem0
   *   _, mem7, l3 = theta q, mem1, undef
   *     [q1, mem2, _] {
   *       pred = CTRL(0)
   *       l2, mem6 = gamma pred, q1, mem2
   *         [q2, mem3]{
   *             l1, mem4 = LOAD[bits32] q2, mem3
   *         }[l1, mem4]
   *         [q3, mem5]{
   *             l2 = IntegerConstantOperation(70)
   *         }[l2, mem5]
   *     }[pred, q1, mem6, l2]
   *   return l3, io0, mem7
   * }
   *
   * After StoreValueForwarding, the LOAD should be gone, and the 40 be routed in to the gamma
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto unitType = rvsdg::UnitType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  // Setup the function "func"
  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  auto & q = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  // Create constant 40 for the STORE
  auto & constantForty = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 40);

  // mem1 = STORE[bits32] q, 40, mem0
  auto & storeQ40Node =
      StoreNonVolatileOperation::CreateNode(q, *constantForty.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeQ40Node).begin();

  // Create theta node structure
  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());

  auto qLoopVar = thetaNode.AddLoopVar(&q);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);
  auto undefL = UndefValueOperation::Create(*lambdaNode.subregion(), bits32Type);
  auto lLoopVar = thetaNode.AddLoopVar(undefL);

  // Create gamma node inside theta
  auto & predicate = *thetaNode.predicate()->origin();
  auto & gammaNode = rvsdg::GammaNode::Create(predicate, 2, { unitType, unitType });

  auto qEntryVar = gammaNode.AddEntryVar(qLoopVar.pre);
  auto memEntryVar = gammaNode.AddEntryVar(memLoopVar.pre);

  // Create first gamma case: LOAD operation
  auto & loadNode = LoadNonVolatileOperation::CreateNode(
      *qEntryVar.branchArgument[0],
      { memEntryVar.branchArgument[0] },
      bits32Type,
      4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  auto & mem4 = *LoadOperation::MemoryStateOutputs(loadNode).begin();

  // Create second gamma case: constant 70
  auto & gammaSubregion1 = *gammaNode.subregion(1);
  auto & constantSeventy = IntegerConstantOperation::createNode(gammaSubregion1, 32, 70);

  // Create gamma exit variables
  auto lExitVar = gammaNode.AddExitVar({ &loadedValue, constantSeventy.output(0) });
  auto memExitVar = gammaNode.AddExitVar({ &mem4, memEntryVar.branchArgument[1] });

  // route theta results
  memLoopVar.post->divert_to(memExitVar.output);
  lLoopVar.post->divert_to(lExitVar.output);

  // Finalize lambda node
  lambdaNode.finalize({ lLoopVar.output, &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Act
  RunStoreValueForwarding(rvsdgModule);

  std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Assert

  // The result in gamma region 0 should be the constant 40
  auto & branch0Result = *lExitVar.branchResult[0]->origin();
  auto resultValue = tryGetConstantSignedInteger(branch0Result);
  EXPECT_EQ(resultValue, 40u);

  // The result should be routed in from the constant 40 node
  auto & resultTraced = jlm::llvm::traceOutput(branch0Result, false);
  EXPECT_EQ(&resultTraced, &jlm::llvm::traceOutput(*constantForty.output(0), false));
}

TEST(StoreValueForwardingTests, RouteOut)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Create a function that looks like
   * int func(q[ptr], io0, mem0) {
   *   mem1 = STORE[bits32] q, 40, mem0
   *   _, mem7 = theta q, mem1
   *     [q1, mem2] {
   *       pred = CTRL(0)
   *       mem6 = gamma pred, q1, mem2
   *         [_, q2, mem3]{
   *             mem4 = STORE[bits32] q2, 20, mem3
   *         }[mem4]
   *         [_, _, mem5]{
   *             // empty region
   *         }[mem5]
   *     }[pred, q1, mem6]
   *   l1, mem8 = LOAD[bits32] q, mem7
   *   return l1, io0, mem8
   * }
   *
   * After StoreValueForwarding, the LOAD should be gone.
   * The function return value should be a loop output, which leads to a gamma output,
   * which is a constant 20 in the 0th region, and invariant in the 1st region.
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto unitType = rvsdg::UnitType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  // Setup the function "func"
  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  auto & q = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  // Create constant 40 for the first STORE
  auto & constantForty = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 40);

  // mem1 = STORE[bits32] q, 40, mem0
  auto & storeQ40Node =
      StoreNonVolatileOperation::CreateNode(q, *constantForty.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeQ40Node).begin();

  // Create theta node structure
  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());

  auto qLoopVar = thetaNode.AddLoopVar(&q);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);

  // Create gamma node inside theta
  auto & predicate = *thetaNode.predicate()->origin();
  auto & gammaNode = rvsdg::GammaNode::Create(predicate, 2, { unitType, unitType });

  auto qEntryVar = gammaNode.AddEntryVar(qLoopVar.pre);
  auto memEntryVar = gammaNode.AddEntryVar(memLoopVar.pre);

  // Create first gamma case: STORE operation
  auto & gammaSubregion0 = *gammaNode.subregion(0);
  auto & constantTwenty = IntegerConstantOperation::createNode(gammaSubregion0, 32, 20);
  auto & storeQ20Node = StoreNonVolatileOperation::CreateNode(
      *qEntryVar.branchArgument[0],
      *constantTwenty.output(0),
      { memEntryVar.branchArgument[0] },
      4);
  auto & mem4 = *StoreOperation::MemoryStateOutputs(storeQ20Node).begin();

  // Create gamma exit variables
  auto memExitVar = gammaNode.AddExitVar({ &mem4, memEntryVar.branchArgument[1] });

  // route theta results
  memLoopVar.post->divert_to(memExitVar.output);

  // l1, mem8 = LOAD[bits32] q, mem7
  auto & loadNode =
      LoadNonVolatileOperation::CreateNode(*qLoopVar.output, { memLoopVar.output }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  auto & mem8 = *LoadOperation::MemoryStateOutputs(loadNode).begin();

  // Finalize lambda node
  lambdaNode.finalize({ &loadedValue, &io0, &mem8 });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Assert

  // The LOAD should be gone, and the result should be routed through the gamma
  const auto & resultOrigin = *lambdaNode.GetFunctionResults()[0]->origin();
  const auto loopVar = thetaNode.MapOutputLoopVar(resultOrigin);

  // Inside the theta, the loop variable should come straight from the gamma
  const auto & postOrigin = *loopVar.post->origin();
  const auto exitVar = gammaNode.MapOutputExitVar(postOrigin);
  // In the 0th subregion, the output should be a constant integer
  const auto constInteger =
      jlm::llvm::tryGetConstantSignedInteger(*exitVar.branchResult[0]->origin());
  EXPECT_EQ(constInteger, 20u);

  // In the 1st subregion, the output should be traced back to the loop var input
  const auto & traced1stRegionOrigin =
      jlm::llvm::traceOutput(*exitVar.branchResult[1]->origin(), false);
  const auto loopVar2 = thetaNode.MapPreLoopVar(traced1stRegionOrigin);
  EXPECT_EQ(loopVar.pre, loopVar2.pre);

  const auto constInputInteger = jlm::llvm::tryGetConstantSignedInteger(*loopVar.input->origin());
  EXPECT_EQ(constInputInteger, 40u);
}

TEST(StoreValueForwardingTests, RouteAroundLoadLoop)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Checks that StoreValueForwarding avoids routing values through loops with no stores.
   * The inner LOAD needs to have a loop variable created to provide the value,
   * but the outer LOAD should be directly replaced by the constant 40.
   *
   * Create a function that looks like
   * int func(q[ptr], io0, mem0) {
   *   mem1 = STORE[bits32] q, 40, mem0
   *   u1 = undef[bits32]
   *   _, mem4, l2 = theta q, mem1, u1
   *     [q1, mem2, _] {
   *       pred = CTRL(0)
   *       l1, mem3 = LOAD[bits32], q1, mem2
   *     }[pred, q1, mem3, l1]
   *   l3, mem5 = LOAD[bits32] q, mem4
   *   add1 = ADD l2, l3
   *   return add1, io0, mem5
   * }
   */
  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  // Setup the function "func"
  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  auto & q = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  // mem1 = STORE[bits32] q, 40, mem0
  auto & constantForty = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 40);
  auto & storeQ40Node =
      StoreNonVolatileOperation::CreateNode(q, *constantForty.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeQ40Node).begin();

  // _, mem4, l2 = theta q, mem1, undef
  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto qLoopVar = thetaNode.AddLoopVar(&q);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);
  auto undefL = UndefValueOperation::Create(*lambdaNode.subregion(), bits32Type);
  auto lLoopVar = thetaNode.AddLoopVar(undefL);

  auto & loadInLoopNode =
      LoadNonVolatileOperation::CreateNode(*qLoopVar.pre, { memLoopVar.pre }, bits32Type, 4);
  auto & l1 = LoadOperation::LoadedValueOutput(loadInLoopNode);
  auto & mem3 = *LoadOperation::MemoryStateOutputs(loadInLoopNode).begin();

  lLoopVar.post->divert_to(&l1);
  memLoopVar.post->divert_to(&mem3);

  // l3, mem5 = LOAD[bits32] q, mem4
  auto & loadAfterLoopNode =
      LoadNonVolatileOperation::CreateNode(q, { memLoopVar.output }, bits32Type, 4);
  auto & l3 = LoadOperation::LoadedValueOutput(loadAfterLoopNode);
  auto & mem5 = *LoadOperation::MemoryStateOutputs(loadAfterLoopNode).begin();

  // add1 = ADD l2, l3
  auto & addNode = IntegerAddOperation::createNode(32, *lLoopVar.output, l3);
  auto & add1 = *addNode.output(0);

  // return add1, io0, mem5
  lambdaNode.finalize({ &add1, &io0, &mem5 });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  std::cout << rvsdg::view(&rvsdgModule.Rvsdg().GetRootRegion()) << std::endl;

  // Act
  RunStoreValueForwarding(rvsdgModule);

  std::cout << rvsdg::view(&rvsdgModule.Rvsdg().GetRootRegion()) << std::endl;

  // Assert

  // The value replacing l2 should lead to a loop output variable,
  // whose post origin is an invariant loop variable
  const auto & addLhsOrigin = *addNode.input(0)->origin();
  const auto loopVar1 = thetaNode.MapOutputLoopVar(addLhsOrigin);
  const auto loopVar2 = thetaNode.MapPreLoopVar(*loopVar1.post->origin());
  EXPECT_TRUE(rvsdg::ThetaLoopVarIsInvariant(loopVar2));
  EXPECT_EQ(tryGetConstantSignedInteger(*loopVar2.input->origin()), 40u);

  // The value replacing l3 should come from the constant directly, not a theta output.
  const auto & addRhsOrigin = *addNode.input(1)->origin();
  EXPECT_EQ(tryGetConstantSignedInteger(addRhsOrigin), 40u);
  EXPECT_EQ(rvsdg::TryGetOwnerNode<rvsdg::ThetaNode>(addRhsOrigin), nullptr);
}

TEST(StoreValueForwardingTests, RouteUninitialized)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Checks that StoreValueForwarding creates Undef nodes when forwarding from memory
   * that has not been stored to since it was allocated.
   *
   * Create a function that looks like
   * int func(io0, mem0) {
   *   a, mem1 = ALLOCA[bits32], 1
   *   pred = CTRL(0)
   *   mem5 = gamma prec, a, mem1
   *     [_, a1, mem2] {
   *       mem3 = STORE a1, 20, mem2
   *     }[mem3]
   *     [_, a2, mem4] {
   *       // Nothing happens in this gamma branch
   *     }[mem4]
   *   ld, mem6 = LOAD[bits32] a, mem5
   *   return ld, io0, mem0
   * }
   *
   * After StoreValueForwarding, the returned value should originate from a gamma output,
   * which provides a constant integer 20 in the left region, and an undef node in the right branch.
   */
  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto unitType = rvsdg::UnitType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  auto & io0 = *lambdaNode.GetFunctionArguments()[0];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[1];

  // a, mem1 = ALLOCA[bits32], 1
  auto & constantOne = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 1);
  auto allocaAOutputs = AllocaOperation::create(bits32Type, constantOne.output(0), 4);

  // pred = CTRL(0)
  auto & predicate = rvsdg::ControlConstantOperation::create(*lambdaNode.subregion(), 2, 0);

  // mem5 = gamma pred, a, mem1
  auto & gammaNode = rvsdg::GammaNode::Create(predicate, 2, { unitType, unitType });
  auto aEntryVar = gammaNode.AddEntryVar(allocaAOutputs[0]);
  auto memEntryVar = gammaNode.AddEntryVar(allocaAOutputs[1]);

  // [_, a1, mem2] { mem3 = STORE a1, 20, mem2 }[mem3]
  auto & gammaSubregion0 = *gammaNode.subregion(0);
  auto & constantTwenty = IntegerConstantOperation::createNode(gammaSubregion0, 32, 20);
  auto & storeA20Node = StoreNonVolatileOperation::CreateNode(
      *aEntryVar.branchArgument[0],
      *constantTwenty.output(0),
      { memEntryVar.branchArgument[0] },
      4);
  auto & mem3 = *StoreOperation::MemoryStateOutputs(storeA20Node).begin();

  // [_, a2, mem4] { }[mem4]
  auto memExitVar = gammaNode.AddExitVar({ &mem3, memEntryVar.branchArgument[1] });

  // ld, mem6 = LOAD[bits32] a, mem5
  auto & loadNode = LoadNonVolatileOperation::CreateNode(
      *allocaAOutputs[0],
      { memExitVar.output },
      bits32Type,
      4);
  auto & ld = LoadOperation::LoadedValueOutput(loadNode);

  lambdaNode.finalize({ &ld, &io0, &mem0 });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  const auto & resultOrigin = *lambdaNode.GetFunctionResults()[0]->origin();
  EXPECT_NE(rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(resultOrigin), nullptr);

  const auto exitVar = gammaNode.MapOutputExitVar(resultOrigin);
  EXPECT_EQ(jlm::llvm::tryGetConstantSignedInteger(*exitVar.branchResult[0]->origin()), 20u);
  const auto [undefNode, undefOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<UndefValueOperation>(*exitVar.branchResult[1]->origin());
  EXPECT_TRUE(undefNode && undefOperation);
}

TEST(StoreValueForwardingTests, GepInLoop)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Checks that StoreValueForwarding handles GetElementPointer operations,
   * and is able to distinguish between different offsets into the same memory region.
   *
   * Creates a function that looks like
   * int func() {
   *   int a[4]; // Alloca of type int[4]
   *
   *   int* a2 = &a[2];
   *   int* a3 = &a[3];
   *   *a2 = 20;
   *   *a3 = 30;
   *
   *   do {
   *     int loaded = *a2;
   *     int* a1 = &a[1];
   *     int* a22 = &a1[1];
   *     *a22 = loaded + 1;
   *     *a1 = 10;
   *   } while(0);
   *
   *   return *a2 + *a3;
   * }
   *
   * After StoreValueForwarding, all loads should be removed, and the load of a3
   * should not go via the theta node at all.
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto intArrayType = ArrayType::Create(bits32Type, 4);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  auto & io0 = *lambdaNode.GetFunctionArguments()[0];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[1];

  auto & constantZero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);
  auto & constantOne = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 1);
  auto & constantTwo = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 2);
  auto & constantThree = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 3);
  auto & constantTwenty = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 20);
  auto & constantThirty = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 30);

  // a, mem1 = ALLOCA[int[4]], 1
  auto allocaAOutputs = AllocaOperation::create(intArrayType, constantOne.output(0), 4);

  // a2 = &a[2], a3 = &a[3]
  auto a2 = GetElementPtrOperation::create(
      allocaAOutputs[0],
      { constantZero.output(0), constantTwo.output(0) },
      intArrayType);
  auto a3 = GetElementPtrOperation::create(
      allocaAOutputs[0],
      { constantZero.output(0), constantThree.output(0) },
      intArrayType);

  // *a2 = 20; *a3 = 30;
  auto & storeA220Node = StoreNonVolatileOperation::CreateNode(
      *a2,
      *constantTwenty.output(0),
      { allocaAOutputs[1] },
      4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeA220Node).begin();
  auto & storeA330Node =
      StoreNonVolatileOperation::CreateNode(*a3, *constantThirty.output(0), { &mem1 }, 4);
  auto & mem2 = *StoreOperation::MemoryStateOutputs(storeA330Node).begin();

  // do { ... } while (0)
  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto aLoopVar = thetaNode.AddLoopVar(allocaAOutputs[0]);
  auto a2LoopVar = thetaNode.AddLoopVar(a2);
  auto memLoopVar = thetaNode.AddLoopVar(&mem2);

  // loaded = *a2;
  auto & loadInLoopNode =
      LoadNonVolatileOperation::CreateNode(*a2LoopVar.pre, { memLoopVar.pre }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadInLoopNode);
  auto & mem3 = *LoadOperation::MemoryStateOutputs(loadInLoopNode).begin();

  // a1 = &a[1]; a22 = &a1[1];
  auto & constantOneInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 1);
  auto a1 =
      GetElementPtrOperation::create(aLoopVar.pre, { constantOneInLoop.output(0) }, bits32Type);
  auto a22 = GetElementPtrOperation::create(a1, { constantOneInLoop.output(0) }, bits32Type);

  // *a22 = loaded + 1;
  auto & addLoadedOneNode =
      IntegerAddOperation::createNode(32, loadedValue, *constantOneInLoop.output(0));
  auto & incrementedValue = *addLoadedOneNode.output(0);
  auto & storeA22Node = StoreNonVolatileOperation::CreateNode(*a22, incrementedValue, { &mem3 }, 4);
  auto & mem4 = *StoreOperation::MemoryStateOutputs(storeA22Node).begin();

  // *a1 = 10;
  auto & constantTen = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 10);
  auto & storeA1Node =
      StoreNonVolatileOperation::CreateNode(*a1, *constantTen.output(0), { &mem4 }, 4);
  auto & mem5 = *StoreOperation::MemoryStateOutputs(storeA1Node).begin();

  memLoopVar.post->divert_to(&mem5);

  // return *a2 + *a3;
  auto & loadAfterLoopA2Node =
      LoadNonVolatileOperation::CreateNode(*a2, { memLoopVar.output }, bits32Type, 4);
  auto & loadedA2 = LoadOperation::LoadedValueOutput(loadAfterLoopA2Node);
  auto & mem6 = *LoadOperation::MemoryStateOutputs(loadAfterLoopA2Node).begin();
  auto & loadAfterLoopA3Node = LoadNonVolatileOperation::CreateNode(*a3, { &mem6 }, bits32Type, 4);
  auto & loadedA3 = LoadOperation::LoadedValueOutput(loadAfterLoopA3Node);
  auto & addResultNode = IntegerAddOperation::createNode(32, loadedA2, loadedA3);
  auto & resultValue = *addResultNode.output(0);

  lambdaNode.finalize({ &resultValue, &io0, &mem0 });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Act
  RunStoreValueForwarding(rvsdgModule);

  std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Assert

  // Check that the load of a[2] inside the loop is replaced by a loop variable
  // which takes 20 as its initial value, and loaded + 1 as its post origin
  const auto & loadedInLoopOrigin = *addLoadedOneNode.input(0)->origin();
  const auto loadedLoopVar = thetaNode.MapPreLoopVar(loadedInLoopOrigin);
  EXPECT_EQ(jlm::llvm::tryGetConstantSignedInteger(*loadedLoopVar.input->origin()), 20u);
  EXPECT_EQ(loadedLoopVar.post->origin(), addLoadedOneNode.output(0));

  // Check that the final load of a[2] is replaced by the value of loaded + 1 in the loop
  const auto & addLhsOrigin = *addResultNode.input(0)->origin();
  const auto a2ResultLoopVar = thetaNode.MapOutputLoopVar(addLhsOrigin);
  EXPECT_EQ(a2ResultLoopVar.post->origin(), addLoadedOneNode.output(0));

  // Check that the final load of a[3] is directly attached to the constant 30,
  // and that it does not go via an invariant loop variable
  const auto & addRhsOrigin = *addResultNode.input(1)->origin();
  EXPECT_EQ(tryGetConstantSignedInteger(addRhsOrigin), 30u);
}

TEST(StoreValueForwardingTests, LoadForwarding)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Creates an RVSDG that looks like
   *
   * lambda [p:ptr, io, mem0] {
   *   l1, mem1 = load[uint32] p, mem0
   *   l2, mem2 = load[uint32] p, mem1
   *   add0 = add l1, l2
   * } [add0, io, mem2]
   *
   * and validates that only one load remains after running StoreValueForwarding.
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  auto & load1Node = LoadNonVolatileOperation::CreateNode(p, { &mem0 }, bits32Type, 4);
  auto & l1 = LoadOperation::LoadedValueOutput(load1Node);
  auto & mem1 = *LoadOperation::MemoryStateOutputs(load1Node).begin();

  auto & load2Node = LoadNonVolatileOperation::CreateNode(p, { &mem1 }, bits32Type, 4);
  auto & l2 = LoadOperation::LoadedValueOutput(load2Node);
  auto & mem2 = *LoadOperation::MemoryStateOutputs(load2Node).begin();

  auto & addNode = IntegerAddOperation::createNode(32, l1, l2);
  auto & add0 = *addNode.output(0);

  lambdaNode.finalize({ &add0, &io0, &mem2 });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t loadCount = 0;
  for (auto & node : lambdaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      loadCount++;
  }
  EXPECT_EQ(loadCount, 1u);

  const auto & addLhsOrigin = jlm::llvm::traceOutput(*addNode.input(0)->origin(), false);
  const auto & addRhsOrigin = jlm::llvm::traceOutput(*addNode.input(1)->origin(), false);
  EXPECT_EQ(&addLhsOrigin, &l1);
  EXPECT_EQ(&addRhsOrigin, &l1);

  const auto & memoryResultOrigin =
      jlm::llvm::traceOutput(*lambdaNode.GetFunctionResults()[2]->origin(), false);
  EXPECT_EQ(&memoryResultOrigin, &mem1);
}

TEST(StoreValueForwardingTests, LoadForwardingIntoTheta)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Creates an RVSDG that looks like
   *
   * lambda [p:ptr, io, mem0] {
   *   l1, mem1 = load[uint32] p, mem0
   *
   *   _, sum, mem4 = theta p, l1, mem1 [pInner, sumInner, mem2] {
   *     l2, mem3 = load[uint32] pInner, mem2
   *     sum2 = add sumInner, l2
   *     constant100 = IntegerConstantValue[100: uint32]
   *     compare = SignedLessThan sum2, constant100
   *     predicate = MATCH[1->1, 0] compare
   *   }[predicate, pInner, sum2, mem3]
   *
   * } [sum, io, mem4]
   *
   * and validates that the load inside the theta gets removed by forwarding.
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  auto & load1Node = LoadNonVolatileOperation::CreateNode(p, { &mem0 }, bits32Type, 4);
  auto & l1 = LoadOperation::LoadedValueOutput(load1Node);
  auto & mem1 = *LoadOperation::MemoryStateOutputs(load1Node).begin();

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto pLoopVar = thetaNode.AddLoopVar(&p);
  auto sumLoopVar = thetaNode.AddLoopVar(&l1);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);

  auto & load2Node =
      LoadNonVolatileOperation::CreateNode(*pLoopVar.pre, { memLoopVar.pre }, bits32Type, 4);
  auto & l2 = LoadOperation::LoadedValueOutput(load2Node);
  auto & mem3 = *LoadOperation::MemoryStateOutputs(load2Node).begin();

  auto & addNode = IntegerAddOperation::createNode(32, *sumLoopVar.pre, l2);
  auto & sum2 = *addNode.output(0);

  auto & constant100 = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 100);
  auto & sltNode = IntegerSltOperation::createNode(32, sum2, *constant100.output(0));
  const auto predicate = MatchOperation::Create(*sltNode.output(0), { { 1, 1 } }, 0, 2);

  thetaNode.set_predicate(predicate);
  sumLoopVar.post->divert_to(&sum2);
  memLoopVar.post->divert_to(&mem3);

  lambdaNode.finalize({ sumLoopVar.output, &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t lambdaLoadCount = 0;
  for (auto & node : lambdaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      lambdaLoadCount++;
  }
  EXPECT_EQ(lambdaLoadCount, 1u);

  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 0u);

  const auto & addLhsOrigin = jlm::llvm::traceOutput(*addNode.input(0)->origin(), false);
  EXPECT_EQ(&addLhsOrigin, sumLoopVar.pre);

  const auto & addRhsOrigin = *addNode.input(1)->origin();
  const auto forwardedLoopVar = thetaNode.MapPreLoopVar(addRhsOrigin);
  EXPECT_TRUE(rvsdg::ThetaLoopVarIsInvariant(forwardedLoopVar));
  EXPECT_EQ(forwardedLoopVar.input->origin(), &l1);
  EXPECT_EQ(&jlm::llvm::traceOutput(addRhsOrigin, false), &l1);

  const auto & memoryResultOrigin =
      jlm::llvm::traceOutput(*lambdaNode.GetFunctionResults()[2]->origin(), false);
  EXPECT_EQ(&memoryResultOrigin, &mem1);
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithIntegerConstant)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  const auto pointerType = PointerType::Create();
  const auto integer8Type = IntegerType::create(8);
  const auto integer32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { integer32Type, integer8Type, ioStateType, memStateType });

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(integer32Type, true, pointerType));
  auto & four = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 4);
  auto & deltaOutput = deltaNode->finalize(four.output(0));

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaOutput);

  auto & load32Node = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, integer32Type, 4);
  auto & load8Node = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, integer8Type, 4);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(load32Node),
                        &LoadOperation::LoadedValueOutput(load8Node),
                        &jlm::llvm::LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &jlm::llvm::LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  {
    auto [intNode0, intOperation0] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
        *lambdaNode.GetFunctionResults()[0]->origin());
    ASSERT_NE(intOperation0, nullptr);
    EXPECT_EQ(*intNode0->output(0)->Type(), *integer32Type);
    EXPECT_EQ(intOperation0->Representation().nbits(), 32u);
    EXPECT_EQ(intOperation0->Representation().to_uint(), 4u);
  }

  {
    auto [truncNode, truncOperation] = TryGetSimpleNodeAndOptionalOp<TruncOperation>(
        *lambdaNode.GetFunctionResults()[1]->origin());
    ASSERT_NE(truncOperation, nullptr);
    auto [intNode1, intOperation1] =
        TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*truncNode->input(0)->origin());
    ASSERT_NE(intOperation1, nullptr);
    EXPECT_EQ(*truncNode->output(0)->Type(), *integer8Type);
    EXPECT_EQ(intOperation1->Representation().nbits(), 32u);
    EXPECT_EQ(intOperation1->Representation().to_uint(), 4u);
  }
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithAggregateZeroConstant)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  const auto pointerType = PointerType::Create();
  const auto integer32Type = IntegerType::create(32);
  const auto fixedVectorType = FixedVectorType::Create(integer32Type, 4);
  const auto floatType = FloatingPointType::Create(fpsize::flt);
  const auto doubleType = FloatingPointType::Create(fpsize::dbl);
  const auto structType = StructType::CreateIdentified(
      "struct",
      { integer32Type, pointerType, fixedVectorType, floatType, doubleType },
      false);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { integer32Type,
        pointerType,
        fixedVectorType,
        floatType,
        doubleType,
        ioStateType,
        memStateType });

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(structType, true, pointerType));
  auto aggregateZero = ConstantAggregateZeroOperation::Create(*deltaNode->subregion(), structType);
  auto & deltaOutput = deltaNode->finalize(aggregateZero);

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaOutput);

  auto & zeroNode = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);
  auto & oneNode = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 1);
  auto & twoNode = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 2);
  auto & threeNode = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 3);
  auto & fourNode = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 4);

  auto & gep0Node = GetElementPtrOperation::createNode(
      *ctxVar.inner,
      { zeroNode.output(0), zeroNode.output(0) },
      structType);
  auto & load32Node =
      LoadNonVolatileOperation::CreateNode(*gep0Node.output(0), {}, integer32Type, 4);

  auto & gep1Node = GetElementPtrOperation::createNode(
      *ctxVar.inner,
      { zeroNode.output(0), oneNode.output(0) },
      structType);
  auto & loadPtrNode =
      LoadNonVolatileOperation::CreateNode(*gep1Node.output(0), {}, pointerType, 4);

  auto & gep2Node = GetElementPtrOperation::createNode(
      *ctxVar.inner,
      { zeroNode.output(0), twoNode.output(0) },
      structType);
  auto & loadV32Node =
      LoadNonVolatileOperation::CreateNode(*gep2Node.output(0), {}, fixedVectorType, 4);

  auto & gepFloatNode = GetElementPtrOperation::createNode(
      *ctxVar.inner,
      { zeroNode.output(0), threeNode.output(0) },
      structType);
  auto & loadFloatNode =
      LoadNonVolatileOperation::CreateNode(*gepFloatNode.output(0), {}, floatType, 4);

  auto & gepDoubleNode = GetElementPtrOperation::createNode(
      *ctxVar.inner,
      { zeroNode.output(0), fourNode.output(0) },
      structType);
  auto & loadDoubleNode =
      LoadNonVolatileOperation::CreateNode(*gepDoubleNode.output(0), {}, doubleType, 8);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(load32Node),
                        &LoadOperation::LoadedValueOutput(loadPtrNode),
                        &LoadOperation::LoadedValueOutput(loadV32Node),
                        &LoadOperation::LoadedValueOutput(loadFloatNode),
                        &LoadOperation::LoadedValueOutput(loadDoubleNode),
                        &jlm::llvm::LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &jlm::llvm::LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  // We expect all load nodes to be forwarded
  EXPECT_FALSE(Region::containsOperation<LoadNonVolatileOperation>(graph.GetRootRegion(), true));

  {
    auto [intNode, intOperation] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
        *lambdaNode.GetFunctionResults()[0]->origin());
    ASSERT_NE(intOperation, nullptr);
    EXPECT_EQ(*intNode->output(0)->Type(), *integer32Type);
    EXPECT_EQ(intOperation->Representation().to_uint(), 0u);
  }

  {
    auto [nullPtrNode, nullPtrOperation] =
        TryGetSimpleNodeAndOptionalOp<ConstantPointerNullOperation>(
            *lambdaNode.GetFunctionResults()[1]->origin());
    EXPECT_NE(nullPtrOperation, nullptr);
  }

  {
    auto [aggZeroNode, aggZeroOperation] =
        TryGetSimpleNodeAndOptionalOp<ConstantAggregateZeroOperation>(
            *lambdaNode.GetFunctionResults()[2]->origin());
    EXPECT_NE(aggZeroOperation, nullptr);
  }

  {
    auto [floatNode, floatOperation] =
        TryGetSimpleNodeAndOptionalOp<ConstantFP>(*lambdaNode.GetFunctionResults()[3]->origin());
    EXPECT_NE(floatOperation, nullptr);
    EXPECT_EQ(&floatOperation->constant().getSemantics(), &llvm::APFloat::IEEEsingle());
    EXPECT_TRUE(floatOperation->constant().isZero());
  }

  {
    auto [doubleNode, doubleOperation] =
        TryGetSimpleNodeAndOptionalOp<ConstantFP>(*lambdaNode.GetFunctionResults()[4]->origin());
    EXPECT_NE(doubleOperation, nullptr);
    EXPECT_EQ(&doubleOperation->constant().getSemantics(), &llvm::APFloat::IEEEdouble());
    EXPECT_TRUE(doubleOperation->constant().isZero());
  }
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaCtxVar)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto integer32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { pointerType, ioStateType, memStateType });

  auto deltaNode1 = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(integer32Type, true, pointerType));
  auto & four = IntegerConstantOperation::createNode(*deltaNode1->subregion(), 32, 4);
  auto & deltaOutput1 = deltaNode1->finalize(four.output(0));

  auto deltaNode2 = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(pointerType, true, pointerType));
  auto deltaCtxVar = deltaNode2->AddContextVar(deltaOutput1);
  auto & deltaOutput2 = deltaNode2->finalize(deltaCtxVar.inner);

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaOutput2);

  auto & loadNode = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, pointerType, 4);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(loadNode),
                        &jlm::llvm::LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &jlm::llvm::LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  // We expect all load nodes to be forwarded
  EXPECT_FALSE(Region::containsOperation<LoadNonVolatileOperation>(graph.GetRootRegion(), true));
  // We expect that deltaOutput1 has now lambdaNode as user on top of deltaNode2.
  EXPECT_EQ(deltaOutput1.nusers(), 2u);
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithConstantFP)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  const auto pointerType = PointerType::Create();
  const auto floatType = FloatingPointType::Create(fpsize::flt);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType =
      FunctionType::Create({ ioStateType, memStateType }, { floatType, ioStateType, memStateType });

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(floatType, true, pointerType));
  auto & fourNode =
      ConstantFP::createNode(*deltaNode->subregion(), fpsize::flt, llvm::APFloat(4.0f));
  auto & deltaOutput = deltaNode->finalize(fourNode.output(0));

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaOutput);

  auto & loadNode = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, floatType, 4);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(loadNode),
                        &jlm::llvm::LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &jlm::llvm::LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  // We expect all load nodes to be forwarded
  EXPECT_FALSE(Region::containsOperation<LoadNonVolatileOperation>(graph.GetRootRegion(), true));
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithConstantPointerNull)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  const auto pointerType = PointerType::Create();
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { pointerType, ioStateType, memStateType });

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(pointerType, true, pointerType));
  auto & constantPointerNull = ConstantPointerNullOperation::createNode(*deltaNode->subregion());
  auto & deltaOutput = deltaNode->finalize(constantPointerNull.output(0));

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaOutput);

  auto & loadNode = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, pointerType, 4);

  lambdaNode.finalize({ loadNode.output(0),
                        &jlm::llvm::LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &jlm::llvm::LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  // We expect all load nodes to be forwarded
  EXPECT_FALSE(Region::containsOperation<LoadNonVolatileOperation>(graph.GetRootRegion(), true));
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithConstantDataArray)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto integer8Type = IntegerType::create(8);
  const auto integer32Type = IntegerType::create(32);
  const auto integer64Type = IntegerType::create(64);
  const auto floatType = FloatingPointType::Create(fpsize::flt);
  const auto arrayType = ArrayType::Create(IntegerType::create(32), 3);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { integer32Type,
        integer32Type,
        integer32Type,
        integer32Type,
        integer32Type,
        integer64Type,
        floatType,
        ioStateType,
        memStateType });

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(arrayType, true, pointerType));
  auto & constantDataArrayNode =
      ConstantDataArrayOperation::createI32Node(*deltaNode->subregion(), { 0, 1, 2 });
  auto constantDataArrayResult = constantDataArrayNode.output(0);
  auto & deltaOutput = deltaNode->finalize(constantDataArrayResult);

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaOutput);

  auto zero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0).output(0);
  auto two = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 2).output(0);
  auto four = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 4).output(0);

  auto & loadNode0 = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, integer32Type, 4);

  auto gepOutput1 = GetElementPtrOperation::create(ctxVar.inner, { zero }, integer32Type);
  auto & loadNode1 = LoadNonVolatileOperation::CreateNode(*gepOutput1, {}, integer32Type, 4);

  auto gepOutput2 = GetElementPtrOperation::create(ctxVar.inner, { zero, zero }, arrayType);
  auto & loadNode2 = LoadNonVolatileOperation::CreateNode(*gepOutput2, {}, integer32Type, 4);

  auto gepOutput3 = GetElementPtrOperation::create(ctxVar.inner, { zero, two }, arrayType);
  auto & loadNode3 = LoadNonVolatileOperation::CreateNode(*gepOutput3, {}, integer32Type, 4);

  auto gepOutput4 = GetElementPtrOperation::create(ctxVar.inner, { four }, integer8Type);
  auto & loadNode4 = LoadNonVolatileOperation::CreateNode(*gepOutput4, {}, integer32Type, 4);

  auto & loadNode5 = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, integer64Type, 4);
  auto & loadNode6 = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, floatType, 4);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(loadNode0),
                        &LoadOperation::LoadedValueOutput(loadNode1),
                        &LoadOperation::LoadedValueOutput(loadNode2),
                        &LoadOperation::LoadedValueOutput(loadNode3),
                        &LoadOperation::LoadedValueOutput(loadNode4),
                        &LoadOperation::LoadedValueOutput(loadNode5),
                        &LoadOperation::LoadedValueOutput(loadNode6),
                        &LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  auto [intNode0, intOperation0] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
      *lambdaNode.GetFunctionResults()[0]->origin());
  ASSERT_NE(intOperation0, nullptr);
  EXPECT_EQ(*intNode0->output(0)->Type(), *integer32Type);
  EXPECT_EQ(intOperation0->Representation().to_uint(), 0u);

  auto [intNode1, intOperation1] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
      *lambdaNode.GetFunctionResults()[1]->origin());
  ASSERT_NE(intOperation1, nullptr);
  EXPECT_EQ(*intNode1->output(0)->Type(), *integer32Type);
  EXPECT_EQ(intOperation1->Representation().to_uint(), 0u);

  auto [intNode2, intOperation2] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
      *lambdaNode.GetFunctionResults()[2]->origin());
  ASSERT_NE(intOperation2, nullptr);
  EXPECT_EQ(*intNode2->output(0)->Type(), *integer32Type);
  EXPECT_EQ(intOperation2->Representation().to_uint(), 0u);

  auto [intNode3, intOperation3] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
      *lambdaNode.GetFunctionResults()[3]->origin());
  ASSERT_NE(intOperation3, nullptr);
  EXPECT_EQ(*intNode3->output(0)->Type(), *integer32Type);
  EXPECT_EQ(intOperation3->Representation().to_uint(), 2u);

  auto [intNode4, intOperation4] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
      *lambdaNode.GetFunctionResults()[4]->origin());
  ASSERT_NE(intOperation4, nullptr);
  EXPECT_EQ(*intNode4->output(0)->Type(), *integer32Type);
  EXPECT_EQ(intOperation4->Representation().to_uint(), 1u);

  {
    // A wide load spanning multiple initializer elements is not forwarded.
    auto [loadNode, loadOperation] = TryGetSimpleNodeAndOptionalOp<LoadNonVolatileOperation>(
        *lambdaNode.GetFunctionResults()[5]->origin());
    EXPECT_NE(loadOperation, nullptr);
  }

  // An integer initializer read through a floating-point type is not forwarded.
  auto [loadNode, loadOperation] = TryGetSimpleNodeAndOptionalOp<LoadNonVolatileOperation>(
      *lambdaNode.GetFunctionResults()[6]->origin());
  EXPECT_NE(loadOperation, nullptr);
}

TEST(StoreValueForwardingTests, RegionPredicatedValueForwarding)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Creates the following RVSDG:
   *
   *   +-int func(int* p)------x----x--------------+
   *   |                      / \   |              |
   *   | /-------------------/  |   |              |
   *   | |   CTRL(0)            |   |              |
   *   | |     v                v   v              |
   *   | | +-gamma1---x------x----+---x-----x--+   |
   *   | | |          |  40  |    |         |  |   |
   *   | | |          v  v   v    |         |  |   |
   *   | | | CTRL(0) STORE(int32) | CTRL(1) |  |   |
   *   | | |    v            v    |      v  v  |   |
   *   | | +----x------------x----+------x--x--+   |
   *   | |         |          |                    |
   *   | \---------|------\   |                    |
   *   |           v      v   v                    |
   *   |  +-gamma2-x----x--+----x----x-----+       |
   *   |  |        v    v  |    v    v     |       |
   *   |  |    LOAD(int32) |  LOAD(int32)  |       |
   *   |  |        v    v  |    v    v     |       |
   *   |  +--------x----x--+----x----x-----+       |
   *   |                  |  |                     |
   *   |                  v  v                     |
   *   +------------------x--x---------------------+
   *
   * After StoreValueForwarding, the LOAD in the left subregion of gamma2 should be gone,
   * replaced by an entry variable that takes 40 from the left subregion of gamma1,
   * and undef from the right subregion.
   * The other LOAD should remain untouched.
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bit32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();

  const auto funcType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memStateType },
      { bit32Type, ioStateType, memStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & mem0 = LlvmLambdaOperation::getMemoryStateArgument(lambdaNode);

  // gamma1
  auto & ctrlZero = rvsdg::ControlConstantOperation::create(*lambdaNode.subregion(), 2, 0);
  auto & gamma1 = *rvsdg::GammaNode::create(&ctrlZero, 2);

  auto gamma1PEntry = gamma1.AddEntryVar(&p);
  auto gamma1MemEntr = gamma1.AddEntryVar(&mem0);

  // Left subregion of gamma1
  auto & constantForty = IntegerConstantOperation::createNode(*gamma1.subregion(0), 32, 40);
  auto & storeP40Node = StoreNonVolatileOperation::CreateNode(
      *gamma1PEntry.branchArgument[0],
      *constantForty.output(0),
      { gamma1MemEntr.branchArgument[0] },
      4);
  auto & gamma1LeftMem = *StoreOperation::MemoryStateOutputs(storeP40Node).begin();
  auto & gamma1LeftCtrl = rvsdg::ControlConstantOperation::create(*gamma1.subregion(0), 2, 0);

  // Right subregion of gamma1
  auto & gamma1RightCtrl = rvsdg::ControlConstantOperation::create(*gamma1.subregion(1), 2, 1);

  // Exit variables of gamma1
  auto gamma1CtrlExit = gamma1.AddExitVar({ &gamma1LeftCtrl, &gamma1RightCtrl });
  auto gamma1MemExit = gamma1.AddExitVar({ &gamma1LeftMem, gamma1MemEntr.branchArgument[1] });

  // gamma2 after gamma1
  auto & gamma2 = *rvsdg::GammaNode::create(gamma1CtrlExit.output, 2);

  auto gamma2PEntry = gamma2.AddEntryVar(&p);
  auto gamma2MemEntry = gamma2.AddEntryVar(gamma1MemExit.output);

  // Left subregion of gamma2
  auto & loadPLeft = LoadNonVolatileOperation::CreateNode(
      *gamma2PEntry.branchArgument[0],
      { gamma2MemEntry.branchArgument[0] },
      bit32Type,
      4);
  auto & loadedPLeft = LoadNonVolatileOperation::LoadedValueOutput(loadPLeft);
  auto & memLeft = *LoadNonVolatileOperation::MemoryStateOutputs(loadPLeft).begin();

  // Right subregion of gamma2
  auto & loadPRight = LoadNonVolatileOperation::CreateNode(
      *gamma2PEntry.branchArgument[1],
      { gamma2MemEntry.branchArgument[1] },
      bit32Type,
      4);
  auto & loadedPRight = LoadNonVolatileOperation::LoadedValueOutput(loadPRight);
  auto & memRight = *LoadNonVolatileOperation::MemoryStateOutputs(loadPRight).begin();

  // Exit variables of gamma2
  auto gamma2ExitLoadedP = gamma2.AddExitVar({ &loadedPLeft, &loadedPRight });
  auto gamma2ExitMem = gamma2.AddExitVar({ &memLeft, &memRight });

  // Finalize lambda with the merged result from gamma2
  lambdaNode.finalize({
      gamma2ExitLoadedP.output,
      &LlvmLambdaOperation::getIOStateArgument(lambdaNode),
      gamma2ExitMem.output,
  });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert

  // The LOAD in the left subregion of gamma2 should be gone,
  // and replaced by a value that originates from an entry variable into gamma2.
  const auto & leftPOrigin = *gamma2ExitLoadedP.branchResult[0]->origin();
  const auto & tracedLeftPOrigin = jlm::llvm::traceOutput(leftPOrigin, false);
  // the value of p should come from gamma1
  auto gamma = rvsdg::TryGetOwnerNode<rvsdg::GammaNode>(tracedLeftPOrigin);
  ASSERT_EQ(gamma, &gamma1);

  auto exitVarP = gamma->MapOutputExitVar(tracedLeftPOrigin);
  // The left branch should give 40
  auto & leftG1Origin = *exitVarP.branchResult[0]->origin();
  ASSERT_EQ(jlm::llvm::tryGetConstantSignedInteger(leftG1Origin), 40);

  // The right branch should be undef
  auto & rightG1Origin = *exitVarP.branchResult[1]->origin();
  ASSERT_TRUE(rvsdg::IsOwnerNodeOperation<UndefValueOperation>(rightG1Origin));

  // The LOAD in the right subregion of gamma2 should still be untouched
  const auto & rightPOrigin = *gamma2ExitLoadedP.branchResult[1]->origin();
  ASSERT_TRUE(rvsdg::IsOwnerNodeOperation<LoadNonVolatileOperation>(rightPOrigin));
}

TEST(StoreValueForwardingTests, LoadForwardingFromLoopExiting)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Creates an RVSDG corresponding to the C code
   *
   * \code{.c}
   *     void opaque();
   *     int func(int* p, int* q) {
   *          while(1) {
   *              opaque();
   *              if(*p) {
   *                  return *p;
   *              }
   *              else {
   *                  if(*q)
   *                      return *q;
   *                  else
   *                      ; //continue
   *              }
   *          }
   *     }
   * \endcode
   *
   * The return statements are placed in a gamma node outside the loop.
   * The RVSDG looks like:
   *
   * opaque0 = import[void opaque()]
   *
   * lambda(int func(int* p, int* q)) opaque0
   * [p, q, io0, mem0, opaque1]{
   *     exitPred, _, _, mem8, io3, _ = theta undef, p, q, io0, mem0, opaque1
   *     [_, p1, q1, io1, mem1, opaque2] {
   *         mem2, io2 = CALL opaque2 io1, mem1
   *         pLoad, mem3 = LOAD p1, mem2
   *         zero = IntegerConstant32(0)
   *         gamma1Cond = NEq pLoad, zero
   *         gamma1Pred = MATCH[1->1, 0] gamma1Cond
   *         loopPred, exitPred1, mem7 = gamma gamma1Pred, q1, mem3
   *         [_, mem4]{
   *             ctrlZero = ControlConstant(0)
   *         }[ctrlZero, ctrlZero, mem4]
   *         [q2, mem5]{
   *             qLoad, mem6 = LOAD q2, mem5
   *             zero = IntegerConstant32(0)
   *             gamma2Cond = NEq qLoad, zero
   *             gamma2Pred = MATCH[1->1, 0] gamma2Cond
   *             loopPred1, exitPred1 = gamma gamma2Pred
   *             []{
   *                 ctrlZero1 = ControlConstant(0)
   *                 ctrlOne1 = ControlConstant(1)
   *             }[ctrlZero1, ctrlOne1]
   *             []{
   *                 ctrlOne2 = ControlConstant(1)
   *             }[ctrlOne2, ctrlOne2]
   *         }[ctrlZero, ctrlZero, mem6]
   *     }[loopPred, exitPred1, p1, q1, mem7, io2, opaque2]
   *
   *     ret, mem13 = gamma exitPred, p, q, mem8
   *     [p2, _, mem9]{
   *         pLoad2, mem10 = LOAD p2, mem9
   *     }[pLoad2, mem10]
   *     [_, q2, mem11]{
   *         qLoad2, mem12 = LOAD q2, mem11
   *     }[qLoad2, mem12]
   * }[ret, io3, mem13]
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto unitType = rvsdg::UnitType::Create();
  const auto controlType = rvsdg::ControlType::Create(2);

  // opaque function type: void opaque()
  const auto opaqueFuncType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { ioStateType, memoryStateType });

  auto & opaqueImport = LlvmFunctionImport::create(graph, opaqueFuncType, "opaque");

  // func function type: int func(int* p, int* q)
  const auto funcType = rvsdg::FunctionType::Create(
      { pointerType, pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(funcType, "func", Linkage::internalLinkage));

  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & q = *lambdaNode.GetFunctionArguments()[1];
  auto & io0 = *lambdaNode.GetFunctionArguments()[2];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[3];

  // Add opaque import as context variable for use inside the lambda
  auto opaqueCtxVar = lambdaNode.AddContextVar(opaqueImport);

  // theta node:
  // exitPred, _, _, mem8, io3, _ = theta undef, p, q, mem0, io0, opaque1
  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());

  auto exitPredInit = UndefValueOperation::Create(*lambdaNode.subregion(), controlType);
  auto exitPredLoopVar = thetaNode.AddLoopVar(exitPredInit);
  auto pLoopVar = thetaNode.AddLoopVar(&p);
  auto qLoopVar = thetaNode.AddLoopVar(&q);
  auto memLoopVar = thetaNode.AddLoopVar(&mem0);
  auto ioLoopVar = thetaNode.AddLoopVar(&io0);
  auto opaqueLoopVar = thetaNode.AddLoopVar(opaqueCtxVar.inner);

  // Inside theta subregion:
  // io2, mem2 = CALL opaque2 io1, mem1
  auto & callOpqNode = CallOperation::CreateNode(
      opaqueLoopVar.pre,
      opaqueFuncType,
      { ioLoopVar.pre, memLoopVar.pre });
  auto & io2 = CallOperation::GetIOStateOutput(callOpqNode);
  auto & mem2 = CallOperation::GetMemoryStateOutput(callOpqNode);

  // pLoad, mem3 = LOAD p1, mem2
  auto & loadPNode = LoadNonVolatileOperation::CreateNode(*pLoopVar.pre, { &mem2 }, bits32Type, 4);
  auto & pLoad = LoadOperation::LoadedValueOutput(loadPNode);
  auto & mem3 = *LoadOperation::MemoryStateOutputs(loadPNode).begin();

  // zero = IntegerConstant32(0)
  auto & constantZero = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 0);

  // gamma1Cond = NEq pLoad, zero
  auto & neqCondNode = IntegerNeOperation::createNode(32, pLoad, *constantZero.output(0));
  auto & gamma1Cond = *neqCondNode.output(0);

  // gamma1Pred = MATCH[1->1, 0] gamma1Cond (maps 1 -> 1 (exit), default 0 (continue))
  const auto matchMapping = std::unordered_map<uint64_t, uint64_t>{ { 1, 1 } };
  auto & gamma1PredNode = MatchOperation::CreateNode(gamma1Cond, matchMapping, 0, 2);
  auto & gamma1Pred = *gamma1PredNode.output(0);

  // loopPred, exitPred1, mem7 = gamma gamma1Pred, q1, mem3
  // 2 branches: branch 0 (pLoad==0, continue), branch 1 (pLoad!=0, exit)
  auto & outerGammaNode = rvsdg::GammaNode::Create(gamma1Pred, 2, { unitType, unitType });
  auto qEntryVar = outerGammaNode.AddEntryVar(qLoopVar.pre);
  auto memEntryVar = outerGammaNode.AddEntryVar(&mem3);

  // Branch 0 (exit loop and load *p): [_, mem4] {
  //     ctrlZero = ControlConstant(0)
  // }[ctrlZero, ctrlZero, mem4]
  auto & gammaSubregion0 = *outerGammaNode.subregion(0);
  auto & ctrlZeroOuter = rvsdg::ControlConstantOperation::create(gammaSubregion0, 2, 0);

  // Branch 1 (pLoad!=0, check *q): [q2, mem5] {
  auto & gammaSubregion1 = *outerGammaNode.subregion(1);

  // qLoad, mem6 = LOAD q2, mem5
  auto & loadQNode = LoadNonVolatileOperation::CreateNode(
      *qEntryVar.branchArgument[1],
      { memEntryVar.branchArgument[1] },
      bits32Type,
      4);
  auto & qLoad = LoadOperation::LoadedValueOutput(loadQNode);
  auto & mem6 = *LoadOperation::MemoryStateOutputs(loadQNode).begin();

  // zero = IntegerConstant32(0)
  auto & constantZeroInner = IntegerConstantOperation::createNode(gammaSubregion1, 32, 0);

  // gamma2Cond = NEq qLoad, zero
  auto & neqCondInnerNode = IntegerNeOperation::createNode(32, qLoad, *constantZeroInner.output(0));
  auto & gamma2Cond = *neqCondInnerNode.output(0);

  // gamma2Pred = MATCH[1->1, 0] gamma2Cond (maps 1 -> 1 (exit), default 0 (continue))
  auto & gamma2PredNode = MatchOperation::CreateNode(gamma2Cond, matchMapping, 0, 2);
  auto & gamma2Pred = *gamma2PredNode.output(0);

  // loopPred1, exitPred1 = gamma gamma2Pred (inner gamma with no entry vars)
  // Branch 0: exit loop to load *q again (loopPred=0, exitPred=1)
  // Branch 1: continue loop (loopPred=1, exitPred=DONTCARE)
  auto & innerGammaNode = rvsdg::GammaNode::Create(gamma2Pred, 2, {});

  // Inner gamma branch 0 (continue): ctrlZero for loopPred, ctrlOne for exitPred...
  auto & innerGammaBranch0 = *innerGammaNode.subregion(0);
  auto & ctrlZero1 = rvsdg::ControlConstantOperation::create(innerGammaBranch0, 2, 0);
  auto & ctrlOne1 = rvsdg::ControlConstantOperation::create(innerGammaBranch0, 2, 1);

  auto & innerGammaBranch1 = *innerGammaNode.subregion(1);
  auto & ctrlOne2 = rvsdg::ControlConstantOperation::create(innerGammaBranch1, 2, 1);

  auto innerLoopPredExitVar = innerGammaNode.AddExitVar({ &ctrlZero1, &ctrlOne2 });
  auto innerExitPredExitVar = innerGammaNode.AddExitVar({ &ctrlOne1, &ctrlOne2 });

  // Create exit variables for outer loop
  auto outerLoopPredExitVar =
      outerGammaNode.AddExitVar({ &ctrlZeroOuter, innerLoopPredExitVar.output });
  auto outerExitPredExitVar =
      outerGammaNode.AddExitVar({ &ctrlZeroOuter, innerExitPredExitVar.output });

  // mem7: branch0 -> mem4 (memEntryVar.branchArgument[0]),
  //       branch1 -> mem6
  auto memExitVar = outerGammaNode.AddExitVar({ memEntryVar.branchArgument[0], &mem6 });

  // Wire up theta loop variable posts:
  thetaNode.predicate()->divert_to(outerLoopPredExitVar.output);
  exitPredLoopVar.post->divert_to(outerLoopPredExitVar.output);
  memLoopVar.post->divert_to(memExitVar.output);
  ioLoopVar.post->divert_to(&io2);
  opaqueLoopVar.post->divert_to(opaqueLoopVar.pre);

  // Outside theta: gamma on exitPred for return values
  // ret, mem13 = gamma exitPred, p1, q1, mem8
  // [p2, _, mem9]{ pLoad2, mem10 = LOAD p2, mem9 }[pLoad2, mem10]
  // [_, q2, mem11]{ qLoad2, mem12 = LOAD q2, mem11 }[qLoad2, mem12]

  auto & exitGammaNode = *rvsdg::GammaNode::create(exitPredLoopVar.output, 2);
  auto pEntryVarExit = exitGammaNode.AddEntryVar(&p);
  auto qEntryVarExit = exitGammaNode.AddEntryVar(&q);
  auto memEntryVarExit = exitGammaNode.AddEntryVar(memLoopVar.output);

  // Branch 0: *p is true, return *p
  auto & loadP2Node = LoadNonVolatileOperation::CreateNode(
      *pEntryVarExit.branchArgument[0],
      { memEntryVarExit.branchArgument[0] },
      bits32Type,
      4);
  auto & pLoad2 = LoadOperation::LoadedValueOutput(loadP2Node);
  auto & mem10 = *LoadOperation::MemoryStateOutputs(loadP2Node).begin();

  // Branch 1: *q is true, return *q
  auto & loadQ2Node = LoadNonVolatileOperation::CreateNode(
      *qEntryVarExit.branchArgument[1],
      { memEntryVarExit.branchArgument[1] },
      bits32Type,
      4);
  auto & qLoad2 = LoadOperation::LoadedValueOutput(loadQ2Node);
  auto & mem12 = *LoadOperation::MemoryStateOutputs(loadQ2Node).begin();

  auto retExitVar = exitGammaNode.AddExitVar({ &pLoad2, &qLoad2 });
  auto memFinalExitVar = exitGammaNode.AddExitVar({ &mem10, &mem12 });

  // Finalize lambda: [ret, mem13, io3]
  lambdaNode.finalize({ retExitVar.output, ioLoopVar.output, memFinalExitVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  std::cout << rvsdg::view(&graph.GetRootRegion()) << std::endl;

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  // After StoreValueForwarding, the two LOADs outside the loop should be gone
  ASSERT_TRUE(
      rvsdg::TryGetRegionParentNode<rvsdg::GammaNode>(*retExitVar.branchResult[0]->origin()));
  ASSERT_TRUE(
      rvsdg::TryGetRegionParentNode<rvsdg::GammaNode>(*retExitVar.branchResult[1]->origin()));
  // The LOADs inside the loop should have two users each
  ASSERT_EQ(pLoad.nusers(), 2u);
  ASSERT_EQ(qLoad.nusers(), 2u);
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithZeroSizedStructFields)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  const auto bits32Type = IntegerType::create(32);
  const auto emptyStructType = StructType::CreateIdentified({}, false);
  const auto structType = StructType::CreateIdentified(
      { emptyStructType, bits32Type, emptyStructType, bits32Type, emptyStructType },
      false);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { bits32Type, bits32Type, ioStateType, memStateType });

  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(structType, true, PointerType::Create()));
  {
    auto & empty0 =
        ConstantAggregateZeroOperation::createNode(*deltaNode->subregion(), emptyStructType);
    auto & value0 = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 11);
    auto & empty1 =
        ConstantAggregateZeroOperation::createNode(*deltaNode->subregion(), emptyStructType);
    auto & value1 = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 22);
    auto & empty2 =
        ConstantAggregateZeroOperation::createNode(*deltaNode->subregion(), emptyStructType);
    auto & constantStruct = ConstantStructOperation::Create(
        *deltaNode->subregion(),
        { empty0.output(0),
          value0.output(0),
          empty1.output(0),
          value1.output(0),
          empty2.output(0) },
        structType);
    deltaNode->finalize(&constantStruct);
  }

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaNode->output());

  auto zero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0).output(0);
  auto four = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 4).output(0);
  auto gep0 = GetElementPtrOperation::create(ctxVar.inner, { zero }, IntegerType::create(8));
  auto & load0 = LoadNonVolatileOperation::CreateNode(*gep0, {}, bits32Type, 4);
  auto gep1 = GetElementPtrOperation::create(ctxVar.inner, { four }, IntegerType::create(8));
  auto & load1 = LoadNonVolatileOperation::CreateNode(*gep1, {}, bits32Type, 4);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(load0),
                        &LoadOperation::LoadedValueOutput(load1),
                        &LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  RunStoreValueForwarding(rvsdgModule);

  const auto expectIntegerConstant = [&](size_t resultIndex, uint64_t expectedValue)
  {
    auto [node, operation] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
        *lambdaNode.GetFunctionResults()[resultIndex]->origin());
    ASSERT_NE(operation, nullptr);
    EXPECT_EQ(operation->Representation().to_uint(), expectedValue);
  };
  expectIntegerConstant(0, 11u);
  expectIntegerConstant(1, 22u);
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithConstantStruct)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  const auto pointerType = PointerType::Create();
  const auto bits8Type = IntegerType::create(8);
  const auto bits32Type = IntegerType::create(32);
  const auto bits64Type = IntegerType::create(64);
  const auto structType = StructType::CreateIdentified(
      { bits32Type, bits32Type, bits32Type, bits32Type, pointerType },
      false);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  auto functionType1 =
      FunctionType::Create({ ioStateType, memStateType }, { ioStateType, memStateType });
  const auto functionType2 = FunctionType::Create(
      { ioStateType, memStateType },
      { bits32Type,
        bits32Type,
        bits32Type,
        bits32Type,
        bits32Type,
        bits64Type,
        pointerType,
        ioStateType,
        memStateType });

  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto & i0 = GraphImport::Create(graph, functionType2, "fct");

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(structType, true, pointerType));
  {
    auto ctxVar = deltaNode->AddContextVar(i0);
    auto & zeroNode = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 0);
    auto & oneNode = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 1);
    auto & twoNode = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 2);
    auto & threeNode = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 3);
    auto & fnToPtrNode = FunctionToPointerOperation::createNode(*ctxVar.inner);
    auto & constantStructResult = ConstantStructOperation::Create(
        *deltaNode->subregion(),
        { zeroNode.output(0),
          oneNode.output(0),
          twoNode.output(0),
          threeNode.output(0),
          fnToPtrNode.output(0) },
        structType);
    deltaNode->finalize(&constantStructResult);
  }

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType2, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaNode->output());

  auto zero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0).output(0);
  auto two = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 2).output(0);
  auto four = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 4).output(0);

  auto & loadNode0 = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, bits32Type, 4);

  auto gepOutput1 = GetElementPtrOperation::create(ctxVar.inner, { zero }, bits32Type);
  auto & loadNode1 = LoadNonVolatileOperation::CreateNode(*gepOutput1, {}, bits32Type, 4);

  auto gepOutput2 = GetElementPtrOperation::create(ctxVar.inner, { zero, zero }, structType);
  auto & loadNode2 = LoadNonVolatileOperation::CreateNode(*gepOutput2, {}, bits32Type, 4);

  auto gepOutput3 = GetElementPtrOperation::create(ctxVar.inner, { zero, two }, structType);
  auto & loadNode3 = LoadNonVolatileOperation::CreateNode(*gepOutput3, {}, bits32Type, 4);

  auto gepOutput4 = GetElementPtrOperation::create(ctxVar.inner, { four }, bits8Type);
  auto & loadNode4 = LoadNonVolatileOperation::CreateNode(*gepOutput4, {}, bits32Type, 4);

  auto & loadNode5 = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, bits64Type, 4);

  auto gepOutput6 = GetElementPtrOperation::create(ctxVar.inner, { zero, four }, structType);
  auto & loadNode6 = LoadNonVolatileOperation::CreateNode(*gepOutput6, {}, pointerType, 4);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(loadNode0),
                        &LoadOperation::LoadedValueOutput(loadNode1),
                        &LoadOperation::LoadedValueOutput(loadNode2),
                        &LoadOperation::LoadedValueOutput(loadNode3),
                        &LoadOperation::LoadedValueOutput(loadNode4),
                        &LoadOperation::LoadedValueOutput(loadNode5),
                        &LoadOperation::LoadedValueOutput(loadNode6),
                        &LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  const auto expectIntegerConstant = [&](size_t resultIndex, uint64_t expectedValue)
  {
    auto [intNode, intOperation] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
        *lambdaNode.GetFunctionResults()[resultIndex]->origin());
    ASSERT_NE(intOperation, nullptr);
    EXPECT_EQ(*intNode->output(0)->Type(), *bits32Type);
    EXPECT_EQ(intOperation->Representation().to_uint(), expectedValue);
  };
  expectIntegerConstant(0, 0u);
  expectIntegerConstant(1, 0u);
  expectIntegerConstant(2, 0u);
  expectIntegerConstant(3, 2u);
  expectIntegerConstant(4, 1u);

  {
    // FIXME: Does currently not work at the types do not align
    auto [loadNode, loadOperation] = TryGetSimpleNodeAndOptionalOp<LoadNonVolatileOperation>(
        *lambdaNode.GetFunctionResults()[5]->origin());
    EXPECT_NE(loadOperation, nullptr);
#if 0
    auto [intNode5, intOperation5] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
        *lambdaNode.GetFunctionResults()[5]->origin());
    EXPECT_NE(intOperation5, nullptr);
    EXPECT_EQ(intOperation5->Representation().to_uint(), 0x0000000100000000u);
#endif
  }

  auto [fnToPtrNode, fnToPtrOperation] = TryGetSimpleNodeAndOptionalOp<FunctionToPointerOperation>(
      *lambdaNode.GetFunctionResults()[6]->origin());
  EXPECT_NE(fnToPtrOperation, nullptr);
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithConstantArray)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits8Type = IntegerType::create(8);
  const auto bits32Type = IntegerType::create(32);
  const auto bits64Type = IntegerType::create(64);
  const auto arrayType = ArrayType::Create(bits32Type, 3);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { bits32Type,
        bits32Type,
        bits32Type,
        bits32Type,
        bits32Type,
        bits64Type,
        ioStateType,
        memStateType });

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(arrayType, true, pointerType));
  auto & zeroNode = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 0);
  auto & oneNode = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 1);
  auto & twoNode = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 2);
  auto constantDataArrayResult =
      ConstantArrayOperation::Create({ zeroNode.output(0), oneNode.output(0), twoNode.output(0) });
  auto & deltaOutput = deltaNode->finalize(constantDataArrayResult);

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaOutput);

  auto zero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0).output(0);
  auto two = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 2).output(0);
  auto four = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 4).output(0);

  auto & loadNode0 = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, bits32Type, 4);

  auto gepOutput1 = GetElementPtrOperation::create(ctxVar.inner, { zero }, arrayType);
  auto & loadNode1 = LoadNonVolatileOperation::CreateNode(*gepOutput1, {}, bits32Type, 4);

  auto gepOutput2 = GetElementPtrOperation::create(ctxVar.inner, { zero, zero }, arrayType);
  auto & loadNode2 = LoadNonVolatileOperation::CreateNode(*gepOutput2, {}, bits32Type, 4);

  auto gepOutput3 = GetElementPtrOperation::create(ctxVar.inner, { zero, two }, arrayType);
  auto & loadNode3 = LoadNonVolatileOperation::CreateNode(*gepOutput3, {}, bits32Type, 4);

  auto gepOutput4 = GetElementPtrOperation::create(ctxVar.inner, { four }, bits8Type);
  auto & loadNode4 = LoadNonVolatileOperation::CreateNode(*gepOutput4, {}, bits32Type, 4);

  auto & loadNode5 = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, bits64Type, 4);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(loadNode0),
                        &LoadOperation::LoadedValueOutput(loadNode1),
                        &LoadOperation::LoadedValueOutput(loadNode2),
                        &LoadOperation::LoadedValueOutput(loadNode3),
                        &LoadOperation::LoadedValueOutput(loadNode4),
                        &LoadOperation::LoadedValueOutput(loadNode5),
                        &LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  const auto expectIntegerConstant = [&](size_t resultIndex, uint64_t expectedValue)
  {
    auto [intNode, intOperation] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
        *lambdaNode.GetFunctionResults()[resultIndex]->origin());
    ASSERT_NE(intOperation, nullptr);
    EXPECT_EQ(*intNode->output(0)->Type(), *bits32Type);
    EXPECT_EQ(intOperation->Representation().to_uint(), expectedValue);
  };
  expectIntegerConstant(0, 0u);
  expectIntegerConstant(1, 0u);
  expectIntegerConstant(2, 0u);
  expectIntegerConstant(3, 2u);
  expectIntegerConstant(4, 1u);

  {
    // FIXME: Does currently not work at the types do not align
    auto [loadNode, loadOperation] = TryGetSimpleNodeAndOptionalOp<LoadNonVolatileOperation>(
        *lambdaNode.GetFunctionResults()[5]->origin());
    EXPECT_NE(loadOperation, nullptr);
#if 0
    auto [intNode5, intOperation5] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
        *lambdaNode.GetFunctionResults()[5]->origin());
    EXPECT_NE(intOperation5, nullptr);
    EXPECT_EQ(intOperation5->Representation().to_uint(), 0x0000000100000000);
#endif
  }
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithIntToPtr)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { pointerType, ioStateType, memStateType });

  auto deltaNode = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(pointerType, true, pointerType));
  auto & oneNode = IntegerConstantOperation::createNode(*deltaNode->subregion(), 32, 1);
  auto intToPtr = IntToPtrOperation::create(oneNode.output(0));
  auto & deltaOutput = deltaNode->finalize(intToPtr);

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto ctxVar = lambdaNode.AddContextVar(deltaOutput);

  auto & loadNode0 = LoadNonVolatileOperation::CreateNode(*ctxVar.inner, {}, pointerType, 4);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(loadNode0),
                        &LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  {
    auto [intToPtrNode, intToPtrOp] = TryGetSimpleNodeAndOptionalOp<IntToPtrOperation>(
        *lambdaNode.GetFunctionResults()[0]->origin());
    EXPECT_NE(intToPtrOp, nullptr);
  }
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaWithConstantGep)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  //   %struct.s = type { i32, i32 }
  //   @v  = global ptr getelementptr (i8, ptr @s0, i64 4)
  //   @s0 = global %struct.s { i32 1, i32 2 }
  //   %p = load ptr, ptr @v
  //   %x = load i32, ptr %p

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  const auto pointerType = PointerType::Create();
  const auto bits8Type = IntegerType::create(8);
  const auto bits32Type = IntegerType::create(32);
  const auto structType =
      StructType::CreateIdentified("struct.s", { bits32Type, bits32Type }, false);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();

  // @s0 = { 1, 2 }
  auto s0 = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(structType, true, pointerType));
  auto & one = IntegerConstantOperation::createNode(*s0->subregion(), 32, 1);
  auto & two = IntegerConstantOperation::createNode(*s0->subregion(), 32, 2);
  auto & s0Value = ConstantStructOperation::Create(
      *s0->subregion(),
      { one.output(0), two.output(0) },
      structType);
  auto & s0Output = s0->finalize(&s0Value);

  // @v = getelementptr i8, ptr @s0, i64 4
  auto v = DeltaNode::Create(
      &graph.GetRootRegion(),
      DeltaOperation::Create(pointerType, true, pointerType));
  auto vContext = v->AddContextVar(s0Output);
  auto four = IntegerConstantOperation::createNode(*v->subregion(), 64, 4).output(0);
  auto vValue = GetElementPtrOperation::create(vContext.inner, { four }, bits8Type);
  auto & vOutput = v->finalize(vValue);

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(
          FunctionType::Create(
              { ioStateType, memStateType },
              { bits32Type, ioStateType, memStateType }),
          "f",
          Linkage::internalLinkage));
  auto vContextVar = lambdaNode.AddContextVar(vOutput);

  // %p = load ptr, ptr @v
  auto & pointerLoad = LoadNonVolatileOperation::CreateNode(*vContextVar.inner, {}, pointerType, 8);
  // %x = load i32, ptr %p
  auto & valueLoad =
      LoadNonVolatileOperation::CreateNode(*pointerLoad.output(0), {}, bits32Type, 4);
  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(valueLoad),
                        &LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  EXPECT_FALSE(Region::containsOperation<LoadNonVolatileOperation>(graph.GetRootRegion(), true));

  auto [intNode, intOperation] = TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
      *lambdaNode.GetFunctionResults()[0]->origin());
  ASSERT_NE(intNode, nullptr);
  ASSERT_NE(intOperation, nullptr);
  EXPECT_EQ(*intNode->output(0)->Type(), *bits32Type);
  EXPECT_EQ(intOperation->Representation().to_uint(), 2u);
}

TEST(StoreValueForwardingTests, TraceThroughCall)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  /**
   * Creates a graph like
   *
   * f = import "f()"
   *
   * x = lambda f [io0, mem0, f0]{
   *   a, aMem0 = alloca[int]
   *   five = ConstantInt(5)
   *   aMem1 = store a, five, aMem0
   *
   *   // Call to f() with mayModify = true
   *   entry0 = callEntryMemoryStateMerge[{0, 1}] mem0, aMem1
   *   io1, callMem0 = call f0, io0, entry0
   *   mem1, aMem2 = callExitMemoryStateSplit[{0, 1}, {true, true}] callMem0
   *
   *   load0, aMem3 = load a, aMem2
   *
   *   // Call to f() with mayModify = false
   *   entry1 = callEntryMemoryStateMerge[{0, 1}] mem1, aMem3
   *   io2, callMem1 = call f0, io1, entry1
   *   mem2, aMem4 = callExitMemoryStateSplit[{0, 1}, {true, false}] callMem1
   *
   *   load1, aMem5 = load a, aMem4
   * }[load0, load1, io2, mem2]
   *
   * After running StoreValueForwarding, the first load should remain untouched,
   * while the second load should be removed, and redirected to the first load
   */

  // Arrange
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  const auto pointerType = PointerType::Create();
  const auto memType = MemoryStateType::Create();
  const auto ioType = IOStateType::Create();
  const auto bits32Type = IntegerType::create(32);

  const auto fFunctionType = FunctionType::Create({ ioType, memType }, { ioType, memType });
  const auto xFunctionType =
      FunctionType::Create({ ioType, memType }, { bits32Type, bits32Type, ioType, memType });

  auto & f = LlvmFunctionImport::create(graph, fFunctionType, "f");

  auto x = LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(xFunctionType, "x", Linkage::internalLinkage));
  auto fContextVar = x->AddContextVar(f);
  auto & io0 = *x->GetFunctionArguments()[0];
  auto & mem0 = *x->GetFunctionArguments()[1];

  auto & one = *IntegerConstantOperation::createNode(*x->subregion(), 64, 1).output(0);
  auto & alloca = AllocaOperation::createNode(bits32Type, one, 4);
  auto & allocaAddress = AllocaOperation::getPointerOutput(alloca);
  auto & aMem0 = AllocaOperation::getMemoryStateOutput(alloca);

  // store 5 into a
  auto & five = *IntegerConstantOperation::createNode(*x->subregion(), 64, 4).output(0);
  auto & store = StoreNonVolatileOperation::CreateNode(allocaAddress, five, { &aMem0 }, 4);
  auto & aMem1 = *StoreNonVolatileOperation::MemoryStateOutputs(store).begin();

  // call f() for the first time
  auto & entry0 =
      CallEntryMemoryStateMergeOperation::CreateNode(*x->subregion(), { &mem0, &aMem1 }, { 0, 1 });
  auto & call0 =
      CallOperation::CreateNode(fContextVar.inner, fFunctionType, { &io0, entry0.output(0) });
  auto & io1 = *call0.output(0);
  auto & callMem0 = *call0.output(1);
  auto & exit0 = CallExitMemoryStateSplitOperation::CreateNode(callMem0, { 0, 1 }, { true, true });
  auto & mem1 = *exit0.output(0);
  auto & aMem2 = *exit0.output(1);

  // load from a
  auto & load0 = LoadNonVolatileOperation::CreateNode(allocaAddress, { &aMem2 }, bits32Type, 4);
  auto & loadedValue0 = LoadNonVolatileOperation::LoadedValueOutput(load0);
  auto & aMem3 = *LoadNonVolatileOperation::MemoryStateOutputs(load0).begin();

  // call f() for the second time
  auto & entry1 =
      CallEntryMemoryStateMergeOperation::CreateNode(*x->subregion(), { &mem1, &aMem3 }, { 0, 1 });
  auto & call1 =
      CallOperation::CreateNode(fContextVar.inner, fFunctionType, { &io1, entry1.output(0) });
  auto & io2 = *call1.output(0);
  auto & callMem1 = *call1.output(1);
  auto & exit1 = CallExitMemoryStateSplitOperation::CreateNode(callMem1, { 0, 1 }, { true, false });
  auto & mem2 = *exit1.output(0);
  auto & aMem4 = *exit1.output(1);

  // load from a again
  auto & load1 = LoadNonVolatileOperation::CreateNode(allocaAddress, { &aMem4 }, bits32Type, 4);
  auto & loadedValue1 = LoadNonVolatileOperation::LoadedValueOutput(load1);

  x->finalize({ &loadedValue0, &loadedValue1, &io2, &mem2 });
  GraphExport::Create(*x->output(), "x");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  // The first load should still be there, as it cannot be elided
  auto results = x->GetFunctionResults();
  auto firstResultOrigin = TryGetOwnerNode<jlm::rvsdg::SimpleNode>(*results[0]->origin());
  ASSERT_EQ(firstResultOrigin, &load0);

  // The second load should no longer exist, and its users should refer to load0 instead
  auto secondResultOrigin = TryGetOwnerNode<jlm::rvsdg::SimpleNode>(*results[1]->origin());
  ASSERT_EQ(secondResultOrigin, &load0);
}

TEST(StoreValueForwardingTests, LoadForwardingFromDeltaInsidePhiRegion)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  // A constant delta declared inside the subregion of a phi node. The delta references the phi's
  // recursion variable through a context variable. A load in a lambda outside the phi traces to the
  // delta, but the delta's context variables only exist inside the phi's subregion, and cannot be
  // routed to the lambda. StoreValueForwarding must leave the load alone.
  LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  const auto pointerType = PointerType::Create();
  const auto structType = StructType::CreateIdentified("struct", { pointerType }, false);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { pointerType, ioStateType, memStateType });

  PhiBuilder phiBuilder;
  phiBuilder.begin(&graph.GetRootRegion());
  auto & phiSubregion = *phiBuilder.subregion();
  auto fixVar = phiBuilder.AddFixVar(pointerType);

  auto deltaNode =
      DeltaNode::Create(&phiSubregion, DeltaOperation::Create(structType, true, pointerType));
  auto deltaCtxVar = deltaNode->AddContextVar(*fixVar.recref);

  auto & constantStruct =
      ConstantStructOperation::Create(phiSubregion, { deltaCtxVar.inner }, structType);
  auto & deltaOutput = deltaNode->finalize(&constantStruct);
  fixVar.result->divert_to(&deltaOutput);

  phiBuilder.end();

  auto & lambdaNode = *LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto lambdaCtxVar = lambdaNode.AddContextVar(*fixVar.output);

  auto & zeroNode = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);
  auto & gepNode = GetElementPtrOperation::createNode(
      *lambdaCtxVar.inner,
      { zeroNode.output(0), zeroNode.output(0) },
      structType);
  auto & loadNode = LoadNonVolatileOperation::CreateNode(*gepNode.output(0), {}, pointerType, 8);

  lambdaNode.finalize({ &LoadOperation::LoadedValueOutput(loadNode),
                        &LlvmLambdaOperation::getIOStateArgument(lambdaNode),
                        &LlvmLambdaOperation::getMemoryStateArgument(lambdaNode) });
  GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  // The load must not have been forwarded, as the delta is in a recursive environment
  auto [resultNode, resultOperation] = TryGetSimpleNodeAndOptionalOp<LoadNonVolatileOperation>(
      *lambdaNode.GetFunctionResults()[0]->origin());
  EXPECT_NE(resultNode, nullptr);
  EXPECT_NE(resultOperation, nullptr);
}

TEST(StoreValueForwardingTests, LoopCarriedAccumulator)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto functionType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  auto & constantZero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);

  auto & storeZeroNode =
      StoreNonVolatileOperation::CreateNode(p, *constantZero.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeZeroNode).begin();

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto pLoopVar = thetaNode.AddLoopVar(&p);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);

  auto & loadNode =
      LoadNonVolatileOperation::CreateNode(*pLoopVar.pre, { memLoopVar.pre }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  auto & mem2 = *LoadOperation::MemoryStateOutputs(loadNode).begin();

  auto & constantOneInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 1);
  auto & addNode = IntegerAddOperation::createNode(32, loadedValue, *constantOneInLoop.output(0));
  auto & newValue = *addNode.output(0);
  auto & storeNode = StoreNonVolatileOperation::CreateNode(*pLoopVar.pre, newValue, { &mem2 }, 4);
  auto & mem3 = *StoreOperation::MemoryStateOutputs(storeNode).begin();

  memLoopVar.post->divert_to(&mem3);

  lambdaNode.finalize({ constantZero.output(0), &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 0u);

  const auto & forwardedLoopVar = thetaNode.MapPreLoopVar(*addNode.input(0)->origin());
  EXPECT_EQ(tryGetConstantSignedInteger(*forwardedLoopVar.input->origin()), 0u);
  EXPECT_EQ(forwardedLoopVar.post->origin(), &newValue);
}

TEST(StoreValueForwardingTests, SlidingWindowLoop)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto functionType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto & q = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  auto & constantFive = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 5);

  auto & storeInitNode =
      StoreNonVolatileOperation::CreateNode(q, *constantFive.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeInitNode).begin();

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto pLoopVar = thetaNode.AddLoopVar(&q);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);

  auto & loadNode =
      LoadNonVolatileOperation::CreateNode(*pLoopVar.pre, { memLoopVar.pre }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  auto & mem2 = *LoadOperation::MemoryStateOutputs(loadNode).begin();

  auto & constantOneInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 1);
  auto & addNode = IntegerAddOperation::createNode(32, loadedValue, *constantOneInLoop.output(0));
  auto & newValue = *addNode.output(0);
  auto * nextPointer =
      GetElementPtrOperation::create(pLoopVar.pre, { constantOneInLoop.output(0) }, bits32Type);
  auto & storeNode = StoreNonVolatileOperation::CreateNode(*nextPointer, newValue, { &mem2 }, 4);
  auto & mem3 = *StoreOperation::MemoryStateOutputs(storeNode).begin();

  pLoopVar.post->divert_to(nextPointer);
  memLoopVar.post->divert_to(&mem3);

  lambdaNode.finalize({ constantFive.output(0), &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 0u);

  const auto & forwardedLoopVar = thetaNode.MapPreLoopVar(*addNode.input(0)->origin());
  EXPECT_EQ(tryGetConstantSignedInteger(*forwardedLoopVar.input->origin()), 5u);
  EXPECT_EQ(forwardedLoopVar.post->origin(), &newValue);
}

TEST(StoreValueForwardingTests, GammaLoopStoresSameValue)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto unitType = rvsdg::UnitType::Create();
  const auto functionType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  auto & constantZero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);

  auto & storeInitNode =
      StoreNonVolatileOperation::CreateNode(p, *constantZero.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeInitNode).begin();

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto pLoopVar = thetaNode.AddLoopVar(&p);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);

  auto & loadNode =
      LoadNonVolatileOperation::CreateNode(*pLoopVar.pre, { memLoopVar.pre }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  auto & mem2 = *LoadOperation::MemoryStateOutputs(loadNode).begin();

  auto & constantOneInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 1);
  auto & addNode = IntegerAddOperation::createNode(32, loadedValue, *constantOneInLoop.output(0));
  auto & newValue = *addNode.output(0);

  auto & predicate = rvsdg::ControlConstantOperation::create(*thetaNode.subregion(), 2, 0);
  auto & gammaNode = rvsdg::GammaNode::Create(predicate, 2, { unitType, unitType });
  auto pEntryVar = gammaNode.AddEntryVar(pLoopVar.pre);
  auto memEntryVar = gammaNode.AddEntryVar(&mem2);
  auto valueEntryVar = gammaNode.AddEntryVar(&newValue);

  auto & branch0Store = StoreNonVolatileOperation::CreateNode(
      *pEntryVar.branchArgument[0],
      *valueEntryVar.branchArgument[0],
      { memEntryVar.branchArgument[0] },
      4);
  auto & branch0Mem = *StoreOperation::MemoryStateOutputs(branch0Store).begin();
  auto & branch1Store = StoreNonVolatileOperation::CreateNode(
      *pEntryVar.branchArgument[1],
      *valueEntryVar.branchArgument[1],
      { memEntryVar.branchArgument[1] },
      4);
  auto & branch1Mem = *StoreOperation::MemoryStateOutputs(branch1Store).begin();

  auto memExitVar = gammaNode.AddExitVar({ &branch0Mem, &branch1Mem });
  memLoopVar.post->divert_to(memExitVar.output);

  lambdaNode.finalize({ constantZero.output(0), &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 0u);

  const auto & forwardedLoopVar = thetaNode.MapPreLoopVar(*addNode.input(0)->origin());
  EXPECT_EQ(tryGetConstantSignedInteger(*forwardedLoopVar.input->origin()), 0u);
}

TEST(StoreValueForwardingTests, EntryValueUsesPreLoopLoad)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto functionType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  auto & constantZero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto pLoopVar = thetaNode.AddLoopVar(&p);
  auto memLoopVar = thetaNode.AddLoopVar(&mem0);

  auto & loadNode =
      LoadNonVolatileOperation::CreateNode(*pLoopVar.pre, { memLoopVar.pre }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  auto & mem2 = *LoadOperation::MemoryStateOutputs(loadNode).begin();

  auto & constantOneInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 1);
  auto & addNode = IntegerAddOperation::createNode(32, loadedValue, *constantOneInLoop.output(0));
  auto & newValue = *addNode.output(0);
  auto & storeNode = StoreNonVolatileOperation::CreateNode(*pLoopVar.pre, newValue, { &mem2 }, 4);
  auto & mem3 = *StoreOperation::MemoryStateOutputs(storeNode).begin();
  memLoopVar.post->divert_to(&mem3);

  lambdaNode.finalize({ constantZero.output(0), &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 0u);

  rvsdg::SimpleNode * preLoopLoadNode = nullptr;
  for (auto & node : lambdaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
    {
      ASSERT_EQ(preLoopLoadNode, nullptr);
      preLoopLoadNode = dynamic_cast<rvsdg::SimpleNode *>(&node);
    }
  }
  ASSERT_NE(preLoopLoadNode, nullptr);

  auto & preLoopLoadValue = LoadOperation::LoadedValueOutput(*preLoopLoadNode);
  auto & preLoopLoadMemory = *LoadOperation::MemoryStateOutputs(*preLoopLoadNode).begin();
  auto & preLoopLoadMemoryInput = *LoadOperation::MemoryStateInputs(*preLoopLoadNode).begin();
  EXPECT_EQ(preLoopLoadMemoryInput.origin(), &mem0);
  EXPECT_EQ(memLoopVar.input->origin(), &preLoopLoadMemory);

  const auto & forwardedLoopVar = thetaNode.MapPreLoopVar(*addNode.input(0)->origin());
  EXPECT_EQ(forwardedLoopVar.input->origin(), &preLoopLoadValue);
  EXPECT_EQ(forwardedLoopVar.post->origin(), &newValue);
}

TEST(StoreValueForwardingTests, VolatileStoreBlocksLoopForwarding)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto functionType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  auto & constantZero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);

  auto & storeInitNode =
      StoreNonVolatileOperation::CreateNode(p, *constantZero.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeInitNode).begin();

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto pLoopVar = thetaNode.AddLoopVar(&p);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);
  auto ioLoopVar = thetaNode.AddLoopVar(&io0);
  auto resultLoopVar = thetaNode.AddLoopVar(constantZero.output(0));
  auto & constantZeroInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 0);

  auto & volatileStoreNode = StoreVolatileOperation::CreateNode(
      *pLoopVar.pre,
      *constantZeroInLoop.output(0),
      *ioLoopVar.pre,
      { memLoopVar.pre },
      4);
  auto & memVolatile = *StoreOperation::MemoryStateOutputs(volatileStoreNode).begin();

  auto & loadNode =
      LoadNonVolatileOperation::CreateNode(*pLoopVar.pre, { &memVolatile }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  resultLoopVar.post->divert_to(&loadedValue);

  lambdaNode.finalize({ resultLoopVar.output, &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 1u);
}

TEST(StoreValueForwardingTests, AliasingStoreBlocksLoopForwarding)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto functionType = rvsdg::FunctionType::Create(
      { pointerType, pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & q = *lambdaNode.GetFunctionArguments()[1];
  auto & io0 = *lambdaNode.GetFunctionArguments()[2];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[3];

  auto & constantZero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);
  auto & constantOne = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 1);

  auto & storeInitNode =
      StoreNonVolatileOperation::CreateNode(p, *constantZero.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeInitNode).begin();

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto pLoopVar = thetaNode.AddLoopVar(&p);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);
  auto qLoopVar = thetaNode.AddLoopVar(&q);
  auto resultLoopVar = thetaNode.AddLoopVar(constantOne.output(0));
  auto & constantOneInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 1);

  auto & aliasingStoreNode = StoreNonVolatileOperation::CreateNode(
      *qLoopVar.pre,
      *constantOneInLoop.output(0),
      { memLoopVar.pre },
      4);
  auto & memAfterAliasingStore = *StoreOperation::MemoryStateOutputs(aliasingStoreNode).begin();

  auto & loadNode = LoadNonVolatileOperation::CreateNode(
      *pLoopVar.pre,
      { &memAfterAliasingStore },
      bits32Type,
      4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  resultLoopVar.post->divert_to(&loadedValue);

  lambdaNode.finalize({ resultLoopVar.output, &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 1u);
}

TEST(StoreValueForwardingTests, ClobberingCallBlocksLoopForwarding)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto functionType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  const auto calleeType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { ioStateType, memoryStateType });

  auto & opaqueImport = LlvmFunctionImport::create(graph, calleeType, "opaque");
  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];
  auto opaqueContextVar = lambdaNode.AddContextVar(opaqueImport);

  auto & constantZero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);

  auto & storeInitNode =
      StoreNonVolatileOperation::CreateNode(p, *constantZero.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeInitNode).begin();

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto pLoopVar = thetaNode.AddLoopVar(&p);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);
  auto ioLoopVar = thetaNode.AddLoopVar(&io0);
  auto opaqueLoopVar = thetaNode.AddLoopVar(opaqueContextVar.inner);
  auto resultLoopVar = thetaNode.AddLoopVar(constantZero.output(0));

  auto & callNode =
      CallOperation::CreateNode(opaqueLoopVar.pre, calleeType, { ioLoopVar.pre, memLoopVar.pre });
  auto & callMemory = CallOperation::GetMemoryStateOutput(callNode);

  auto & loadNode =
      LoadNonVolatileOperation::CreateNode(*pLoopVar.pre, { &callMemory }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  resultLoopVar.post->divert_to(&loadedValue);

  lambdaNode.finalize({ resultLoopVar.output, ioLoopVar.output, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 1u);
}

TEST(StoreValueForwardingTests, DoesNotForwardLoopVariantAddress)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto bits32Type = IntegerType::create(32);
  const auto arrayType = ArrayType::Create(bits32Type, 4);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto functionType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto & io0 = *lambdaNode.GetFunctionArguments()[0];

  auto & constantZero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);
  auto & constantOne = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 1);
  auto allocaOutputs = AllocaOperation::create(arrayType, constantOne.output(0), 4);
  auto * zeroIndexPointer = GetElementPtrOperation::create(
      allocaOutputs[0],
      { constantZero.output(0), constantZero.output(0) },
      arrayType);
  auto & storeInitNode = StoreNonVolatileOperation::CreateNode(
      *zeroIndexPointer,
      *constantZero.output(0),
      { allocaOutputs[1] },
      4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeInitNode).begin();

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto arrayLoopVar = thetaNode.AddLoopVar(allocaOutputs[0]);
  auto indexLoopVar = thetaNode.AddLoopVar(constantZero.output(0));
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);
  auto & constantZeroInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 0);
  auto & constantOneInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 1);

  auto * address = GetElementPtrOperation::create(
      arrayLoopVar.pre,
      { constantZeroInLoop.output(0), indexLoopVar.pre },
      arrayType);
  auto & loadNode =
      LoadNonVolatileOperation::CreateNode(*address, { memLoopVar.pre }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  auto & mem2 = *LoadOperation::MemoryStateOutputs(loadNode).begin();

  auto & addNode = IntegerAddOperation::createNode(32, loadedValue, *constantOneInLoop.output(0));
  auto & newValue = *addNode.output(0);
  auto & storeNode = StoreNonVolatileOperation::CreateNode(*address, newValue, { &mem2 }, 4);
  auto & mem3 = *StoreOperation::MemoryStateOutputs(storeNode).begin();

  auto & nextIndex =
      *IntegerAddOperation::createNode(32, *indexLoopVar.pre, *constantOneInLoop.output(0))
           .output(0);
  indexLoopVar.post->divert_to(&nextIndex);
  memLoopVar.post->divert_to(&mem3);

  lambdaNode.finalize({ constantZero.output(0), &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 1u);
}

TEST(StoreValueForwardingTests, MutuallyDependentLoopVariablesDoNotRecurse)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto pointerType = PointerType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto functionType = rvsdg::FunctionType::Create(
      { pointerType, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & lambdaNode = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "func", Linkage::internalLinkage));
  auto & p = *lambdaNode.GetFunctionArguments()[0];
  auto & io0 = *lambdaNode.GetFunctionArguments()[1];
  auto & mem0 = *lambdaNode.GetFunctionArguments()[2];

  auto & constantZero = IntegerConstantOperation::createNode(*lambdaNode.subregion(), 32, 0);
  auto & storeInitNode =
      StoreNonVolatileOperation::CreateNode(p, *constantZero.output(0), { &mem0 }, 4);
  auto & mem1 = *StoreOperation::MemoryStateOutputs(storeInitNode).begin();

  auto & thetaNode = *rvsdg::ThetaNode::create(lambdaNode.subregion());
  auto & predicate = rvsdg::ControlConstantOperation::create(*thetaNode.subregion(), 2, 0);
  thetaNode.set_predicate(&predicate);

  auto firstLoopVar = thetaNode.AddLoopVar(&p);
  auto secondLoopVar = thetaNode.AddLoopVar(&p);
  auto memLoopVar = thetaNode.AddLoopVar(&mem1);
  auto resultLoopVar = thetaNode.AddLoopVar(constantZero.output(0));
  firstLoopVar.post->divert_to(secondLoopVar.pre);
  secondLoopVar.post->divert_to(firstLoopVar.pre);

  auto & constantZeroInLoop = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 0);
  auto * storeAddress = GetElementPtrOperation::create(
      firstLoopVar.pre,
      { constantZeroInLoop.output(0) },
      bits32Type);
  auto & loadNode =
      LoadNonVolatileOperation::CreateNode(*firstLoopVar.pre, { memLoopVar.pre }, bits32Type, 4);
  auto & loadedValue = LoadOperation::LoadedValueOutput(loadNode);
  auto & mem2 = *LoadOperation::MemoryStateOutputs(loadNode).begin();
  auto & storeNode =
      StoreNonVolatileOperation::CreateNode(*storeAddress, loadedValue, { &mem2 }, 4);
  auto & mem3 = *StoreOperation::MemoryStateOutputs(storeNode).begin();
  memLoopVar.post->divert_to(&mem3);
  resultLoopVar.post->divert_to(&loadedValue);

  lambdaNode.finalize({ resultLoopVar.output, &io0, memLoopVar.output });
  rvsdg::GraphExport::Create(*lambdaNode.output(), "func");

  // Act
  RunStoreValueForwarding(rvsdgModule);

  // Assert
  size_t thetaLoadCount = 0;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<LoadOperation>(&node))
      thetaLoadCount++;
  }
  EXPECT_EQ(thetaLoadCount, 0u);
}
