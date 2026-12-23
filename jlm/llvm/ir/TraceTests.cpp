/*
 * Copyright 2025 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/IOBarrier.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/Trace.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/theta.hpp>

#include <cassert>

TEST(TraceTests, testTracingMemoryHoistBarrier)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  rvsdg::Graph graph;

  const auto ptrType = PointerType::Create();
  const auto ioStateType = IOStateType::Create();

  const auto myPtr = &rvsdg::GraphImport::Create(graph, ptrType, "x");
  const auto myIo = &rvsdg::GraphImport::Create(graph, ioStateType, "io");

  const auto & hoistBarrier1 = MemoryHoistBarrierOperation::createNode(*myPtr, *myIo, 0);
  const auto hoistBarrier1Output = hoistBarrier1.output(0);

  const auto & hoistBarrier2 =
      MemoryHoistBarrierOperation::createNode(*hoistBarrier1Output, *myIo, 0);
  const auto hoistBarrier2Output = hoistBarrier2.output(0);

  // Act & Assert
  OutputTracer tracer;
  EXPECT_EQ(&tracer.trace(*hoistBarrier1Output), myPtr);
  EXPECT_EQ(&tracer.trace(*hoistBarrier2Output), myPtr);

  tracer.setTracingThroughHoistBarriers(false);
  EXPECT_EQ(&tracer.trace(*hoistBarrier1Output), hoistBarrier1Output);
  EXPECT_EQ(&tracer.trace(*hoistBarrier2Output), hoistBarrier2Output);
}

TEST(TraceTests, testGetConstantSignedInteger)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Creates a graph that looks like
  //
  //     BITS64(-37)
  //         |
  //         v
  //   +-------------------------------------------+
  //   | LAMBDA f()                                |
  //   +-------------------------------------------+
  //   |     |                                     |
  //   |     |                                     |
  //   |     |                                     |
  //   |     |     IntegerConstantOperation(20)    |
  //   |     v        |                            |
  //   |   MATCH      |                            |
  //   |     v        v                            |
  //   |   +-----------------------+               |
  //   |   |  gamma                |               |
  //   |   | +-------+   +-------+ |               |
  //   |   | |   |   |   |   |   | |               |
  //   |   | |   v   |   |   v   | |               |
  //   |   | +-------+   +-------+ |               |
  //   |   +-----------------------+               |
  //   |              |                            |
  //   |              v                            |
  //   +-------------------------------------------+
  // And checks that outputs with constant integer values lead to the correct value.
  //

  // Arrange
  rvsdg::Graph graph;

  const auto int64Type = rvsdg::BitType::Create(64);
  const auto int32Type = rvsdg::BitType::Create(32);
  const auto ioStateType = IOStateType::Create();
  const auto memStateType = MemoryStateType::Create();

  const auto bits64Output = &rvsdg::BitConstantOperation::create(
      graph.GetRootRegion(),
      rvsdg::BitValueRepresentation(64, -37));

  const auto functionType = rvsdg::FunctionType::Create(
      { ioStateType, memStateType },
      { int32Type, ioStateType, memStateType });
  const auto lambdaNode = jlm::rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      jlm::llvm::LlvmLambdaOperation::Create(
          functionType,
          "f",
          jlm::llvm::Linkage::externalLinkage));

  const auto bits64CtxVar = lambdaNode->AddContextVar(*bits64Output).inner;
  const auto matchOutput = MatchOperation::Create(*bits64CtxVar, { { 0, 0 } }, 1, 2);
  const auto & integerConstantNode =
      IntegerConstantOperation::Create(*lambdaNode->subregion(), 32, 20);

  auto & gammaNode = *rvsdg::GammaNode::create(matchOutput, 2);
  const auto entryVar = gammaNode.AddEntryVar(integerConstantNode.output(0));

  const auto exitVarOutput =
      gammaNode.AddExitVar({ entryVar.branchArgument[0], entryVar.branchArgument[1] }).output;
  const auto lambdaOutput = lambdaNode->finalize(
      { exitVarOutput,
        &jlm::llvm::LlvmLambdaOperation::getIOStateArgument(*lambdaNode),
        &jlm::llvm::LlvmLambdaOperation::getMemoryStateArgument(*lambdaNode) });

  // Assert

  // The -37 can be found both inside and outside the lambda
  EXPECT_EQ(tryGetConstantSignedInteger(*bits64Output), -37);
  EXPECT_EQ(tryGetConstantSignedInteger(*bits64CtxVar), -37);

  // The 20 can be found both before, inside and after the gamma
  EXPECT_EQ(tryGetConstantSignedInteger(*integerConstantNode.output(0)), 20u);
  EXPECT_EQ(tryGetConstantSignedInteger(*entryVar.branchArgument[0]), 20u);
  EXPECT_EQ(tryGetConstantSignedInteger(*entryVar.branchArgument[1]), 20u);
  EXPECT_EQ(tryGetConstantSignedInteger(*exitVarOutput), 20u);

  // A match output is not a constant integer, neither is the lambda output
  EXPECT_EQ(tryGetConstantSignedInteger(*matchOutput), std::nullopt);
  EXPECT_EQ(tryGetConstantSignedInteger(*lambdaOutput), std::nullopt);
}

TEST(TraceTests, testGetConstantSignedIntegerThroughBitIntegerTypeConversions)
{
  using namespace jlm;
  using namespace jlm::llvm;

  rvsdg::Graph graph;
  const auto bitType = rvsdg::BitType::Create(32);
  const auto integerType = IntegerType::create(32);
  auto & bitConstant = rvsdg::BitConstantOperation::create(
      graph.GetRootRegion(),
      rvsdg::BitValueRepresentation(32, -20));

  auto & integerNode = BitToIntegerTypeOperation::createNode(bitConstant, integerType);
  auto & bitNode = IntegerToBitTypeOperation::createNode(*integerNode.output(0), bitType);

  EXPECT_EQ(&jlm::llvm::traceOutput(*integerNode.output(0), true), &bitConstant);
  EXPECT_EQ(&jlm::llvm::traceOutput(*bitNode.output(0), true), &bitConstant);
  EXPECT_EQ(tryGetConstantSignedInteger(*integerNode.output(0)), -20);
  EXPECT_EQ(tryGetConstantSignedInteger(*bitNode.output(0)), -20);
}

TEST(TraceTests, testGetConstantSignedIntegerExtAndTrunc)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Creates an RVSDG graph that look like:
   *
   * c = BITS32(5)
   * sext = SExt(32 -> 64) c  // Should be 5
   * zext = ZExt(32 -> 64) c  // Should be 5
   *
   * c2 = BITS8(-20)          // Should be -20  (0b1110 1100)
   * sext2 = SExt(8 -> 32) c2 // Should be -20  (0b1111 .... 1110 1100)
   * zext2 = ZExt(8 -> 32) c2 // Should be 236  (0b0000 .... 1110 1100)
   *
   * c3 = BITS32(1023)
   * trunc3 = Trunc(32 -> 8)       // Should be -1   (0b1111 1111)
   * sext3 = SExt(8 -> 32) trunc3  // Should be -1   (0b1111 .... 1111 1111)
   * zext3 = ZExt(8 -> 32) trunc3  // Should be  255 (0b0000 .... 1111 1111)
   *
   * and uses tryGetConstantSignedInteger to get the integer values of the different constants.
   */

  // Arrange
  rvsdg::Graph graph;

  const auto int64Type = rvsdg::BitType::Create(64);
  const auto int32Type = rvsdg::BitType::Create(32);
  const auto int8Type = rvsdg::BitType::Create(8);

  auto & bits32Output5 = *IntegerConstantOperation::Create(graph.GetRootRegion(), 32, 5).output(0);
  auto & integer32Output5 =
      BitToIntegerTypeOperation::createNode(bits32Output5, IntegerType::create(32));
  auto & sextOutput = SExtOperation::create(64, *integer32Output5.output(0));
  auto & zextOutput = ZExtOperation::create(64, *integer32Output5.output(0));

  auto & bits8OutputMinus20 =
      *IntegerConstantOperation::Create(graph.GetRootRegion(), 8, -20).output(0);
  auto & integer8OutputMinus20 =
      BitToIntegerTypeOperation::createNode(bits8OutputMinus20, IntegerType::create(8));
  auto & sext2Output = SExtOperation::create(32, *integer8OutputMinus20.output(0));
  auto & zext2Output = ZExtOperation::create(32, *integer8OutputMinus20.output(0));

  auto & bits32Output1023 =
      *IntegerConstantOperation::Create(graph.GetRootRegion(), 32, 1023).output(0);
  auto & integer32Output1023 =
      BitToIntegerTypeOperation::createNode(bits32Output1023, IntegerType::create(32));
  auto & truncOutput = TruncOperation::create(8, *integer32Output1023.output(0));
  auto & integerTruncOutput =
      BitToIntegerTypeOperation::createNode(truncOutput, IntegerType::create(8));
  auto & sext3Output = SExtOperation::create(32, *integerTruncOutput.output(0));
  auto & zext3Output = ZExtOperation::create(32, *integerTruncOutput.output(0));

  // Assert
  // c = BITS32(5), sext = SExt(32 -> 64), zext = ZExt(32 -> 64)
  EXPECT_EQ(tryGetConstantSignedInteger(bits32Output5), 5u);
  EXPECT_EQ(tryGetConstantSignedInteger(sextOutput), 5u);
  EXPECT_EQ(tryGetConstantSignedInteger(zextOutput), 5u);

  // c2 = BITS8(-20), sext2 = SExt(8 -> 32), zext2 = ZExt(8 -> 32)
  EXPECT_EQ(tryGetConstantSignedInteger(bits8OutputMinus20), -20);
  EXPECT_EQ(tryGetConstantSignedInteger(sext2Output), -20);
  EXPECT_EQ(tryGetConstantSignedInteger(zext2Output), 236u);

  // c3 = BITS32(1023), trunc3 = Trunc(32 -> 8), sext3 = SExt(8 -> 32), zext3 = ZExt(8 -> 32)
  EXPECT_EQ(tryGetConstantSignedInteger(bits32Output1023), 1023u);
  EXPECT_EQ(tryGetConstantSignedInteger(truncOutput), -1);
  EXPECT_EQ(tryGetConstantSignedInteger(sext3Output), -1);
  EXPECT_EQ(tryGetConstantSignedInteger(zext3Output), 255u);
}

TEST(TraceTests, testGetConstantSignedIntegerExtThroughGamma)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Creates an RVSDG graph that look like:
   *
   * x = BITS8(-20)
   * c = CTRL(1)
   *
   * exitVar = gamma c x
   *   [_, x1] {
   *   } [x1]
   *   [_, x2] {
   *   } [x2]
   *
   * sext = SExt[8->32] exitVar   // should be -20   (0xFFFFFFEC)
   * trunc = Trunc[32->16] sext   // should be -20   (0xFFEC)
   * zext = ZExt[16->32] trunc    // should be 65516 (0x0000FFEC)
   *
   * GraphExport(zext)
   *
   * and uses tryGetConstantSignedInteger to get the integer values conversion outputs
   */

  // Arrange
  rvsdg::Graph graph;

  auto & bits32Output = *IntegerConstantOperation::Create(graph.GetRootRegion(), 8, -20).output(0);
  auto & controlOutput = rvsdg::ControlConstantOperation::create(graph.GetRootRegion(), 2, 1);

  auto & gammaNode = *rvsdg::GammaNode::create(&controlOutput, 2);
  auto entryVar = gammaNode.AddEntryVar(&bits32Output);
  auto exitVarOutput = gammaNode.AddExitVar(entryVar.branchArgument).output;

  auto & integerOutput =
      BitToIntegerTypeOperation::createNode(*exitVarOutput, IntegerType::create(8));
  auto & sextOutput = SExtOperation::create(32, *integerOutput.output(0));
  auto & truncOutput = TruncOperation::create(16, sextOutput);
  auto & integerTruncOutput =
      BitToIntegerTypeOperation::createNode(truncOutput, IntegerType::create(16));
  auto & zextOutput = ZExtOperation::create(32, *integerTruncOutput.output(0));

  // Assert
  // The -20 can be found through the gamma (invariant across both branches)
  EXPECT_EQ(tryGetConstantSignedInteger(bits32Output), -20);
  EXPECT_EQ(tryGetConstantSignedInteger(*exitVarOutput), -20);

  // After extensions and truncation
  EXPECT_EQ(tryGetConstantSignedInteger(sextOutput), -20);
  EXPECT_EQ(tryGetConstantSignedInteger(truncOutput), -20);
  EXPECT_EQ(tryGetConstantSignedInteger(zextOutput), 65516u);
}

TEST(TraceTests, testGetConstantSignedIntegerOnThetaOutput)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Creates an RVSDG that looks like:
   *
   * zero = I32(0)
   * thetaOut = THETA(zero)
   *   [_]{
   *     p = CTRL(0)
   *     c = I32(42)
   *   }[p, c]
   *
   * export(thetaOut)
   *
   * The constant 42 lives inside the theta subregion.
   * tryGetConstantSignedInteger from the outside still finds it.
   */

  // Arrange
  rvsdg::Graph graph;

  auto & zero = IntegerConstantOperation::Create(graph.GetRootRegion(), 32, 0);

  auto * theta = rvsdg::ThetaNode::create(&graph.GetRootRegion());
  auto loopVar = theta->AddLoopVar(zero.output(0));

  auto & c = IntegerConstantOperation::Create(*theta->subregion(), 32, 42);
  loopVar.post->divert_to(c.output(0));
  theta->set_predicate(&rvsdg::ControlConstantOperation::create(*theta->subregion(), 2, 1));

  // Assert
  EXPECT_EQ(tryGetConstantSignedInteger(*loopVar.output), 42);
}

TEST(TraceTests, testTraceAllPointerOriginsTheta)
{
  using namespace jlm;
  using namespace jlm::llvm;

  /**
   * Creates an RVSDG corresponding to the C code:
   *
   * \code{.c}
   * int func() {
   *     int array[101];
   *     int i = 0;
   *     int* p = &array;
   *
   *     do {
   *         *p = i;
   *         p++;
   *         i++;
   *     } while(i < 100);
   *     return *p;
   * }
   * \endcode
   *
   * The test checks that \ref jlm::llvm::TraceAllPointerOrigins is able to trace the origin of p,
   * both from within the loop, and after the loop.
   * The resulting \ref jlm::llvm::TraceCollection should have exactly one top origin: array,
   * and the offset should be unknown.
   */

  // Arrange
  rvsdg::Graph graph;

  const auto int32Type = rvsdg::BitType::Create(32);
  const auto pointerType = PointerType::Create();
  const auto arrayType = ArrayType::Create(int32Type, 100);

  auto & zero = IntegerConstantOperation::Create(graph.GetRootRegion(), 32, 0);
  auto & one = IntegerConstantOperation::Create(graph.GetRootRegion(), 32, 1);

  auto & allocaNode = AllocaOperation::createNode(arrayType, *one.output(0), 4);
  auto * arrayPointer = allocaNode.output(0);
  auto * initialPointer =
      GetElementPtrOperation::create(arrayPointer, { zero.output(0), zero.output(0) }, arrayType);

  auto * theta = rvsdg::ThetaNode::create(&graph.GetRootRegion());
  auto i = theta->AddLoopVar(zero.output(0));
  auto p = theta->AddLoopVar(initialPointer);

  auto & oneInLoop = IntegerConstantOperation::Create(*theta->subregion(), 32, 1);
  auto & hundredInLoop = IntegerConstantOperation::Create(*theta->subregion(), 32, 100);

  auto * incrementedPointer =
      GetElementPtrOperation::create(p.pre, { oneInLoop.output(0) }, int32Type);
  auto * incrementedI = IntegerAddOperation::createNode(32, *i.pre, *oneInLoop.output(0)).output(0);
  auto * isLessThanHundred =
      IntegerUltOperation::createNode(32, *incrementedI, *hundredInLoop.output(0)).output(0);
  auto & matchNode = MatchOperation::CreateNode(*isLessThanHundred, { { 1, 1 } }, 0, 2);

  i.post->divert_to(incrementedI);
  p.post->divert_to(incrementedPointer);
  theta->set_predicate(matchNode.output(0));

  auto * pAfterLoop = theta->output(1);

  // Act
  const auto pInLoopTraced = TracePointerOriginPrecise(*p.pre);
  TraceCollection pInLoopTraceCollection;
  ASSERT_TRUE(TraceAllPointerOrigins(pInLoopTraced, pInLoopTraceCollection, 16));

  const auto pAfterLoopTraced = TracePointerOriginPrecise(*pAfterLoop);
  TraceCollection pAfterLoopTraceCollection;
  ASSERT_TRUE(TraceAllPointerOrigins(pAfterLoopTraced, pAfterLoopTraceCollection, 16));

  // Assert
  EXPECT_EQ(pInLoopTraceCollection.TopOrigins.size(), 1u);
  EXPECT_EQ(pInLoopTraceCollection.TopOrigins.count(arrayPointer), 1u);
  EXPECT_EQ(pInLoopTraceCollection.TopOrigins.at(arrayPointer), std::nullopt);

  EXPECT_EQ(pAfterLoopTraceCollection.TopOrigins.size(), 1u);
  EXPECT_EQ(pAfterLoopTraceCollection.TopOrigins.count(arrayPointer), 1u);
  EXPECT_EQ(pAfterLoopTraceCollection.TopOrigins.at(arrayPointer), std::nullopt);
}
