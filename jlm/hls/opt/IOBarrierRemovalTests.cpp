/*
 * Copyright 2025 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/hls/opt/IOBarrierRemoval.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/IOBarrier.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/rvsdg/bitstring/type.hpp>
#include <jlm/rvsdg/SimpleNode.hpp>

TEST(IOBarrierRemovalTests, IOBarrierRemoval)
{
  using namespace jlm::hls;
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto i32Type = BitType::Create(32);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  const auto functionType = FunctionType::Create(
      { i32Type, i32Type, ioStateType, memStateType },
      { i32Type, ioStateType, memStateType });

  jlm::llvm::LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  const auto & rvsdg = rvsdgModule.Rvsdg();

  const auto lambdaNode = LambdaNode::Create(
      rvsdg.GetRootRegion(),
      LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));

  auto x = lambdaNode->GetFunctionArguments()[0];
  auto y = lambdaNode->GetFunctionArguments()[1];
  auto & ioState = LlvmLambdaOperation::getIOStateArgument(*lambdaNode);
  auto & memState = LlvmLambdaOperation::getMemoryStateArgument(*lambdaNode);

  auto & ioBarrierNode = jlm::rvsdg::CreateOpNode<IOBarrierOperation>({ x, &ioState }, i32Type);

  auto & sdivNode =
      createIntegerBinaryNodeWithBitBridges<IntegerSDivOperation>(32, *ioBarrierNode.output(0), *y);

  const auto lambdaOutput = lambdaNode->finalize({ sdivNode.output(0), &ioState, &memState });

  GraphExport::Create(*lambdaOutput, "f");

  // Act
  jlm::hls::IOBarrierRemoval ioBarrierRemoval;
  jlm::util::StatisticsCollector statisticsCollector;
  ioBarrierRemoval.Run(rvsdgModule, statisticsCollector);

  // Assert
  EXPECT_FALSE(Region::containsOperation<IOBarrierOperation>(rvsdg.GetRootRegion(), true));
}
