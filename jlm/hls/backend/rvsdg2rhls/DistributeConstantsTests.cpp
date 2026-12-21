/*
 * Copyright 2025 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/hls/backend/rvsdg2rhls/distribute-constants.hpp>
#include <jlm/hls/ir/hls.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/TestOperations.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/view.hpp>
#include <jlm/util/Statistics.hpp>

static jlm::rvsdg::Output *
asBitIfInteger(jlm::rvsdg::Output * output)
{
  const auto integerType = std::dynamic_pointer_cast<const jlm::llvm::IntegerType>(output->Type());
  if (!integerType)
    return output;

  return jlm::llvm::IntegerToBitTypeOperation::createNode(
             *output,
             jlm::rvsdg::BitType::Create(integerType->numBits()))
      .output(0);
}

TEST(DistributeConstantsTests, GammaSubregionUsage)
{
  using namespace jlm::hls;
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  auto controlType = ControlType::Create(3);
  auto bit32Type = BitType::Create(32);
  auto functionType = FunctionType::Create({ controlType }, { bit32Type });

  jlm::llvm::LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode =
      LambdaNode::Create(rvsdg.GetRootRegion(), HlsLambdaOperation::Create(functionType, "f"));
  auto controlArgument = lambdaNode->GetFunctionArguments()[0];

  auto & constantNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 5);

  auto gammaNode = GammaNode::create(controlArgument, 3);
  auto entryVariable = gammaNode->AddEntryVar(asBitIfInteger(constantNode.output(0)));

  auto testNode0 = TestOperation::createNode(
      gammaNode->subregion(0),
      { entryVariable.branchArgument[0] },
      { bit32Type });

  auto testNode1 = TestOperation::createNode(
      gammaNode->subregion(1),
      { entryVariable.branchArgument[1] },
      { bit32Type });

  auto exitVariable = gammaNode->AddExitVar(
      { testNode0->output(0), testNode1->output(0), entryVariable.branchArgument[2] });

  auto lambdaOutput = lambdaNode->finalize({ exitVariable.output });

  jlm::rvsdg::GraphExport::Create(*lambdaOutput, "");

  view(rvsdg, stdout);

  // Act
  StatisticsCollector statisticsCollector;
  ConstantDistribution::CreateAndRun(rvsdgModule, statisticsCollector);
  view(rvsdg, stdout);

  // Assert
  EXPECT_EQ(lambdaNode->subregion()->numNodes(), 3u);

  {
    // check subregion 0 - we expect the constantNode to be distributed into this subregion
    EXPECT_EQ(gammaNode->subregion(0)->numNodes(), 3u);
    auto [conversionNode, conversionOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerToBitTypeOperation>(*testNode0->input(0)->origin());
    ASSERT_TRUE(conversionNode && conversionOperation);
    auto [distributedConstantNode, distributedConstantOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
            *conversionNode->input(0)->origin());
    ASSERT_TRUE(distributedConstantNode && distributedConstantOperation);
    EXPECT_EQ(distributedConstantOperation->Representation().to_uint(), 5u);
  }

  {
    // check subregion 1 - we expect the constantNode to be distributed into this subregion
    EXPECT_EQ(gammaNode->subregion(1)->numNodes(), 3u);
    auto [conversionNode, conversionOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerToBitTypeOperation>(*testNode1->input(0)->origin());
    ASSERT_TRUE(conversionNode && conversionOperation);
    auto [distributedConstantNode, distributedConstantOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
            *conversionNode->input(0)->origin());
    ASSERT_TRUE(distributedConstantNode && distributedConstantOperation);
    EXPECT_EQ(distributedConstantOperation->Representation().to_uint(), 5u);
  }

  {
    // check subregion 2 - we expect the constantNode to be distributed into this subregion
    EXPECT_EQ(gammaNode->subregion(2)->numNodes(), 2u);
    auto [conversionNode, conversionOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerToBitTypeOperation>(
            *exitVariable.branchResult[2]->origin());
    ASSERT_TRUE(conversionNode && conversionOperation);
    auto [distributedConstantNode, distributedConstantOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
            *conversionNode->input(0)->origin());
    ASSERT_TRUE(distributedConstantNode && distributedConstantOperation);
    EXPECT_EQ(distributedConstantOperation->Representation().to_uint(), 5u);
  }
}

TEST(DistributeConstantsTests, NestedGammas)
{
  using namespace jlm::hls;
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  auto controlType = ControlType::Create(2);
  auto bit32Type = BitType::Create(32);
  auto functionType = FunctionType::Create({ controlType }, { bit32Type });

  jlm::llvm::LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode =
      LambdaNode::Create(rvsdg.GetRootRegion(), HlsLambdaOperation::Create(functionType, "f"));
  auto controlArgument = lambdaNode->GetFunctionArguments()[0];

  auto & constantNode = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 5);

  auto gammaNodeOuter = GammaNode::create(controlArgument, 2);
  auto entryVarConstant = gammaNodeOuter->AddEntryVar(asBitIfInteger(constantNode.output(0)));

  // gammaNodeOuter subregion 0
  auto testNode0 = TestOperation::createNode(
      gammaNodeOuter->subregion(0),
      { entryVarConstant.branchArgument[0] },
      { bit32Type });

  // gammaNodeOuter subregion 1
  auto controlConstant = &ControlConstantOperation::create(*gammaNodeOuter->subregion(1), 2, 0);
  auto gammaNodeInner = GammaNode::create(controlConstant, 2);
  auto entryVariable = gammaNodeInner->AddEntryVar(entryVarConstant.branchArgument[1]);
  auto exitVariableInner = gammaNodeInner->AddExitVar(
      { entryVariable.branchArgument[0], entryVariable.branchArgument[1] });

  auto exitVariableOuter =
      gammaNodeOuter->AddExitVar({ testNode0->output(0), exitVariableInner.output });

  auto testNode1 = TestOperation::createNode(
      lambdaNode->subregion(),
      { exitVariableOuter.output },
      { bit32Type });

  auto lambdaOutput = lambdaNode->finalize({ testNode1->output(0) });

  jlm::rvsdg::GraphExport::Create(*lambdaOutput, "");

  view(rvsdg, stdout);

  // Act
  StatisticsCollector statisticsCollector;
  ConstantDistribution::CreateAndRun(rvsdgModule, statisticsCollector);
  view(rvsdg, stdout);

  // Assert
  EXPECT_EQ(lambdaNode->subregion()->numNodes(), 4u);

  {
    // check gammaNodeOuter subregion 0
    EXPECT_EQ(gammaNodeOuter->subregion(0)->numNodes(), 3u);
    auto [conversionNode, conversionOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerToBitTypeOperation>(*testNode0->input(0)->origin());
    ASSERT_TRUE(conversionNode && conversionOperation);
    auto [distributedConstantNode, distributedConstantOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(
            *conversionNode->input(0)->origin());
    ASSERT_TRUE(distributedConstantNode && distributedConstantOperation);
    EXPECT_EQ(distributedConstantOperation->Representation().to_uint(), 5u);
  }

  {
    // check gammaNodeOuter subregion 1
    // The constantNode was copied into this region (even though it does not have a user), so we
    // expect one more node than before the transformation.
    EXPECT_EQ(gammaNodeOuter->subregion(1)->numNodes(), 4u);

    {
      // check gammaNodeInner subregion 0
      EXPECT_EQ(gammaNodeInner->subregion(0)->numNodes(), 0u);
    }

    {
      // check gammaNodeInner subregion 1
      EXPECT_EQ(gammaNodeInner->subregion(1)->numNodes(), 0u);
    }
  }

  EXPECT_TRUE(TryGetOwnerNode<GammaNode>(*testNode1->input(0)->origin()));
}

TEST(DistributeConstantsTests, Theta)
{
  using namespace jlm::hls;
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  auto controlType = ControlType::Create(3);
  auto bit32Type = BitType::Create(32);
  auto functionType = FunctionType::Create({}, { bit32Type, bit32Type, bit32Type });

  jlm::llvm::LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode =
      LambdaNode::Create(rvsdg.GetRootRegion(), HlsLambdaOperation::Create(functionType, "f"));

  auto & constantNode0 = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 0);
  auto & constantNode2 = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 2);
  auto * constantNode0Bit = asBitIfInteger(constantNode0.output(0));
  auto * constantNode2Bit = asBitIfInteger(constantNode2.output(0));

  auto thetaNode = ThetaNode::create(lambdaNode->subregion());

  auto loopVar0 = thetaNode->AddLoopVar(constantNode0Bit);
  auto loopVar1 = thetaNode->AddLoopVar(constantNode0Bit);
  auto loopVar2 = thetaNode->AddLoopVar(constantNode2Bit);

  auto testNode0 =
      TestOperation::createNode(thetaNode->subregion(), { loopVar0.pre }, { bit32Type });
  auto & constantNode1 = IntegerConstantOperation::createNode(*thetaNode->subregion(), 32, 1);
  auto * constantNode1Bit = asBitIfInteger(constantNode1.output(0));
  auto testNode2 =
      TestOperation::createNode(thetaNode->subregion(), { loopVar2.pre }, { bit32Type });

  loopVar0.post->divert_to(testNode0->output(0));
  loopVar1.post->divert_to(constantNode1Bit);

  auto testNode1 =
      TestOperation::createNode(thetaNode->subregion(), { loopVar0.output }, { bit32Type });

  auto lambdaOutput =
      lambdaNode->finalize({ testNode1->output(0), loopVar1.output, loopVar2.output });

  jlm::rvsdg::GraphExport::Create(*lambdaOutput, "");

  view(rvsdg, stdout);

  // Act
  StatisticsCollector statisticsCollector;
  ConstantDistribution::CreateAndRun(rvsdgModule, statisticsCollector);
  view(rvsdg, stdout);

  // Arrange
  // We expect constantNode1 to be distributed from the theta subregion to the lambda subregion
  EXPECT_EQ(lambdaNode->subregion()->numNodes(), 8u);

  // We expect constantNode2 to be distributed from the lambda subregion to the theta subregion
  EXPECT_EQ(thetaNode->subregion()->numNodes(), 7u);

  {
    // We expect no changes with loopVar0
    auto loopVar = thetaNode->MapOutputLoopVar(*thetaNode->output(0));
    EXPECT_EQ(lambdaNode->subregion()->result(0)->origin(), testNode1->output(0));
    EXPECT_EQ(loopVar.output, testNode1->input(0)->origin());
    EXPECT_EQ(loopVar.post->origin(), testNode0->output(0));
    EXPECT_EQ(testNode0->input(0)->origin(), loopVar.pre);
    EXPECT_EQ(loopVar.input->origin(), constantNode0Bit);
  }

  {
    // We expect constantNode1 to be distributed from the theta subregion to the lambda subregion,
    // rendering loopVar1 to be dead
    auto loopVar = thetaNode->MapOutputLoopVar(*thetaNode->output(1));
    EXPECT_TRUE(loopVar.output->IsDead());
    EXPECT_TRUE(loopVar.pre->IsDead());

    auto [constantNode, constantOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerToBitTypeOperation>(
            *lambdaNode->subregion()->result(1)->origin());
    EXPECT_TRUE(constantNode && constantOperation);
    auto integerConstant =
        TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*constantNode->input(0)->origin());
    EXPECT_TRUE(integerConstant.first && integerConstant.second);
    EXPECT_EQ(integerConstant.second->Representation().to_uint(), 1u);
  }

  {
    // LoopVar2 was a passthrough so we expect it to be redirected to constantNode2
    const auto loopVar = thetaNode->MapOutputLoopVar(*thetaNode->output(2));
    auto [constantNode, constantOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerToBitTypeOperation>(*loopVar.post->origin());
    EXPECT_TRUE(constantNode && constantOperation);
    auto integerConstant =
        TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*constantNode->input(0)->origin());
    EXPECT_TRUE(integerConstant.first && integerConstant.second);
    EXPECT_EQ(integerConstant.second->Representation().to_uint(), 2u);
  }

  {
    // We expect constantNode2 to be distributed t o the theta subregion for testNode2
    auto [constantNode, constantOperation] =
        TryGetSimpleNodeAndOptionalOp<IntegerToBitTypeOperation>(*testNode2->input(0)->origin());
    EXPECT_TRUE(constantNode && constantOperation);
    auto integerConstant =
        TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*constantNode->input(0)->origin());
    EXPECT_TRUE(integerConstant.first && integerConstant.second);
    EXPECT_EQ(integerConstant.second->Representation().to_uint(), 2u);
  }
}

TEST(DistributeConstantsTests, Lambda)
{
  using namespace jlm::hls;
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;
  using namespace jlm::util;

  // Arrange
  auto bit32Type = BitType::Create(32);
  auto functionType = FunctionType::Create({}, { bit32Type });

  jlm::llvm::LlvmRvsdgModule rvsdgModule(FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto lambdaNode =
      LambdaNode::Create(rvsdg.GetRootRegion(), HlsLambdaOperation::Create(functionType, "f"));

  auto & constantNode0 = IntegerConstantOperation::createNode(*lambdaNode->subregion(), 32, 0);

  auto lambdaOutput = lambdaNode->finalize({ asBitIfInteger(constantNode0.output(0)) });

  GraphExport::Create(*lambdaOutput, "");

  view(rvsdg, stdout);

  // Act
  StatisticsCollector statisticsCollector;
  ConstantDistribution::CreateAndRun(rvsdgModule, statisticsCollector);
  view(rvsdg, stdout);

  // Arrange
  // We expect no change at all in the graph
  EXPECT_EQ(lambdaNode->subregion()->numNodes(), 2u);
}
