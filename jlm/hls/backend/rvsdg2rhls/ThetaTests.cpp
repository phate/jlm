/*
 * Copyright 2022 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/hls/backend/rvsdg2rhls/ThetaConversion.hpp>
#include <jlm/hls/ir/hls.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/MatchOperation.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/rvsdg/bitstring/arithmetic.hpp>
#include <jlm/rvsdg/bitstring/comparison.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/view.hpp>

TEST(ThetaConversionTests, TestUnknownBoundaries)
{
  using namespace jlm::llvm;
  using namespace jlm::hls;

  // Arrange
  auto b32 = jlm::rvsdg::BitType::Create(32);
  auto ft = jlm::rvsdg::FunctionType::Create({ b32, b32, b32 }, { b32, b32, b32 });

  LlvmRvsdgModule rm(jlm::util::FilePath(""), "", "");

  auto lambda = jlm::rvsdg::LambdaNode::Create(
      rm.Rvsdg().GetRootRegion(),
      HlsLambdaOperation::Create(ft, "f"));

  auto theta = jlm::rvsdg::ThetaNode::create(lambda->subregion());
  auto idv = theta->AddLoopVar(lambda->GetFunctionArguments()[0]);
  auto lvs = theta->AddLoopVar(lambda->GetFunctionArguments()[1]);
  auto lve = theta->AddLoopVar(lambda->GetFunctionArguments()[2]);

  auto arm = jlm::rvsdg::CreateOpNode<jlm::rvsdg::bitadd_op>({ idv.pre, lvs.pre }, 32).output(0);
  auto cmp = jlm::rvsdg::CreateOpNode<jlm::rvsdg::bitult_op>({ arm, lve.pre }, 32).output(0);
  auto & integerCmp = BitToIntegerTypeOperation::createNode(*cmp, IntegerType::create(1));
  auto & matchNode = MatchOperation::CreateNode(*integerCmp.output(0), { { 1, 1 } }, 0, 2);

  idv.post->divert_to(arm);
  theta->set_predicate(matchNode.output(0));

  auto f = lambda->finalize({ theta->output(0), theta->output(1), theta->output(2) });
  jlm::rvsdg::GraphExport::Create(*f, "");

  jlm::rvsdg::view(rm.Rvsdg(), stdout);

  // Act
  jlm::util::StatisticsCollector statisticsCollector;
  ThetaNodeConversion::CreateAndRun(rm, statisticsCollector);
  jlm::rvsdg::view(rm.Rvsdg(), stdout);

  // Assert
  auto lambdaRegion = lambda->subregion();
  EXPECT_TRUE(jlm::rvsdg::Region::containsNodeType<LoopNode>(*lambdaRegion, true));
  EXPECT_TRUE(jlm::rvsdg::Region::containsOperation<PredicateBufferOperation>(*lambdaRegion, true));
  EXPECT_TRUE(
      jlm::rvsdg::Region::containsOperation<jlm::hls::BranchOperation>(*lambdaRegion, true));
  EXPECT_TRUE(jlm::rvsdg::Region::containsOperation<MuxOperation>(*lambdaRegion, true));
  // Check that two constant buffers are created for the loop invariant variables
  EXPECT_TRUE(
      jlm::rvsdg::Region::containsOperation<LoopConstantBufferOperation>(*lambdaRegion, true));
  EXPECT_EQ(lambdaRegion->argument(0)->nusers(), 1u);
  auto & loopNode =
      jlm::rvsdg::AssertGetOwnerNode<LoopNode>(lambdaRegion->argument(0)->SingleUser());
  {
    EXPECT_TRUE(jlm::rvsdg::IsOwnerNodeOperation<LoopConstantBufferOperation>(
        loopNode.subregion()->argument(3)->SingleUser()));
  }
  {
    EXPECT_TRUE(jlm::rvsdg::IsOwnerNodeOperation<LoopConstantBufferOperation>(
        loopNode.subregion()->argument(4)->SingleUser()));
  }
}
