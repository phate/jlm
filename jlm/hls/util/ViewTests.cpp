/*
 * Copyright 2024 David Metz <david.c.metz@ntnu.no>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/hls/ir/hls.hpp>
#include <jlm/hls/util/view.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/MatchOperation.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/view.hpp>

TEST(ViewTests, TestDumpDot)
{
  std::cout << std::endl << "### Test dump_dot ###" << std::endl << std::endl;

  using namespace jlm;
  using namespace jlm::hls;
  using namespace jlm::llvm;

  // Arrange
  auto b32 = IntegerType::create(32);
  auto ft = rvsdg::FunctionType::Create({}, { b32 });

  rvsdg::Graph graph;

  auto lambda =
      rvsdg::LambdaNode::Create(graph.GetRootRegion(), HlsLambdaOperation::Create(ft, "f"));

  auto & integerConstant = IntegerConstantOperation::createNode(*lambda->subregion(), 32, 0);

  auto f = lambda->finalize({ integerConstant.output(0) });
  rvsdg::GraphExport::Create(*f, "");

  rvsdg::view(graph, stdout);

  std::unordered_map<rvsdg::Output *, ViewColors> outputColor;
  std::unordered_map<rvsdg::Input *, ViewColors> inputColor;
  std::unordered_map<rvsdg::Output *, ViewColors> tailLabel;

  // Act
  auto dotOutput = ToDot(lambda->region(), outputColor, inputColor, tailLabel);

  // Assert
  EXPECT_GT(dotOutput.size(), 0u);
  EXPECT_NE(dotOutput.find("digraph G {"), std::string::npos);
  EXPECT_NE(dotOutput.find("subgraph cluster_"), std::string::npos);
  EXPECT_NE(dotOutput.find("tooltip=\"i32\""), std::string::npos);
  EXPECT_NE(dotOutput.find("I32_0_"), std::string::npos);
}

TEST(ViewTests, TestDumpDotTheta)
{
  using namespace jlm;
  using namespace jlm::hls;
  using namespace jlm::llvm;

  // Arrange
  auto b32 = IntegerType::create(32);
  auto ft = rvsdg::FunctionType::Create({ b32, b32, b32 }, { b32, b32, b32 });

  rvsdg::Graph graph;

  auto lambda =
      rvsdg::LambdaNode::Create(graph.GetRootRegion(), HlsLambdaOperation::Create(ft, "f"));

  auto theta = rvsdg::ThetaNode::create(lambda->subregion());
  auto idv = theta->AddLoopVar(lambda->GetFunctionArguments()[0]);
  auto lvs = theta->AddLoopVar(lambda->GetFunctionArguments()[1]);
  auto lve = theta->AddLoopVar(lambda->GetFunctionArguments()[2]);

  auto arm = IntegerAddOperation::createNode(32, *idv.pre, *lvs.pre).output(0);
  auto cmp = IntegerUltOperation::createNode(32, *arm, *lve.pre).output(0);
  auto & matchNode = MatchOperation::CreateNode(*cmp, { { 1, 1 } }, 0, 2);

  idv.post->divert_to(arm);
  theta->set_predicate(matchNode.output(0));

  auto f = lambda->finalize({ theta->output(0), theta->output(1), theta->output(2) });
  rvsdg::GraphExport::Create(*f, "");

  rvsdg::view(graph, stdout);

  std::unordered_map<rvsdg::Output *, ViewColors> outputColor;
  std::unordered_map<rvsdg::Input *, ViewColors> inputColor;
  std::unordered_map<rvsdg::Output *, ViewColors> tailLabel;
  // Act
  auto dotOutput = ToDot(lambda->region(), outputColor, inputColor, tailLabel);

  // Assert
  EXPECT_GT(dotOutput.size(), 0u);
  EXPECT_NE(dotOutput.find("digraph G {"), std::string::npos);
  EXPECT_NE(dotOutput.find("subgraph cluster_"), std::string::npos);
  EXPECT_NE(dotOutput.find("tooltip=\"i32\""), std::string::npos);
  EXPECT_NE(dotOutput.find("tooltip=\"ctl(2)\""), std::string::npos);
}
