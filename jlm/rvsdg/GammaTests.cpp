/*
 * Copyright 2014 2015 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/TestType.hpp>
#include <jlm/rvsdg/view.hpp>

TEST(GammaTests, test_gamma)
{
  using namespace jlm::rvsdg;

  Graph graph;
  auto cmp = &jlm::rvsdg::GraphImport::Create(graph, BitType::Create(2), "");
  auto v0 = &jlm::rvsdg::GraphImport::Create(graph, BitType::Create(32), "");
  auto v1 = &jlm::rvsdg::GraphImport::Create(graph, BitType::Create(32), "");
  auto v2 = &jlm::rvsdg::GraphImport::Create(graph, BitType::Create(32), "");
  auto v3 = &jlm::rvsdg::GraphImport::Create(graph, ControlType::Create(2), "");

  auto & matchNode = MatchOperation::CreateNode(*cmp, { { 0, 0 }, { 1, 1 } }, 2, 3);

  auto gamma = GammaNode::create(matchNode.output(0), 3);
  auto ev0 = gamma->AddEntryVar(v0);
  auto ev1 = gamma->AddEntryVar(v1);
  auto ev2 = gamma->AddEntryVar(v2);
  gamma->AddExitVar({ ev0.branchArgument[0], ev1.branchArgument[1], ev2.branchArgument[2] });

  GraphExport::Create(*gamma->output(0), "dummy");

  EXPECT_NE(gamma, nullptr);
  EXPECT_EQ(gamma->GetOperation(), GammaOperation(3));

  /* test gamma copy */

  auto gamma2 = static_cast<StructuralNode *>(gamma)->copy(
      &graph.GetRootRegion(),
      { matchNode.output(0), v0, v1, v2 });
  view(&graph.GetRootRegion(), stdout);
  EXPECT_NE(dynamic_cast<const GammaNode *>(gamma2), nullptr);

  /* test entry and exit variable iterators */

  auto gamma3 = GammaNode::create(v3, 2);
  EXPECT_TRUE(gamma3->GetEntryVars().empty());
  EXPECT_TRUE(gamma3->GetExitVars().empty());
}

TEST(GammaTests, TestPruneOutputs)
{
  using namespace jlm::rvsdg;

  // Arrange
  Graph rvsdg;
  auto vt = TestType::createValueType();
  ControlType ct(2);

  auto predicate = &jlm::rvsdg::GraphImport::Create(rvsdg, ControlType::Create(2), "");
  auto v0 = &jlm::rvsdg::GraphImport::Create(rvsdg, vt, "");
  auto v1 = &jlm::rvsdg::GraphImport::Create(rvsdg, vt, "");
  auto v2 = &jlm::rvsdg::GraphImport::Create(rvsdg, vt, "");
  auto v3 = &jlm::rvsdg::GraphImport::Create(rvsdg, vt, "");

  auto gammaNode = GammaNode::create(predicate, 2);
  auto gammaInput0 = gammaNode->AddEntryVar(v0);
  auto gammaInput1 = gammaNode->AddEntryVar(v1);
  auto gammaInput2 = gammaNode->AddEntryVar(v2);
  auto gammaInput3 = gammaNode->AddEntryVar(v3);

  auto gammaOutput0 = gammaNode->AddExitVar(gammaInput0.branchArgument);
  gammaNode->AddExitVar(gammaInput1.branchArgument);
  auto gammaOutput2 = gammaNode->AddExitVar(gammaInput2.branchArgument);
  gammaNode->AddExitVar(gammaInput3.branchArgument);

  GraphExport::Create(*gammaOutput0.output, "");
  GraphExport::Create(*gammaOutput2.output, "");

  // Act
  gammaNode->PruneExitVars();

  // Assert
  EXPECT_EQ(gammaNode->noutputs(), 2u);
  EXPECT_EQ(gammaNode->subregion(0)->nresults(), 2u);
  EXPECT_EQ(gammaNode->subregion(1)->nresults(), 2u);

  EXPECT_EQ(gammaOutput0.output->index(), 0u);
  EXPECT_EQ(gammaNode->GetExitVars()[0].output, gammaOutput0.output);

  EXPECT_EQ(gammaOutput2.output->index(), 1u);
  EXPECT_EQ(gammaNode->GetExitVars()[1].output, gammaOutput2.output);
}

TEST(GammaTests, TestIsInvariant)
{
  using namespace jlm::rvsdg;

  // Arrange
  Graph rvsdg;
  auto vt = TestType::createValueType();
  ControlType ct(2);

  auto predicate = &jlm::rvsdg::GraphImport::Create(rvsdg, ControlType::Create(2), "");
  auto v0 = &jlm::rvsdg::GraphImport::Create(rvsdg, vt, "");
  auto v1 = &jlm::rvsdg::GraphImport::Create(rvsdg, vt, "");

  auto gammaNode = GammaNode::create(predicate, 2);
  auto gammaInput0 = gammaNode->AddEntryVar(v0);
  auto gammaInput1 = gammaNode->AddEntryVar(v1);
  auto gammaInput2 = gammaNode->AddEntryVar(v1);

  auto gammaOutput0 = gammaNode->AddExitVar(gammaInput0.branchArgument);
  auto gammaOutput1 =
      gammaNode->AddExitVar({ gammaInput1.branchArgument[0], gammaInput2.branchArgument[1] });
  auto gammaOutput2 =
      gammaNode->AddExitVar({ gammaInput0.branchArgument[0], gammaInput2.branchArgument[1] });

  // Act & Assert
  std::optional<jlm::rvsdg::Output *> invariantOrigin;
  invariantOrigin = jlm::rvsdg::GetGammaInvariantOrigin(*gammaNode, gammaOutput0);
  EXPECT_NE(invariantOrigin, nullptr);
  EXPECT_EQ(*invariantOrigin, v0);

  invariantOrigin = jlm::rvsdg::GetGammaInvariantOrigin(*gammaNode, gammaOutput1);
  EXPECT_NE(invariantOrigin, nullptr);
  EXPECT_EQ(*invariantOrigin, v1);

  invariantOrigin = jlm::rvsdg::GetGammaInvariantOrigin(*gammaNode, gammaOutput2);
  EXPECT_EQ(invariantOrigin, std::nullopt);
}
