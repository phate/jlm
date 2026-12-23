/*
 * Copyright 2017 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/llvm/opt/CommonNodeElimination.hpp>
#include <jlm/rvsdg/bitstring/type.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/Phi.hpp>
#include <jlm/rvsdg/TestOperations.hpp>
#include <jlm/rvsdg/TestType.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/view.hpp>
#include <jlm/util/Statistics.hpp>

namespace jlm::llvm
{

static util::StatisticsCollector statisticsCollector;

static rvsdg::Output &
createBitIntegerConstant(rvsdg::Region & region, std::size_t numBits, std::int64_t value)
{
  auto & integerConstant = IntegerConstantOperation::createNode(region, numBits, value);
  return *IntegerToBitTypeOperation::createNode(
              *integerConstant.output(0),
              rvsdg::BitType::Create(numBits))
              .output(0);
}

TEST(CommonNodeEliminationTests, test_simple)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto vt = TestType::createValueType();

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto x = &GraphImport::Create(graph, vt, "x");
  auto y = &GraphImport::Create(graph, vt, "y");
  auto z = &GraphImport::Create(graph, vt, "z");

  auto n1 = TestOperation::createNode(&graph.GetRootRegion(), {}, { vt })->output(0);
  auto n2 = TestOperation::createNode(&graph.GetRootRegion(), {}, { vt })->output(0);

  auto u1 = TestOperation::createNode(&graph.GetRootRegion(), { z }, { vt })->output(0);

  auto b1 = TestOperation::createNode(&graph.GetRootRegion(), { x, y }, { vt })->output(0);
  auto b2 = TestOperation::createNode(&graph.GetRootRegion(), { x, y }, { vt })->output(0);
  auto b3 = TestOperation::createNode(&graph.GetRootRegion(), { n1, z }, { vt })->output(0);
  auto b4 = TestOperation::createNode(&graph.GetRootRegion(), { n2, z }, { vt })->output(0);

  GraphExport::Create(*n1, "n1");
  GraphExport::Create(*n2, "n2");
  GraphExport::Create(*u1, "u1");
  GraphExport::Create(*b1, "b1");
  GraphExport::Create(*b2, "b2");
  GraphExport::Create(*b3, "b3");
  GraphExport::Create(*b4, "b4");

  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);
  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Assert
  EXPECT_EQ(graph.GetRootRegion().result(0)->origin(), graph.GetRootRegion().result(1)->origin());
  EXPECT_EQ(graph.GetRootRegion().result(3)->origin(), graph.GetRootRegion().result(4)->origin());
  EXPECT_EQ(graph.GetRootRegion().result(5)->origin(), graph.GetRootRegion().result(6)->origin());
}

TEST(CommonNodeEliminationTests, test_gamma)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto vt = TestType::createValueType();
  auto ct = ControlType::Create(2);

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto c = &GraphImport::Create(graph, ct, "c");
  auto ix = &GraphImport::Create(graph, vt, "x");
  auto iy = &GraphImport::Create(graph, vt, "y");
  auto iz = &GraphImport::Create(graph, vt, "z");

  auto u1 = TestOperation::createNode(&graph.GetRootRegion(), { ix }, { vt })->output(0);
  auto u2 = TestOperation::createNode(&graph.GetRootRegion(), { ix }, { vt })->output(0);

  auto gamma = GammaNode::create(c, 2);

  auto ev1 = gamma->AddEntryVar(u1);
  auto ev2 = gamma->AddEntryVar(u2);
  auto ev3 = gamma->AddEntryVar(iy);
  auto ev4 = gamma->AddEntryVar(iz);
  auto ev5 = gamma->AddEntryVar(iz);

  auto n1 = TestOperation::createNode(gamma->subregion(0), {}, { vt })->output(0);
  auto n2 = TestOperation::createNode(gamma->subregion(0), {}, { vt })->output(0);
  auto n3 = TestOperation::createNode(gamma->subregion(0), {}, { vt })->output(0);

  gamma->AddExitVar({ ev1.branchArgument[0], ev1.branchArgument[1] });
  gamma->AddExitVar({ ev2.branchArgument[0], ev2.branchArgument[1] });
  gamma->AddExitVar({ ev3.branchArgument[0], ev3.branchArgument[1] });
  gamma->AddExitVar({ n1, ev3.branchArgument[1] });
  gamma->AddExitVar({ n2, ev3.branchArgument[1] });
  gamma->AddExitVar({ n3, ev3.branchArgument[1] });
  gamma->AddExitVar({ ev5.branchArgument[0], ev4.branchArgument[1] });

  auto & ex1 = GraphExport::Create(*gamma->output(0), "x1");
  auto & ex2 = GraphExport::Create(*gamma->output(1), "x2");
  auto & ex3 = GraphExport::Create(*gamma->output(2), "x3");

  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);
  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Assert
  // We expect that the gamma node has been pruned
  EXPECT_FALSE(Region::containsNodeType<GammaNode>(graph.GetRootRegion(), false));

  EXPECT_TRUE(graph.GetRootRegion().numNodes() == 1);
  auto & node = *graph.GetRootRegion().Nodes().begin();

  EXPECT_EQ(ex1.origin(), node.output(0));
  EXPECT_EQ(ex2.origin(), node.output(0));
  EXPECT_EQ(ex3.origin(), iy);
}

TEST(CommonNodeEliminationTests, test_gamma_congruent_exit_vars)
{
  using namespace jlm::rvsdg;

  /**
   * Creates an RVSDG graph that looks like
   *   c := GraphImport("c") // ControlType(2)
   *   a := GraphImport("a") // ValueType
   *   b := GraphImport("b") // ValueType
   *   a2, b2, x, y, z := gamma c, a, b
   *     [_, a0 <- a, b0 <- b] {
   *     } [a0 -> a2, b0 -> b2, a0 -> x, a0 -> y, b0 -> z]
   *     [_, a1 <- a, b1 <- b] {
   *     } [a1 -> a2, b1 -> b2, b1 -> x, b1 -> y, a1 -> z]
   *  GraphExport(a2)
   *  GraphExport(b2)
   *  GraphExport(x)
   *  GraphExport(y)
   *  GraphExport(z)
   *
   * and checks the result of running CommonNodeElimination.
   *
   * The exports of a2 and b2 should be redirected directly to the respective imports,
   * while x and y should be merged into a single output.
   * The z graph export should be left alone, as it is unique and non-invariant.
   */

  // Arrange
  auto vt = TestType::createValueType();
  auto ct = ControlType::Create(2);

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto importPredicate = &GraphImport::Create(graph, ct, "c");
  auto importA = &GraphImport::Create(graph, vt, "a");
  auto importB = &GraphImport::Create(graph, vt, "b");

  auto gamma = GammaNode::create(importPredicate, 2);

  auto entryVarA = gamma->AddEntryVar(importA);
  auto entryVarB = gamma->AddEntryVar(importB);

  // Create invariant exit variables that simply copy the inputs
  auto exitVarA = gamma->AddExitVar({ entryVarA.branchArgument[0], entryVarA.branchArgument[1] });
  auto exitVarB = gamma->AddExitVar({ entryVarB.branchArgument[0], entryVarB.branchArgument[1] });

  // Create exit variables that mix between different inputs
  auto exitVarX = gamma->AddExitVar({ entryVarA.branchArgument[0], entryVarB.branchArgument[1] });
  auto exitVarY = gamma->AddExitVar({ entryVarA.branchArgument[0], entryVarB.branchArgument[1] });
  auto exitVarZ = gamma->AddExitVar({ entryVarB.branchArgument[0], entryVarA.branchArgument[1] });

  auto & exportA = GraphExport::Create(*exitVarA.output, "a2");
  auto & exportB = GraphExport::Create(*exitVarB.output, "b2");
  auto & exportX = GraphExport::Create(*exitVarX.output, "x");
  auto & exportY = GraphExport::Create(*exitVarY.output, "y");
  auto & exportZ = GraphExport::Create(*exitVarZ.output, "z");

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);

  // Assert

  // The invariant gamma outputs have been routed around the gamma
  EXPECT_EQ(exportA.origin(), importA);
  EXPECT_EQ(exportB.origin(), importB);

  // "x" and "y" are identical, so they should have a single origin (exit var X)
  EXPECT_EQ(exportX.origin(), exitVarX.output);
  EXPECT_EQ(exportY.origin(), exitVarX.output);
  EXPECT_EQ(exitVarY.output->nusers(), 0u);

  // "z" should remain untouched
  EXPECT_EQ(exportZ.origin(), exitVarZ.output);
}

TEST(CommonNodeEliminationTests, test_theta)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto vt = TestType::createValueType();
  auto ct = ControlType::Create(2);

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto c = &GraphImport::Create(graph, ct, "c");
  auto x = &GraphImport::Create(graph, vt, "x");

  auto theta = ThetaNode::create(&graph.GetRootRegion());
  auto region = theta->subregion();

  auto lv1 = theta->AddLoopVar(c);
  auto lv2 = theta->AddLoopVar(x);
  auto lv3 = theta->AddLoopVar(x);
  auto lv4 = theta->AddLoopVar(x);

  auto u1 = TestOperation::createNode(region, { lv2.pre }, { vt })->output(0);
  auto u2 = TestOperation::createNode(region, { lv3.pre }, { vt })->output(0);
  auto b1 = TestOperation::createNode(region, { lv3.pre, lv4.pre }, { vt })->output(0);

  lv2.post->divert_to(u1);
  lv3.post->divert_to(u2);
  lv4.post->divert_to(b1);

  theta->set_predicate(lv1.pre);

  auto & elv2 = GraphExport::Create(*lv2.output, "lv2");
  auto & elv3 = GraphExport::Create(*lv3.output, "lv3");
  auto & elv4 = GraphExport::Create(*lv4.output, "lv4");

  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);
  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Assert
  EXPECT_EQ(lv2.post->origin(), lv3.post->origin());
  EXPECT_EQ(lv4.post->origin(), lv4.post->origin());
  EXPECT_EQ(elv2.origin(), elv3.origin());
  EXPECT_EQ(elv4.origin(), lv4.output);
}

TEST(CommonNodeEliminationTests, test_theta2)
{
  using namespace jlm::rvsdg;

  auto vt = TestType::createValueType();
  auto ct = ControlType::Create(2);

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto c = &GraphImport::Create(graph, ct, "c");
  auto x = &GraphImport::Create(graph, vt, "x");

  auto theta = ThetaNode::create(&graph.GetRootRegion());
  auto region = theta->subregion();

  auto lv1 = theta->AddLoopVar(c);
  auto lv2 = theta->AddLoopVar(x);
  auto lv3 = theta->AddLoopVar(x);

  auto u1 = TestOperation::createNode(region, { lv2.pre }, { vt })->output(0);
  auto u2 = TestOperation::createNode(region, { lv3.pre }, { vt })->output(0);
  auto b1 = TestOperation::createNode(region, { u2, u2 }, { vt })->output(0);

  lv2.post->divert_to(u1);
  lv3.post->divert_to(b1);

  theta->set_predicate(lv1.pre);

  GraphExport::Create(*lv2.output, "lv2");
  GraphExport::Create(*lv3.output, "lv3");

  //	jlm::rvsdg::view(graph, stdout);

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);
  //	jlm::rvsdg::view(graph, stdout);

  // Assert
  EXPECT_EQ(lv2.post->origin(), u1);
  EXPECT_NE(lv2.pre->nusers(), 0u);
  EXPECT_NE(lv3.pre->nusers(), 0u);
}

TEST(CommonNodeEliminationTests, test_theta3)
{
  using namespace jlm::rvsdg;

  auto vt = TestType::createValueType();
  auto ct = ControlType::Create(2);

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto c = &GraphImport::Create(graph, ct, "c");
  auto x = &GraphImport::Create(graph, vt, "x");

  auto theta1 = ThetaNode::create(&graph.GetRootRegion());
  auto r1 = theta1->subregion();

  auto lv1 = theta1->AddLoopVar(c);
  auto lv2 = theta1->AddLoopVar(x);
  auto lv3 = theta1->AddLoopVar(x);
  auto lv4 = theta1->AddLoopVar(x);

  auto theta2 = ThetaNode::create(r1);
  auto p1 = theta2->AddLoopVar(lv1.pre);
  auto p2 = theta2->AddLoopVar(lv2.pre);
  auto p3 = theta2->AddLoopVar(lv3.pre);
  auto p4 = theta2->AddLoopVar(lv4.pre);
  theta2->set_predicate(p1.pre);

  auto u1 = TestOperation::createNode(r1, { p2.output }, { vt });
  auto b1 = TestOperation::createNode(r1, { p3.output, p3.output }, { vt });
  TestOperation::createNode(r1, { p4.output }, { vt });

  lv2.post->divert_to(u1->output(0));
  lv3.post->divert_to(b1->output(0));
  lv4.post->divert_to(u1->output(0));

  theta1->set_predicate(lv1.pre);

  auto & elv2 = GraphExport::Create(*lv2.output, "lv2");
  auto & elv3 = GraphExport::Create(*lv3.output, "lv3");
  auto & elv4 = GraphExport::Create(*lv4.output, "lv4");

  //	jlm::rvsdg::view(graph, stdout);

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);
  //	jlm::rvsdg::view(graph, stdout);

  // Assert
  EXPECT_EQ(elv2.origin(), lv2.output);
  EXPECT_EQ(elv3.origin(), lv3.output);
  EXPECT_EQ(elv4.origin(), lv2.output);

  EXPECT_EQ(lv1.post->origin(), lv1.pre);
  EXPECT_EQ(lv2.post->origin(), u1->output(0));
  EXPECT_EQ(lv3.post->origin(), b1->output(0));
  EXPECT_EQ(lv4.post->origin(), u1->output(0));

  // theta2 should have been removed
  EXPECT_FALSE(Region::containsNodeType<rvsdg::ThetaNode>(*theta1->subregion(), false));

  EXPECT_EQ(u1->input(0)->origin(), lv2.pre);
  EXPECT_EQ(b1->input(0)->origin(), lv3.pre);
  EXPECT_EQ(b1->input(1)->origin(), lv3.pre);
  EXPECT_EQ(lv4.pre->nusers(), 0u);

  EXPECT_EQ(lv1.input->origin(), c);
  EXPECT_EQ(lv2.input->origin(), x);
  EXPECT_EQ(lv3.input->origin(), x);
  EXPECT_EQ(lv4.input->origin(), x);
}

TEST(CommonNodeEliminationTests, test_theta4)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto vt = TestType::createValueType();
  auto ct = ControlType::Create(2);

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto c = &GraphImport::Create(graph, ct, "c");
  auto x = &GraphImport::Create(graph, vt, "x");
  auto y = &GraphImport::Create(graph, vt, "y");

  auto theta = ThetaNode::create(&graph.GetRootRegion());
  auto region = theta->subregion();

  auto lv1 = theta->AddLoopVar(c);
  auto lv2 = theta->AddLoopVar(x);
  auto lv3 = theta->AddLoopVar(x);
  auto lv4 = theta->AddLoopVar(y);
  auto lv5 = theta->AddLoopVar(y);
  auto lv6 = theta->AddLoopVar(x);
  auto lv7 = theta->AddLoopVar(x);

  auto u1 = TestOperation::createNode(region, { lv2.pre }, { vt });
  auto b1 = TestOperation::createNode(region, { lv3.pre, lv3.pre }, { vt });

  lv2.post->divert_to(lv4.pre);
  lv3.post->divert_to(lv5.pre);
  lv4.post->divert_to(u1->output(0));
  lv5.post->divert_to(b1->output(0));

  theta->set_predicate(lv1.pre);

  auto & ex1 = GraphExport::Create(*theta->output(1), "lv2");
  auto & ex2 = GraphExport::Create(*theta->output(2), "lv3");
  GraphExport::Create(*theta->output(3), "lv4");
  GraphExport::Create(*theta->output(4), "lv5");

  //	jlm::rvsdg::view(graph, stdout);

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);
  //	jlm::rvsdg::view(graph, stdout);

  // Assert
  EXPECT_NE(ex1.origin(), ex2.origin());
  EXPECT_NE(lv2.pre->nusers(), 0u);
  EXPECT_NE(lv3.pre->nusers(), 0u);
  EXPECT_EQ(lv6.post->origin(), lv7.post->origin());
}

TEST(CommonNodeEliminationTests, test_theta5)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto vt = TestType::createValueType();
  auto ct = ControlType::Create(2);

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto c = &GraphImport::Create(graph, ct, "c");
  auto x = &GraphImport::Create(graph, vt, "x");
  auto y = &GraphImport::Create(graph, vt, "y");

  auto theta = ThetaNode::create(&graph.GetRootRegion());
  auto lv0 = theta->AddLoopVar(c);
  auto lv1 = theta->AddLoopVar(x);
  auto lv2 = theta->AddLoopVar(x);
  auto lv3 = theta->AddLoopVar(y);
  auto lv4 = theta->AddLoopVar(y);

  lv1.post->divert_to(lv3.pre);
  lv2.post->divert_to(lv4.pre);

  theta->set_predicate(lv0.pre);

  auto & ex1 = GraphExport::Create(*theta->output(1), "lv1");
  auto & ex2 = GraphExport::Create(*theta->output(2), "lv2");
  auto & ex3 = GraphExport::Create(*theta->output(3), "lv3");
  auto & ex4 = GraphExport::Create(*theta->output(4), "lv4");

  //	jlm::rvsdg::view(graph, stdout);

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);
  //	jlm::rvsdg::view(graph, stdout);

  // Arrange
  // We expect the theta node to be pruned
  EXPECT_FALSE(Region::containsNodeType<rvsdg::ThetaNode>(graph.GetRootRegion(), true));

  EXPECT_EQ(ex1.origin(), y);
  EXPECT_EQ(ex1.origin(), ex2.origin());
  EXPECT_EQ(ex2.origin(), ex3.origin());
  EXPECT_EQ(ex3.origin(), ex4.origin());
}

TEST(CommonNodeEliminationTests, MultipleThetas)
{
  using namespace jlm::rvsdg;

  // Arrange
  const auto valueType = TestType::createValueType();

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto & i0 = GraphImport::Create(rvsdg, valueType, "i0");

  // Loop 1
  auto thetaNode1 = ThetaNode::create(&rvsdg.GetRootRegion());
  auto loopVariable1 = thetaNode1->AddLoopVar(&i0);
  auto node1 =
      TestOperation::createNode(thetaNode1->subregion(), { loopVariable1.pre }, { valueType });
  loopVariable1.post->divert_to(node1->output(0));

  // Loop 2
  auto thetaNode2 = ThetaNode::create(&rvsdg.GetRootRegion());
  auto predicate = &ControlConstantOperation::create(*thetaNode2->subregion(), 2, 1);
  thetaNode2->set_predicate(predicate);
  auto loopVariable2 = thetaNode2->AddLoopVar(&i0);
  auto node2 =
      TestOperation::createNode(thetaNode1->subregion(), { loopVariable2.pre }, { valueType });
  loopVariable2.post->divert_to(node2->output(0));

  // Loop 3
  auto thetaNode3 = ThetaNode::create(&rvsdg.GetRootRegion());
  auto loopVariable3 = thetaNode3->AddLoopVar(loopVariable1.output);
  auto loopVariable4 = thetaNode3->AddLoopVar(loopVariable2.output);

  auto & x1 = GraphExport::Create(*loopVariable3.output, "x1");
  auto & x2 = GraphExport::Create(*loopVariable4.output, "x2");

  view(rvsdg, stdout);

  // Act
  CommonNodeElimination commonNodeElimination;
  commonNodeElimination.Run(rvsdgModule, statisticsCollector);

  view(rvsdg, stdout);

  // Assert
  // The origins from x1 and x2 are ultimately from two different loops with different iteration
  // counts. They are NOT congruent.
  EXPECT_NE(x1.origin(), x2.origin());
}

TEST(CommonNodeEliminationTests, MultipleThetasPassthrough)
{
  using namespace jlm::rvsdg;

  // Arrange
  const auto valueType = TestType::createValueType();

  jlm::llvm::LlvmRvsdgModule rvsdgModule(jlm::util::FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto & i0 = GraphImport::Create(rvsdg, valueType, "i0");

  // Loop 1
  auto thetaNode1 = ThetaNode::create(&rvsdg.GetRootRegion());
  auto loopVariable1 = thetaNode1->AddLoopVar(&i0);

  // Loop 2
  auto thetaNode2 = ThetaNode::create(&rvsdg.GetRootRegion());
  auto predicate = &ControlConstantOperation::create(*thetaNode2->subregion(), 2, 1);
  thetaNode2->set_predicate(predicate);
  auto loopVariable2 = thetaNode2->AddLoopVar(&i0);

  // Loop 3
  auto thetaNode3 = ThetaNode::create(&rvsdg.GetRootRegion());
  auto loopVariable3 = thetaNode3->AddLoopVar(loopVariable1.output);
  auto loopVariable4 = thetaNode3->AddLoopVar(loopVariable2.output);

  auto & x1 = GraphExport::Create(*loopVariable3.output, "x1");
  auto & x2 = GraphExport::Create(*loopVariable4.output, "x2");

  view(rvsdg, stdout);

  // Act
  CommonNodeElimination commonNodeElimination;
  commonNodeElimination.Run(rvsdgModule, statisticsCollector);

  view(rvsdg, stdout);

  // Assert
  // The origins from x1 and x2 are ultimately from two different loops with different iteration
  // counts, BUT the values in these loops are only passthrough values. Thus, we would expect them
  // to be congruent.
  EXPECT_EQ(x1.origin(), x2.origin());
}

TEST(CommonNodeEliminationTests, test_lambda)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto vt = TestType::createValueType();
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto ft = FunctionType::Create(
      { vt, vt, ioStateType, memStateType },
      { vt, ioStateType, memStateType });

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto x = &GraphImport::Create(graph, vt, "x");

  auto lambda = LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(ft, "f", Linkage::externalLinkage));

  auto d1 = lambda->AddContextVar(*x).inner;
  auto d2 = lambda->AddContextVar(*x).inner;

  auto b1 = TestOperation::createNode(lambda->subregion(), { d1, d2 }, { vt })->output(0);

  auto output =
      lambda->finalize({ b1,
                         &jlm::llvm::LlvmLambdaOperation::getIOStateArgument(*lambda),
                         &jlm::llvm::LlvmLambdaOperation::getMemoryStateArgument(*lambda) });

  GraphExport::Create(*output, "f");

  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);
  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Assert
  auto bn1 = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::Node>(*b1);
  EXPECT_EQ(bn1->input(0)->origin(), bn1->input(1)->origin());
}

TEST(CommonNodeEliminationTests, test_phi)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto vt = TestType::createValueType();
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto ft = FunctionType::Create(
      { vt, vt, ioStateType, memStateType },
      { vt, ioStateType, memStateType });

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto & x = GraphImport::Create(graph, vt, "x");

  PhiBuilder pb;
  pb.begin(&graph.GetRootRegion());
  auto region = pb.subregion();

  auto d1 = pb.AddContextVar(x);
  auto d2 = pb.AddContextVar(x);

  auto r1 = pb.AddFixVar(ft);
  auto r2 = pb.AddFixVar(ft);

  auto lambda1 =
      LambdaNode::Create(*region, LlvmLambdaOperation::Create(ft, "f", Linkage::externalLinkage));
  auto cv1 = lambda1->AddContextVar(*d1.inner).inner;
  auto f1 =
      lambda1->finalize({ cv1,
                          &jlm::llvm::LlvmLambdaOperation::getIOStateArgument(*lambda1),
                          &jlm::llvm::LlvmLambdaOperation::getMemoryStateArgument(*lambda1) });

  auto lambda2 =
      LambdaNode::Create(*region, LlvmLambdaOperation::Create(ft, "f", Linkage::externalLinkage));
  auto cv2 = lambda2->AddContextVar(*d2.inner).inner;
  auto f2 =
      lambda2->finalize({ cv2,
                          &jlm::llvm::LlvmLambdaOperation::getIOStateArgument(*lambda2),
                          &jlm::llvm::LlvmLambdaOperation::getMemoryStateArgument(*lambda2) });

  r1.result->divert_to(f1);
  r2.result->divert_to(f2);

  auto phi = pb.end();

  GraphExport::Create(*phi->output(0), "f1");
  GraphExport::Create(*phi->output(1), "f2");

  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);
  //	jlm::rvsdg::view(graph.GetRootRegion(), stdout);

  // Assert
  EXPECT_EQ(
      jlm::rvsdg::AssertGetOwnerNode<jlm::rvsdg::LambdaNode>(*f1).input(0)->origin(),
      jlm::rvsdg::AssertGetOwnerNode<jlm::rvsdg::LambdaNode>(*f2).input(0)->origin());
}

TEST(CommonNodeEliminationTests, EmptyTheta)
{
  using namespace jlm::rvsdg;

  // Arrange
  auto valueType = TestType::createValueType();
  auto controlType = ControlType::Create(2);

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto & i0 = GraphImport::Create(rvsdg, controlType, "i0");

  auto thetaNode = ThetaNode::create(&rvsdg.GetRootRegion());
  auto lv1 = thetaNode->AddLoopVar(&i0);

  auto node1 = TestOperation::createNode(thetaNode->subregion(), {}, { valueType });
  auto node2 =
      TestOperation::createNode(thetaNode->subregion(), { node1->output(0) }, { valueType });
  auto node3 =
      TestOperation::createNode(thetaNode->subregion(), { node1->output(0) }, { valueType });
  auto node4 = TestOperation::createNode(
      thetaNode->subregion(),
      { node2->output(0), node3->output(0) },
      { controlType });

  thetaNode->set_predicate(node4->output(0));
  lv1.post->divert_to(node4->output(0));

  GraphExport::Create(*lv1.output, "e0");

  view(rvsdg, stdout);

  // Act
  CommonNodeElimination commonNodeElimination;
  commonNodeElimination.Run(rvsdgModule, statisticsCollector);

  view(rvsdg, stdout);

  // Assert
  // We expect that node2 and node3 are unified in the theta subregion
  EXPECT_EQ(thetaNode->subregion()->numNodes(), 3u);
}

TEST(CommonNodeEliminationTests, GammaInTheta)
{
  /**
   * Creates a graph with a gamma node inside a theta node, that looks like:
   *
   *              10
   *              /\
   *             V  V
   * +--------------------+
   * | CTRL(0)   |   |    |
   * |    V      V   V    |
   * | +-------+-------+  |
   * | |  \    |    /  |  |
   * | |   V   |   V   |  |
   * | +-------+-------+  |
   * |         V          |
   * |       USER1        |
   * |          \         |
   * | CTRL(0)  |   7     |
   * |   V      V   V     |
   * +--------------------+
   *
   * After performing CNE, the USER1 should still take its value from the gamma node,
   * and not be re-routed to one of the loop variables, despite the loop variables appearing
   * congruent in the first iteration.
   */
  using namespace jlm::rvsdg;

  // Arrange
  const auto valueType = TestType::createValueType();

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & rvsdg = rvsdgModule.Rvsdg();

  auto & constant10 = createBitIntegerConstant(rvsdg.GetRootRegion(), 32, 10);

  auto thetaNode = ThetaNode::create(&rvsdg.GetRootRegion());
  auto loopVar1 = thetaNode->AddLoopVar(&constant10);
  auto loopVar2 = thetaNode->AddLoopVar(&constant10);
  auto & thetaRegion = *thetaNode->subregion();

  auto & control0 = ControlConstantOperation::create(thetaRegion, 2, 0);
  auto gammaNode = GammaNode::create(&control0, 2);
  auto entryVar1 = gammaNode->AddEntryVar(loopVar1.pre);
  auto entryVar2 = gammaNode->AddEntryVar(loopVar2.pre);
  auto gammaOutput =
      gammaNode->AddExitVar({ entryVar1.branchArgument[0], entryVar2.branchArgument[1] }).output;

  auto user1 = TestOperation::createNode(&thetaRegion, { gammaOutput }, { BitType::Create(32) });

  auto & constant7 = createBitIntegerConstant(thetaRegion, 32, 7);
  loopVar1.post->divert_to(user1->output(0));
  loopVar2.post->divert_to(&constant7);

  GraphExport::Create(*loopVar1.output, "e0");

  // Act
  CommonNodeElimination commonNodeElimination;
  commonNodeElimination.Run(rvsdgModule, statisticsCollector);

  // Assert
  const auto & user1Origin = *user1->input(0)->origin();
  EXPECT_EQ(TryGetOwnerNode<GammaNode>(user1Origin), gammaNode);
}

TEST(CommonNodeEliminationTests, InvariantThetaInTheta)
{
  /**
   * Creates an RVSDG graph corresponding to the C code:
   *
   * \code{.c}
   * int f() {
   *   int x = 0;
   *   int y = 0;
   *   do {
   *     int z = 5;
   *     do {
   *       // z and y are routed through this inner loop
   *     } while(0);
   *
   *     x += 1;
   *     y += 2;
   *   } while(y < 10);
   *
   *   return y;
   * }
   * \endcode
   *
   *
   * The RVSDG looks like this:
   *
   * zero := IntegerConstant(0)
   * xOut0, yOut0 = theta zero, zero
   *   [xPre0, yPre0] {
   *     five = IntegerConstant(5);
   *     zOut1, yOut1 = theta five, yPre0
   *       [zPre1, yPre1] {
   *         predicate1 = CTRL(0)
   *       } [predicate1, zPre1, yPre1]
   *
   *     one = IntegerConstant(1)
   *     xPlus1 = IntegerAdd xPre0, one
   *
   *     two = IntegerConstant(2)
   *     yPlus2 = IntegerAdd yOut1, two
   *
   *     ten = IntegerConstant(10)
   *     slt = signedLessThan xPlus1, ten
   *     predicate0 = MATCH[1->1, 0] slt
   *   }[predicate0, xPlus1, yPlus2]
   *
   * The test performs common node elimination on the code,
   * which should route value of y around the inner theta,
   * without mixing up x and y in the outer theta.
   */

  // Arrange
  using namespace jlm::rvsdg;

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  auto controlType = ControlType::Create(2);

  auto & zero = createBitIntegerConstant(graph.GetRootRegion(), 32, 0);

  auto & theta0 = *ThetaNode::create(&graph.GetRootRegion());
  auto loopVarX0 = theta0.AddLoopVar(&zero);
  auto loopVarY0 = theta0.AddLoopVar(&zero);

  // Create the inner theta
  auto & five = createBitIntegerConstant(*theta0.subregion(), 32, 5);
  auto & theta1 = *ThetaNode::create(theta0.subregion());
  theta1.AddLoopVar(&five);
  auto loopVarY1 = theta1.AddLoopVar(loopVarY0.pre);
  auto & predicate1 = ControlConstantOperation::create(*theta1.subregion(), 2, 0);
  theta1.set_predicate(&predicate1);

  auto & one = createBitIntegerConstant(*theta0.subregion(), 32, 1);
  auto & plus1Node =
      createIntegerBinaryNodeWithBitBridges<IntegerAddOperation>(32, *loopVarX0.pre, one);
  auto & xPlus1 = *plus1Node.output(0);

  auto & two = createBitIntegerConstant(*theta0.subregion(), 32, 2);
  auto & plus2Node =
      createIntegerBinaryNodeWithBitBridges<IntegerAddOperation>(32, *loopVarY1.output, two);
  auto & yPlus2 = *plus2Node.output(0);

  auto & ten = createBitIntegerConstant(*theta0.subregion(), 32, 10);
  auto & slt = *createIntegerComparisonNodeWithBitInputBridges<IntegerSltOperation>(32, xPlus1, ten)
                    .output(0);
  auto & predicate0 = *MatchOperation::CreateNode(slt, { { 1, 1 } }, 0, 2).output(0);

  theta0.set_predicate(&predicate0);
  loopVarX0.post->divert_to(&xPlus1);
  loopVarY0.post->divert_to(&yPlus2);

  GraphExport::Create(*loopVarX0.output, "x");
  GraphExport::Create(*loopVarY0.output, "y");

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);

  // Assert

  // The inner theta should have been pruned.
  EXPECT_FALSE(Region::containsNodeType<rvsdg::ThetaNode>(*theta0.subregion(), false));

  // The add operations should take the corresponding loop variables as input
  const auto & plus1IntegerNode = *TryGetOwnerNode<SimpleNode>(*plus1Node.input(0)->origin());
  const auto & plus1ConversionNode =
      *TryGetOwnerNode<SimpleNode>(*plus1IntegerNode.input(0)->origin());
  EXPECT_EQ(plus1ConversionNode.input(0)->origin(), loopVarX0.pre);
  const auto & plus2IntegerNode = *TryGetOwnerNode<SimpleNode>(*plus2Node.input(0)->origin());
  const auto & plus2ConversionNode =
      *TryGetOwnerNode<SimpleNode>(*plus2IntegerNode.input(0)->origin());
  EXPECT_EQ(plus2ConversionNode.input(0)->origin(), loopVarY0.pre);
}

TEST(CommonNodeEliminationTests, InvariantLoopOutputs)
{
  /**
   * Creates RVSDG that looks like
   *
   *        undef   0   undef
   *           |    |    |
   *           v    v    v
   * +-theta---------------------+
   * |         v    v    v       |
   * | CTR(0)       |\--------\  |
   * |     v        v         |  |
   * |   +-gamma---+--------+ |  |
   * |   |    v    |    v   | |  |
   * |   |    |    |    |   | |  |
   * |   |    v    |    v   | |  |
   * |   +---------+--------+ |  |
   * |              v         |  |
   * |             /|    /----/  |
   * |          /-/ |    |       |
   * | CTR(0)  /    |    |       |
   * |  v      v    v    v       |
   * +---------------------------+
   *           v    v    v
   *    export(x)   |    export(z)
   *                v
   *            export(y)
   *
   * After running CNE, the exports "x", "y" and "z" should all take their value
   * directly from the constant 0.
   */

  // Arrange
  using namespace jlm::rvsdg;

  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();

  const auto bit32 = BitType::Create(32);

  auto & zero = createBitIntegerConstant(graph.GetRootRegion(), 32, 0);
  auto & undefValue = *UndefValueOperation::Create(graph.GetRootRegion(), bit32);

  auto theta = ThetaNode::create(&graph.GetRootRegion());
  auto region = theta->subregion();

  auto lvX = theta->AddLoopVar(&undefValue);
  auto lvY = theta->AddLoopVar(&zero);
  auto lvZ = theta->AddLoopVar(&undefValue);

  auto & controlGamma = ControlConstantOperation::create(*region, 2, 0);
  auto gamma = GammaNode::create(&controlGamma, 2);

  auto entryY = gamma->AddEntryVar(lvY.pre);
  auto & exitY = *gamma->AddExitVar({ entryY.branchArgument[0], entryY.branchArgument[1] }).output;

  lvX.post->divert_to(&exitY);
  lvY.post->divert_to(&exitY);
  lvZ.post->divert_to(lvY.pre);

  auto & exportX = GraphExport::Create(*lvX.output, "x");
  auto & exportY = GraphExport::Create(*lvY.output, "y");
  auto & exportZ = GraphExport::Create(*lvZ.output, "z");

  // Act
  CommonNodeElimination cne;
  cne.Run(rvsdgModule, statisticsCollector);

  // Assert
  EXPECT_EQ(exportX.origin(), &zero);
  EXPECT_EQ(exportY.origin(), &zero);
  EXPECT_EQ(exportZ.origin(), &zero);
}

}
