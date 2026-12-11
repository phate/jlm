/*
 * Copyright 2015 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/frontend/ControlFlowRestructuring.hpp>
#include <jlm/llvm/ir/BasicBlock.hpp>
#include <jlm/llvm/ir/InterProceduralGraphModule.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/rvsdg/control.hpp>

TEST(ControlFlowRestructuringTests, AcyclicStructured)
{
  using namespace jlm::llvm;

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);
  auto bb3 = BasicBlock::create(cfg);
  auto bb4 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(bb2);
  bb1->add_outedge(bb3);
  bb2->add_outedge(bb4);
  bb3->add_outedge(bb4);
  bb4->add_outedge(cfg.exit());

  //	jlm::view_ascii(cfg, stdout);

  size_t nnodes = cfg.nnodes();
  RestructureBranches(cfg);

  //	jlm::view_ascii(cfg, stdout);

  EXPECT_EQ(nnodes, cfg.nnodes());
}

TEST(ControlFlowRestructuringTests, AcyclicUnstructured)
{
  using namespace jlm::llvm;

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);
  auto bb3 = BasicBlock::create(cfg);
  auto bb4 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(bb2);
  bb1->add_outedge(bb3);
  bb2->add_outedge(bb3);
  bb2->add_outedge(bb4);
  bb3->add_outedge(bb4);
  bb4->add_outedge(cfg.exit());

  //	jlm::view_ascii(cfg, stdout);

  RestructureBranches(cfg);

  //	jlm::view_ascii(cfg, stdout);

  EXPECT_TRUE(isProperlyStructured(cfg));
}

TEST(ControlFlowRestructuringTests, NestedDoWhileLoop)
{
  using namespace jlm::llvm;

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);
  auto bb3 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(bb2);

  bb2->add_outedge(bb3);
  bb2->add_outedge(bb2);

  bb3->add_outedge(cfg.exit());
  bb3->add_outedge(bb1);

  //	jlm::view_ascii(cfg, stdout);

  const size_t numNodesBeforeRestructuring = cfg.nnodes();
  RestructureControlFlow(cfg);

  //	jlm::view_ascii(cfg, stdout);

  EXPECT_EQ(cfg.nnodes(), numNodesBeforeRestructuring);
  EXPECT_EQ(bb2->OutEdge(0)->sink(), bb3);
  EXPECT_EQ(bb2->OutEdge(1)->sink(), bb2);
  EXPECT_EQ(bb3->OutEdge(0)->sink(), cfg.exit());
  EXPECT_EQ(bb3->OutEdge(1)->sink(), bb1);
}

TEST(ControlFlowRestructuringTests, DoWhileLoopWithWrongRepetitionEdge)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb1 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(bb1);
  bb1->add_outedge(cfg.exit());

  auto c1Operation = std::make_unique<IntegerConstantOperation>(IntegerValueRepresentation(1, 1));
  auto c1Tac = bb1->append_last(ThreeAddressCode::create(std::move(c1Operation), {}));
  auto integerTac = bb1->append_last(
      BitToIntegerTypeOperation::createTac(c1Tac->result(0), IntegerType::create(1)));
  auto matchOperation = std::make_unique<jlm::llvm::MatchOperation>(
      IntegerType::create(1),
      std::unordered_map<uint64_t, uint64_t>{ { 1, 1 } },
      0,
      2);
  bb1->append_last(ThreeAddressCode::create(std::move(matchOperation), { integerTac->result(0) }));
  bb1->append_last(BranchOperation::createTac(2, bb1->tacs().last()->result(0)));

  // Act
  const size_t numNodesBeforeRestructuring = cfg.nnodes();
  RestructureControlFlow(cfg);

  // Assert
  EXPECT_EQ(numNodesBeforeRestructuring, cfg.nnodes());
  EXPECT_EQ(bb1->OutEdge(0)->sink(), cfg.exit());
  EXPECT_EQ(bb1->OutEdge(1)->sink(), bb1);

  auto matchTac = *std::next(bb1->tacs().rbegin(), 1);
  auto newMatchOperation =
      jlm::util::assertedCast<const jlm::llvm::MatchOperation>(&matchTac->operation());
  EXPECT_EQ(newMatchOperation->nalternatives(), 2u);
  EXPECT_EQ(newMatchOperation->default_alternative(), 1u);
  EXPECT_EQ(newMatchOperation->begin()->first, 1u);
  EXPECT_EQ(newMatchOperation->begin()->second, 0u);
}

TEST(ControlFlowRestructuringTests, WhileLoop)
{
  using namespace jlm::llvm;

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(cfg.exit());
  bb1->add_outedge(bb2);
  bb2->add_outedge(bb1);

  //	jlm::view_ascii(cfg, stdout);

  RestructureControlFlow(cfg);

  /* FIXME: Nodes are not printed in the right order */
  //	jlm::view_ascii(cfg, stdout);

  EXPECT_TRUE(isProperlyStructured(cfg));
}

TEST(ControlFlowRestructuringTests, IrreducibleCfg)
{
  using namespace jlm::llvm;

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);
  auto bb3 = BasicBlock::create(cfg);
  auto bb4 = BasicBlock::create(cfg);
  auto bb5 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(bb2);
  bb1->add_outedge(bb3);
  bb2->add_outedge(bb4);
  bb2->add_outedge(bb3);
  bb3->add_outedge(bb2);
  bb3->add_outedge(bb5);
  bb4->add_outedge(cfg.exit());
  bb5->add_outedge(cfg.exit());

  //	jlm::view_ascii(cfg, stdout);

  RestructureControlFlow(cfg);

  //	jlm::view_ascii(cfg, stdout);
  EXPECT_TRUE(isProperlyStructured(cfg));
}

TEST(ControlFlowRestructuringTests, AcyclicUnstructuredInDoWhileLoop)
{
  using namespace jlm::llvm;

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);
  auto bb3 = BasicBlock::create(cfg);
  auto bb4 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(bb3);
  bb1->add_outedge(bb2);
  bb2->add_outedge(bb3);
  bb2->add_outedge(bb4);
  bb3->add_outedge(bb4);
  bb4->add_outedge(cfg.exit());
  bb4->add_outedge(bb1);

  //	jlm::view_ascii(cfg, stdout);

  RestructureControlFlow(cfg);

  //	jlm::view_ascii(cfg, stdout);
  EXPECT_TRUE(isProperlyStructured(cfg));
}

TEST(ControlFlowRestructuringTests, LorBeforeDoWhileLoop)
{
  using namespace jlm::llvm;

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);
  auto bb3 = BasicBlock::create(cfg);
  auto bb4 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(bb2);
  bb1->add_outedge(bb3);
  bb2->add_outedge(bb4);
  bb2->add_outedge(bb3);
  bb3->add_outedge(bb4);
  bb4->add_outedge(cfg.exit());
  bb4->add_outedge(bb4);

  //	jlm::view_ascii(cfg, stdout);

  RestructureControlFlow(cfg);

  //	jlm::view_ascii(cfg, stdout);
  EXPECT_TRUE(isProperlyStructured(cfg));
}

TEST(ControlFlowRestructuringTests, StaticEndlessLoop)
{
  using namespace jlm::llvm;

  InterProceduralGraphModule im(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(im);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(bb2);
  bb1->add_outedge(bb1);
  bb1->add_outedge(cfg.exit());
  bb2->add_outedge(bb2);

  //	jlm::print_dot(cfg, stdout);

  RestructureControlFlow(cfg);

  //	jlm::print_dot(cfg, stdout);
  EXPECT_TRUE(isProperlyStructured(cfg));
}
