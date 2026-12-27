/*
 * Copyright 2020 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/ControlFlowGraph.hpp>
#include <jlm/llvm/ir/InterProceduralGraphModule.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/ThreeAddressCodeBuilder.hpp>
#include <jlm/rvsdg/TestOperations.hpp>
#include <jlm/rvsdg/TestType.hpp>

TEST(ControLFlowGraphTests, test_remove_node)
{
  using namespace jlm::llvm;

  // Arrange
  InterProceduralGraphModule im(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(im);

  auto bb0 = BasicBlock::create(cfg);
  bb0->add_outedge(bb0);
  bb0->add_outedge(cfg.exit());

  std::cout << ControlFlowGraph::ToAscii(cfg) << std::flush;

  // Act
  cfg.remove_node(bb0);

  // Assert
  EXPECT_EQ(cfg.nnodes(), 0u);
}

TEST(ControlFlowGraphTests, testMergeLinearBasicBlocks)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto vt = jlm::rvsdg::TestType::createValueType();
  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);
  auto bb3 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb1);
  bb1->add_outedge(bb2);
  bb2->add_outedge(bb3);
  bb3->add_outedge(cfg.exit());

  auto arg = cfg.entry()->append_argument(Argument::create("arg", vt));
  bb1->append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { arg }));
  bb2->append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { arg }));
  bb3->append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { arg }));

  auto bb3_last = static_cast<const BasicBlock *>(bb3)->tacs().last();

  // Act
  mergeLinearBasicBlocks(cfg);

  // Assert
  EXPECT_EQ(cfg.nnodes(), 1u);
  auto node = cfg.entry()->OutEdge(0)->sink();

  EXPECT_TRUE(is<BasicBlock>(node));
  auto & tacs = static_cast<const BasicBlock *>(node)->tacs();
  EXPECT_EQ(tacs.ntacs(), 3u);
  EXPECT_EQ(tacs.last(), bb3_last);
}

TEST(ControLFlowGraphTests, testRemoveEmptyBasicBlocks)
{
  using namespace jlm::llvm;

  // Arrange
  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto bb0 = BasicBlock::create(cfg);
  auto bb1 = BasicBlock::create(cfg);

  auto op = std::make_unique<jlm::rvsdg::ControlConstantOperation>(
      jlm::rvsdg::ControlValueRepresentation(1, 2));
  bb0->append_last(ThreeAddressCode::create(std::move(op), {}));
  bb0->append_last(ThreeAddressCodeBuilder::createBranch(2, bb0->last()->result(0)));

  cfg.exit()->divert_inedges(bb0);
  bb0->add_outedge(bb1);
  bb0->add_outedge(cfg.exit());
  bb1->add_outedge(bb1);

  std::cout << ControlFlowGraph::ToAscii(cfg) << std::flush;

  // Act
  removeEmptyBasicBlocks(cfg);

  // Assert
  EXPECT_EQ(cfg.nnodes(), 2u);
}

TEST(ControlFlowGraphTests, test_isStructured)
{
  using namespace jlm::llvm;

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(module);
  auto split = BasicBlock::create(cfg);
  auto bb = BasicBlock::create(cfg);
  auto join = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(split);
  split->add_outedge(join);
  split->add_outedge(bb);
  bb->add_outedge(join);
  join->add_outedge(cfg.exit());

  std::cout << ControlFlowGraph::ToAscii(cfg) << std::flush;
  EXPECT_TRUE(isStructured(cfg));
}

TEST(ControlFlowGraphTests, testRemoveUnreachableBasicBlocks)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto vt = jlm::rvsdg::TestType::createValueType();

  // Arrange
  InterProceduralGraphModule im(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(im);
  auto arg = cfg.entry()->append_argument(Argument::create("arg", vt));
  auto bb0 = BasicBlock::create(cfg);
  auto bb1 = BasicBlock::create(cfg);

  bb0->append_last(ThreeAddressCode::create(TestOperation::create({}, { vt }), {}));
  bb1->append_last(ThreeAddressCodeBuilder::createSsaPhi(
      { { bb0->last()->result(0), bb0 }, { arg, cfg.entry() } },
      vt));

  cfg.exit()->divert_inedges(bb1);
  bb0->add_outedge(bb1);
  bb1->add_outedge(cfg.exit());
  cfg.exit()->append_result(bb1->last()->result(0));

  std::cout << ControlFlowGraph::ToAscii(cfg) << std::flush;

  // Act
  removeUnreachableBasicBlocks(cfg);
  std::cout << ControlFlowGraph::ToAscii(cfg) << std::flush;

  // Assert
  EXPECT_EQ(cfg.nnodes(), 1u);
}

TEST(ControlFlowGraphTests, testOrdering)
{
  using namespace jlm::llvm;

  // Arrange
  InterProceduralGraphModule im(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(im);
  auto bb0 = BasicBlock::create(cfg);
  auto bb1 = BasicBlock::create(cfg);
  auto bb2 = BasicBlock::create(cfg);
  auto bb3 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb0);
  bb0->add_outedge(bb1);
  bb0->add_outedge(bb2);
  bb1->add_outedge(bb3);
  bb2->add_outedge(bb3);
  bb3->add_outedge(cfg.exit());

  // check orderings
  std::vector<ControlFlowGraphNode *> po1({ cfg.exit(), bb3, bb2, bb1, bb0, cfg.entry() });
  std::vector<ControlFlowGraphNode *> po2({ cfg.exit(), bb3, bb1, bb2, bb0, cfg.entry() });
  EXPECT_TRUE(computePostOrder(cfg) == po1 || computePostOrder(cfg) == po2);

  std::vector<ControlFlowGraphNode *> rpo1({ cfg.entry(), bb0, bb1, bb2, bb3, cfg.exit() });
  std::vector<ControlFlowGraphNode *> rpo2({ cfg.entry(), bb0, bb2, bb1, bb3, cfg.exit() });
  EXPECT_TRUE(computeReversePostOrder(cfg) == rpo1 || computeReversePostOrder(cfg) == rpo2);
}

TEST(ControlFlowGraphTests, test_divert_inedges)
{
  using namespace jlm::llvm;

  // Arrange
  InterProceduralGraphModule im(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(im);

  auto bb0 = BasicBlock::create(cfg);

  cfg.exit()->divert_inedges(bb0);
  bb0->add_outedge(bb0);
  bb0->add_outedge(cfg.exit());

  std::cout << ControlFlowGraph::ToAscii(cfg) << std::flush;

  /* verify inedge diversion */

  bb0->divert_inedges(bb0);
}

TEST(ControlFlowGraphTests, testIsValid_SingleOperandPhi)
{
  using namespace jlm::llvm;

  auto vt = jlm::rvsdg::TestType::createValueType();

  InterProceduralGraphModule im(jlm::util::FilePath(""), "", "");

  ControlFlowGraph cfg(im);
  auto arg = cfg.entry()->append_argument(Argument::create("arg", vt));

  auto bb0 = BasicBlock::create(cfg);
  bb0->append_first(ThreeAddressCodeBuilder::createSsaPhi({ { arg, cfg.entry() } }, vt));

  cfg.exit()->divert_inedges(bb0);
  bb0->add_outedge(cfg.exit());
  cfg.exit()->append_result(bb0->last()->result(0));

  std::cout << ControlFlowGraph::ToAscii(cfg) << std::flush;

  EXPECT_TRUE(isValid(cfg));
}

TEST(ControlFlowGraphTests, ssaDestruction)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto vt = TestType::createValueType();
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

  bb2->append_last(ThreeAddressCode::create(TestOperation::create({}, { vt }), {}));
  auto v1 = bb2->last()->result(0);

  bb2->append_last(ThreeAddressCode::create(TestOperation::create({}, { vt }), {}));
  auto v3 = bb2->last()->result(0);

  bb3->append_last(ThreeAddressCode::create(TestOperation::create({}, { vt }), {}));
  auto v2 = bb3->last()->result(0);

  bb3->append_last(ThreeAddressCode::create(TestOperation::create({}, { vt }), {}));
  auto v4 = bb3->last()->result(0);

  bb4->append_last(ThreeAddressCodeBuilder::createSsaPhi({ { v1, bb2 }, { v2, bb3 } }, vt));
  bb4->append_last(ThreeAddressCodeBuilder::createSsaPhi({ { v3, bb2 }, { v4, bb3 } }, vt));

  std::cout << ControlFlowGraph::ToAscii(cfg) << std::flush;

  // Act
  destructSSAForm(cfg);
  std::cout << ControlFlowGraph::ToAscii(cfg) << std::flush;

  // Assert
  EXPECT_EQ(cfg.nnodes(), 7u);
  EXPECT_EQ(bb1->ntacs(), 2u);
  EXPECT_TRUE(is<UndefValueOperation>(bb1->first()->operation()));
  EXPECT_TRUE(is<UndefValueOperation>(bb1->last()->operation()));

  ASSERT_EQ(bb2->NumOutEdges(), 1u);
  auto bb2_intermediate = bb2->OutEdge(0)->sink();
  ASSERT_TRUE(is<BasicBlock>(bb2_intermediate));
  auto bb2_assignment_block = static_cast<BasicBlock *>(bb2_intermediate);
  EXPECT_EQ(bb2_assignment_block->ntacs(), 2u);
  EXPECT_TRUE(is<AssignmentOperation>(bb2_assignment_block->first()->operation()));
  EXPECT_EQ(bb2_assignment_block->first()->operand(1), v1);
  EXPECT_TRUE(is<AssignmentOperation>(bb2_assignment_block->last()->operation()));
  EXPECT_EQ(bb2_assignment_block->last()->operand(1), v3);

  ASSERT_EQ(bb3->NumOutEdges(), 1u);
  auto bb3_intermediate = bb3->OutEdge(0)->sink();
  ASSERT_TRUE(is<BasicBlock>(bb3_intermediate));
  auto bb3_assignment_block = static_cast<BasicBlock *>(bb3_intermediate);
  EXPECT_EQ(bb3_assignment_block->ntacs(), 2u);
  EXPECT_TRUE(is<AssignmentOperation>(bb3_assignment_block->first()->operation()));
  EXPECT_EQ(bb3_assignment_block->first()->operand(1), v2);
  EXPECT_TRUE(is<AssignmentOperation>(bb3_assignment_block->last()->operation()));
  EXPECT_EQ(bb3_assignment_block->last()->operand(1), v4);

  ASSERT_EQ(bb2_assignment_block->NumOutEdges(), 1u);
  EXPECT_EQ(bb2_assignment_block->OutEdge(0)->sink(), bb3_assignment_block->OutEdge(0)->sink());
  auto assignment_block = bb2_assignment_block->OutEdge(0)->sink();
  ASSERT_TRUE(is<BasicBlock>(assignment_block));
  auto * assignment_bb = static_cast<BasicBlock *>(assignment_block);
  EXPECT_EQ(assignment_bb->ntacs(), 2u);
  EXPECT_TRUE(is<AssignmentOperation>(assignment_bb->first()->operation()));
  EXPECT_TRUE(is<AssignmentOperation>(assignment_bb->last()->operation()));

  EXPECT_EQ(bb4->ntacs(), 0u);
  EXPECT_EQ(bb4->NumInEdges(), 1u);
  EXPECT_EQ(assignment_bb->OutEdge(0)->sink(), bb4);

  for (auto & bb : cfg)
  {
    EXPECT_FALSE(bb.HasSsaPhiOperation());
  }
}
