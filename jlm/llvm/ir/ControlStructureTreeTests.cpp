/*
 * Copyright 2017 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/ControlStructureTree.hpp>
#include <jlm/llvm/ir/InterProceduralGraphModule.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/ThreeAddressCodeBuilder.hpp>
#include <jlm/rvsdg/TestOperations.hpp>
#include <jlm/rvsdg/TestType.hpp>

static bool
is_entry(const jlm::llvm::AggregationNode * node)
{
  return jlm::llvm::is<jlm::llvm::EntryAggregationNode>(node) && node->nchildren() == 0;
}

static bool
is_exit(const jlm::llvm::AggregationNode * node)
{
  return jlm::llvm::is<jlm::llvm::ExitAggregationNode>(node) && node->nchildren() == 0;
}

static bool
is_block(const jlm::llvm::AggregationNode * node)
{
  return jlm::llvm::is<jlm::llvm::BasicBlockAggregationNode>(node) && node->nchildren() == 0;
}

static bool
is_linear(const jlm::llvm::AggregationNode * node, size_t nchildren)
{
  if (!jlm::llvm::is<jlm::llvm::LinearAggregationNode>(node))
    return false;

  if (node->nchildren() != nchildren)
    return false;

  for (auto & child : *node)
  {
    if (child.parent() != node)
      return false;
  }

  return true;
}

static bool
is_loop(const jlm::llvm::AggregationNode * node)
{
  return jlm::llvm::is<jlm::llvm::LoopAggregationNode>(node) && node->nchildren() == 1
      && node->child(0)->parent() == node;
}

static bool
is_branch(const jlm::llvm::AggregationNode * node, size_t nchildren)
{
  if (!jlm::llvm::is<jlm::llvm::BranchAggregationNode>(node))
    return false;

  if (node->nchildren() != nchildren)
    return false;

  for (auto & child : *node)
  {
    if (child.parent() != node)
      return false;
  }

  return true;
}

TEST(ControlStructureTreeTests, test_linear_reduction)
{
  using namespace jlm::llvm;

  auto setup_cfg = [](jlm::llvm::InterProceduralGraphModule & module)
  {
    auto cfg = ControlFlowGraph::create(module);

    auto bb = jlm::llvm::BasicBlock::create(*cfg);
    cfg->exit()->divert_inedges(bb);
    bb->add_outedge(cfg->exit());

    return cfg;
  };

  auto verify_aggtree = [](const jlm::llvm::AggregationNode & root)
  {
    EXPECT_TRUE(is_linear(&root, 3));
    {
      EXPECT_TRUE(is_entry(root.child(0)));
      EXPECT_TRUE(is_block(root.child(1)));
      EXPECT_TRUE(is_exit(root.child(2)));
    }
  };

  jlm::llvm::InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto cfg = setup_cfg(module);

  auto root = jlm::llvm::aggregate(*cfg);
  AggregationNode::normalize(*root);
  std::cout << AggregationNode::toAscii(*root);

  verify_aggtree(*root);
}

TEST(ControlStructureTreeTests, test_loop_reduction)
{
  using namespace jlm::llvm;

  auto setup_cfg = [](jlm::llvm::InterProceduralGraphModule & module)
  {
    auto cfg = ControlFlowGraph::create(module);

    auto bb1 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb2 = jlm::llvm::BasicBlock::create(*cfg);

    cfg->exit()->divert_inedges(bb1);
    bb1->add_outedge(bb2);
    bb2->add_outedge(cfg->exit());
    bb2->add_outedge(bb1);

    return cfg;
  };

  auto verify_aggtree = [](const jlm::llvm::AggregationNode & root)
  {
    EXPECT_TRUE(is_linear(&root, 3));
    {
      EXPECT_TRUE(is_entry(root.child(0)));

      auto loop = root.child(1);
      EXPECT_TRUE(is_loop(loop));
      {
        auto linear = loop->child(0);
        EXPECT_TRUE(is_linear(linear, 2));
        {
          EXPECT_TRUE(is_block(linear->child(0)));
          EXPECT_TRUE(is_block(linear->child(1)));
        }
      }

      EXPECT_TRUE(is_exit(root.child(2)));
    }
  };

  jlm::llvm::InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto cfg = setup_cfg(module);

  auto root = jlm::llvm::aggregate(*cfg);
  AggregationNode::normalize(*root);
  std::cout << AggregationNode::toAscii(*root);

  verify_aggtree(*root);
}

TEST(ControlStructureTreeTests, test_branch_reduction)
{
  using namespace jlm::llvm;

  auto setup_cfg = [](jlm::llvm::InterProceduralGraphModule & module)
  {
    auto cfg = ControlFlowGraph::create(module);

    auto split = jlm::llvm::BasicBlock::create(*cfg);
    auto bb1 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb2 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb3 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb4 = jlm::llvm::BasicBlock::create(*cfg);
    auto join = jlm::llvm::BasicBlock::create(*cfg);

    cfg->exit()->divert_inedges(split);
    split->add_outedge(bb1);
    split->add_outedge(bb3);
    bb1->add_outedge(bb2);
    bb2->add_outedge(join);
    bb3->add_outedge(bb4);
    bb4->add_outedge(join);
    join->add_outedge(cfg->exit());

    return cfg;
  };

  auto verify_aggtree = [](const jlm::llvm::AggregationNode & root)
  {
    EXPECT_TRUE(is_linear(&root, 5));
    {
      EXPECT_TRUE(is_entry(root.child(0)));
      EXPECT_TRUE(is_block(root.child(1)));

      auto branch = root.child(2);
      EXPECT_TRUE(is_branch(branch, 2));
      {
        auto linear = branch->child(0);
        EXPECT_TRUE(is_linear(linear, 2));
        {
          EXPECT_TRUE(is_block(linear->child(0)));
          EXPECT_TRUE(is_block(linear->child(1)));
        }

        linear = branch->child(1);
        EXPECT_TRUE(is_linear(linear, 2));
        {
          EXPECT_TRUE(is_block(linear->child(0)));
          EXPECT_TRUE(is_block(linear->child(1)));
        }
      }

      EXPECT_TRUE(is_block(root.child(3)));
      EXPECT_TRUE(is_exit(root.child(4)));
    }
  };

  jlm::llvm::InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto cfg = setup_cfg(module);

  auto root = jlm::llvm::aggregate(*cfg);
  AggregationNode::normalize(*root);
  std::cout << AggregationNode::toAscii(*root);

  verify_aggtree(*root);
}

TEST(ControlStructureTreeTests, test_branch_loop_reduction)
{
  using namespace jlm::llvm;

  auto setup_cfg = [](jlm::llvm::InterProceduralGraphModule & module)
  {
    auto cfg = ControlFlowGraph::create(module);
    auto split = jlm::llvm::BasicBlock::create(*cfg);
    auto bb1 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb2 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb3 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb4 = jlm::llvm::BasicBlock::create(*cfg);
    auto join = jlm::llvm::BasicBlock::create(*cfg);

    cfg->exit()->divert_inedges(split);
    split->add_outedge(bb1);
    split->add_outedge(bb3);
    bb1->add_outedge(bb2);
    bb2->add_outedge(join);
    bb2->add_outedge(bb1);
    bb3->add_outedge(bb4);
    bb4->add_outedge(join);
    bb4->add_outedge(bb3);
    join->add_outedge(cfg->exit());

    return cfg;
  };

  auto verify_aggtree = [](const jlm::llvm::AggregationNode & root)
  {
    EXPECT_TRUE(is_linear(&root, 5));
    {
      EXPECT_TRUE(is_entry(root.child(0)));
      EXPECT_TRUE(is_block(root.child(1)));

      auto branch = root.child(2);
      EXPECT_TRUE(is_branch(branch, 2));
      {
        auto loop = branch->child(0);
        EXPECT_TRUE(is_loop(loop));
        {
          auto linear = loop->child(0);
          EXPECT_TRUE(is_linear(linear, 2));
          {
            EXPECT_TRUE(is_block(linear->child(0)));
            EXPECT_TRUE(is_block(linear->child(1)));
          }
        }

        loop = branch->child(1);
        EXPECT_TRUE(is_loop(loop));
        {
          auto linear = loop->child(0);
          EXPECT_TRUE(is_linear(linear, 2));
          {
            EXPECT_TRUE(is_block(linear->child(0)));
            EXPECT_TRUE(is_block(linear->child(1)));
          }
        }
      }

      EXPECT_TRUE(is_block(root.child(3)));
      EXPECT_TRUE(is_exit(root.child(4)));
    }
  };

  jlm::llvm::InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto cfg = setup_cfg(module);

  auto root = jlm::llvm::aggregate(*cfg);
  AggregationNode::normalize(*root);
  std::cout << AggregationNode::toAscii(*root);

  verify_aggtree(*root);
}

TEST(ControlStructureTreeTests, test_loop_branch_reduction)
{
  using namespace jlm::llvm;

  auto setup_cfg = [](jlm::llvm::InterProceduralGraphModule & module)
  {
    auto cfg = ControlFlowGraph::create(module);

    auto split = jlm::llvm::BasicBlock::create(*cfg);
    auto bb1 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb2 = jlm::llvm::BasicBlock::create(*cfg);
    auto join = jlm::llvm::BasicBlock::create(*cfg);
    auto bb3 = jlm::llvm::BasicBlock::create(*cfg);

    cfg->exit()->divert_inedges(split);
    split->add_outedge(bb1);
    split->add_outedge(bb2);
    bb1->add_outedge(join);
    bb2->add_outedge(join);
    join->add_outedge(bb3);
    bb3->add_outedge(cfg->exit());
    bb3->add_outedge(split);

    return cfg;
  };

  auto verify_aggtree = [](const jlm::llvm::AggregationNode & root)
  {
    EXPECT_TRUE(is_linear(&root, 3));
    {
      EXPECT_TRUE(is_entry(root.child(0)));

      auto loop = root.child(1);
      EXPECT_TRUE(is_loop(loop));
      {
        auto linear = loop->child(0);
        EXPECT_TRUE(is_linear(linear, 4));
        {
          EXPECT_TRUE(is_block(linear->child(0)));

          auto branch = linear->child(1);
          EXPECT_TRUE(is_branch(branch, 2));
          {
            EXPECT_TRUE(is_block(branch->child(0)));
            EXPECT_TRUE(is_block(branch->child(1)));
          }

          EXPECT_TRUE(is_block(linear->child(2)));
          EXPECT_TRUE(is_block(linear->child(3)));
        }
      }

      EXPECT_TRUE(is_exit(root.child(2)));
    }
  };

  jlm::llvm::InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto cfg = setup_cfg(module);

  auto root = jlm::llvm::aggregate(*cfg);
  AggregationNode::normalize(*root);
  std::cout << AggregationNode::toAscii(*root);

  verify_aggtree(*root);
}

TEST(ControlStructureTreeTests, test_ifthen_reduction)
{
  using namespace jlm::llvm;

  auto setup_cfg = [](jlm::llvm::InterProceduralGraphModule & module)
  {
    auto cfg = ControlFlowGraph::create(module);

    auto split = jlm::llvm::BasicBlock::create(*cfg);
    auto bb1 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb2 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb3 = jlm::llvm::BasicBlock::create(*cfg);
    auto join = jlm::llvm::BasicBlock::create(*cfg);

    cfg->exit()->divert_inedges(split);
    split->add_outedge(bb3);
    split->add_outedge(bb1);
    bb1->add_outedge(bb2);
    bb2->add_outedge(join);
    bb3->add_outedge(join);
    join->add_outedge(cfg->exit());

    return cfg;
  };

  auto verify_aggtree = [](const jlm::llvm::AggregationNode & root)
  {
    EXPECT_TRUE(is_linear(&root, 5));
    {
      EXPECT_TRUE(is_entry(root.child(0)));
      EXPECT_TRUE(is_block(root.child(1)));

      auto branch = root.child(2);
      EXPECT_TRUE(is_branch(branch, 2));
      {
        EXPECT_TRUE(is_block(branch->child(0)));

        auto linear = branch->child(1);
        EXPECT_TRUE(is_linear(linear, 2));
        {
          EXPECT_TRUE(is_block(linear->child(0)));
          EXPECT_TRUE(is_block(linear->child(1)));
        }
      }

      EXPECT_TRUE(is_block(root.child(3)));
      EXPECT_TRUE(is_exit(root.child(4)));
    }
  };

  jlm::llvm::InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto cfg = setup_cfg(module);

  auto root = jlm::llvm::aggregate(*cfg);
  AggregationNode::normalize(*root);
  std::cout << AggregationNode::toAscii(*root);

  verify_aggtree(*root);
}

TEST(ControlStructureTreeTests, test_branch_and_loop)
{
  using namespace jlm::llvm;

  auto setup_cfg = [](jlm::llvm::InterProceduralGraphModule & module)
  {
    auto cfg = ControlFlowGraph::create(module);

    auto split = jlm::llvm::BasicBlock::create(*cfg);
    auto bb1 = jlm::llvm::BasicBlock::create(*cfg);
    auto bb2 = jlm::llvm::BasicBlock::create(*cfg);
    auto loop = jlm::llvm::BasicBlock::create(*cfg);

    cfg->exit()->divert_inedges(split);
    split->add_outedge(bb1);
    split->add_outedge(bb2);
    bb1->add_outedge(loop);
    bb2->add_outedge(loop);
    loop->add_outedge(cfg->exit());
    loop->add_outedge(loop);

    return cfg;
  };

  auto verify_aggtree = [](const jlm::llvm::AggregationNode & root)
  {
    EXPECT_TRUE(is_linear(&root, 5));
    {
      EXPECT_TRUE(is_entry(root.child(0)));
      EXPECT_TRUE(is_block(root.child(1)));

      auto branch = root.child(2);
      EXPECT_TRUE(is_branch(branch, 2));
      {
        EXPECT_TRUE(is_block(branch->child(0)));
        EXPECT_TRUE(is_block(branch->child(1)));
      }

      auto loop = root.child(3);
      EXPECT_TRUE(is_loop(loop));
      {
        EXPECT_TRUE(is_block(loop->child(0)));
      }

      EXPECT_TRUE(is_exit(root.child(4)));
    }
  };

  jlm::llvm::InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto cfg = setup_cfg(module);

  auto root = jlm::llvm::aggregate(*cfg);
  AggregationNode::normalize(*root);
  std::cout << AggregationNode::toAscii(*root);

  verify_aggtree(*root);
}

TEST(ControlStructureTreeTests, TestBasicBlockAnnotation)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto SetupAggregationTree = [](InterProceduralGraphModule & module)
  {
    auto vt = jlm::rvsdg::TestType::createValueType();

    auto v0 = module.create_variable(vt, "v0");

    ThreeAddressCodeList bb;
    bb.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { v0 }));
    auto v1 = bb.last()->result(0);

    bb.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { v1 }));
    auto v2 = bb.last()->result(0);

    auto root = BasicBlockAggregationNode::create(std::move(bb));

    return std::make_tuple(std::move(root), v0, v1, v2);
  };

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto [aggregationTreeRoot, v0, v1, v2] = SetupAggregationTree(module);

  // Act
  auto demandMap = Annotate(*aggregationTreeRoot);
  std::cout << AggregationNode::toAscii(*aggregationTreeRoot, *demandMap);

  // Assert
  EXPECT_EQ(
      demandMap->Lookup<BasicBlockAnnotationSet>(*aggregationTreeRoot),
      BasicBlockAnnotationSet({ v0 }, { v1, v2 }, { v1, v2 }));
}

TEST(ControlStructureTreeTests, TestLinearSubgraphAnnotation)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto SetupAggregationTree = [](InterProceduralGraphModule &, jlm::llvm::Argument & argument)
  {
    /*
     * Setup simple linear CFG: Entry -> B1 -> B2 -> Exit
     */
    auto vt = jlm::rvsdg::TestType::createValueType();

    ThreeAddressCodeList bb1, bb2;
    bb1.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { &argument }));
    auto v1 = bb1.last()->result(0);

    bb2.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { v1 }));
    auto v2 = bb2.last()->result(0);

    auto entryNode = EntryAggregationNode::create({ &argument });
    auto basicBlockNode1 = BasicBlockAggregationNode::create(std::move(bb1));
    auto basicBlockNode2 = BasicBlockAggregationNode::create(std::move(bb2));
    auto exitNode = ExitAggregationNode::create({ v2 });

    auto linearNode1 =
        LinearAggregationNode::create(std::move(entryNode), std::move(basicBlockNode1));
    auto linearNode2 =
        LinearAggregationNode::create(std::move(basicBlockNode2), std::move(exitNode));

    auto root = LinearAggregationNode::create(std::move(linearNode1), std::move(linearNode2));

    return std::make_tuple(std::move(root), v1, v2);
  };

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  jlm::llvm::Argument argument("argument", jlm::rvsdg::TestType::createValueType());
  auto [aggregationTreeRoot, v1, v2] = SetupAggregationTree(module, argument);

  // Act
  auto demandMap = Annotate(*aggregationTreeRoot);
  std::cout << AggregationNode::toAscii(*aggregationTreeRoot, *demandMap);

  // Assert
  EXPECT_EQ(
      demandMap->Lookup<LinearAnnotationSet>(*aggregationTreeRoot),
      LinearAnnotationSet({}, { v1, &argument, v2 }, { v1, &argument, v2 }));
  {
    auto linearNode1 = aggregationTreeRoot->child(0);
    EXPECT_EQ(
        demandMap->Lookup<LinearAnnotationSet>(*linearNode1),
        LinearAnnotationSet({}, { v1, &argument }, { v1, &argument }));
    {
      auto entryNode = linearNode1->child(0);
      EXPECT_EQ(
          demandMap->Lookup<EntryAnnotationSet>(*entryNode),
          EntryAnnotationSet({}, { &argument }, { &argument }, {}));

      auto basicBlockNode1 = linearNode1->child(1);
      EXPECT_EQ(
          demandMap->Lookup<BasicBlockAnnotationSet>(*basicBlockNode1),
          BasicBlockAnnotationSet({ &argument }, { v1 }, { v1 }));
    }

    auto linearNode2 = aggregationTreeRoot->child(1);
    EXPECT_EQ(
        demandMap->Lookup<LinearAnnotationSet>(*linearNode2),
        LinearAnnotationSet({ v1 }, { v2 }, { v2 }));
    {
      auto basicBlockNode2 = linearNode2->child(0);
      EXPECT_EQ(
          demandMap->Lookup<BasicBlockAnnotationSet>(*basicBlockNode2),
          BasicBlockAnnotationSet({ v1 }, { v2 }, { v2 }));

      auto exitNode = linearNode2->child(1);
      EXPECT_EQ(demandMap->Lookup<ExitAnnotationSet>(*exitNode), ExitAnnotationSet({ v2 }, {}, {}));
    }
  }
}

TEST(ControlStructureTreeTests, TestBranchAnnotation)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto SetupAggregationTree = [](InterProceduralGraphModule & module)
  {
    /*
     * Setup conditional CFG with nodes bbs, b1, b2, and edges bbs -> b1 and bbs -> b2.
     */
    auto vt = jlm::rvsdg::TestType::createValueType();

    auto argument = module.create_variable(vt, "arg");
    auto v3 = module.create_variable(vt, "v3");

    ThreeAddressCodeList splitTacList, bb1, bb2;
    splitTacList.append_last(
        ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { argument }));
    auto v1 = splitTacList.last()->result(0);

    bb2.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { v1 }));
    auto v2 = bb2.last()->result(0);

    bb1.append_last(ThreeAddressCodeBuilder::createAssignment(v2, v3));
    bb2.append_last(ThreeAddressCodeBuilder::createAssignment(v1, v3));
    bb2.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { v3 }));
    auto v4 = bb2.last()->result(0);

    auto basicBlockSplit = BasicBlockAggregationNode::create(std::move(splitTacList));
    auto basicBlock1 = BasicBlockAggregationNode::create(std::move(bb1));
    auto basicBlock2 = BasicBlockAggregationNode::create(std::move(bb2));

    auto branch = BranchAggregationNode::create();
    branch->add_child(std::move(basicBlock1));
    branch->add_child(std::move(basicBlock2));

    auto root = LinearAggregationNode::create(std::move(basicBlockSplit), std::move(branch));

    return std::make_tuple(std::move(root), argument, v1, v2, v3, v4);
  };

  auto vt = jlm::rvsdg::TestType::createValueType();
  TestOperation op({ vt }, { vt });

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto [aggregationTreeRoot, argument, v1, v2, v3, v4] = SetupAggregationTree(module);

  // Act
  auto demandMap = Annotate(*aggregationTreeRoot);
  std::cout << AggregationNode::toAscii(*aggregationTreeRoot, *demandMap);

  // Assert
  EXPECT_EQ(
      demandMap->Lookup<LinearAnnotationSet>(*aggregationTreeRoot),
      LinearAnnotationSet({ argument, v2 }, { v1, v2, v3, v4 }, { v1, v3 }));
  {
    auto splitNode = aggregationTreeRoot->child(0);
    EXPECT_EQ(
        demandMap->Lookup<BasicBlockAnnotationSet>(*splitNode),
        BasicBlockAnnotationSet({ argument }, { v1 }, { v1 }));

    auto branchNode = aggregationTreeRoot->child(1);
    EXPECT_EQ(
        demandMap->Lookup<BranchAnnotationSet>(*branchNode),
        BranchAnnotationSet({ v1, v2 }, { v2, v3, v4 }, { v3 }, { v1, v2 }, {}));
    {
      auto basicBlockNode1 = branchNode->child(0);
      EXPECT_EQ(
          demandMap->Lookup<BasicBlockAnnotationSet>(*basicBlockNode1),
          BasicBlockAnnotationSet({ v2 }, { v3 }, { v3 }));

      auto basicBlockNode2 = branchNode->child(1);
      EXPECT_EQ(
          demandMap->Lookup<BasicBlockAnnotationSet>(*basicBlockNode2),
          BasicBlockAnnotationSet({ v1 }, { v2, v4, v3 }, { v2, v4, v3 }));
    }
  }
}

TEST(ControlStructureTreeTests, TestLoopAnnotation)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto SetupAggregationTree = [](InterProceduralGraphModule & module)
  {
    auto vt = jlm::rvsdg::TestType::createValueType();

    auto v1 = module.create_variable(vt, "v1");
    auto v4 = module.create_variable(vt, "v4");

    ThreeAddressCodeList bb;
    bb.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { v1 }));
    auto v2 = bb.last()->result(0);

    bb.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { v2 }));
    auto v3 = bb.last()->result(0);

    auto exitNode = ExitAggregationNode::create({ v3, v4 });
    auto basicBlockNode = BasicBlockAggregationNode::create(std::move(bb));

    auto loopNode = LoopAggregationNode::create(std::move(basicBlockNode));
    auto root = LinearAggregationNode::create(std::move(loopNode), std::move(exitNode));

    return std::make_tuple(std::move(root), v1, v2, v3, v4);
  };

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto [aggregationTreeRoot, v1, v2, v3, v4] = SetupAggregationTree(module);

  // Act
  auto demandMap = Annotate(*aggregationTreeRoot);
  std::cout << AggregationNode::toAscii(*aggregationTreeRoot, *demandMap);

  // Assert
  EXPECT_EQ(
      demandMap->Lookup<LinearAnnotationSet>(*aggregationTreeRoot),
      LinearAnnotationSet({ v1, v4 }, { v2, v3 }, { v2, v3 }));
  {
    auto loopNode = aggregationTreeRoot->child(0);
    EXPECT_EQ(
        demandMap->Lookup<LoopAnnotationSet>(*loopNode),
        LoopAnnotationSet({ v1 }, { v2, v3 }, { v2, v3 }, { v1, v3, v4 }));
    {
      auto basicBlockNode = loopNode->child(0);
      EXPECT_EQ(
          demandMap->Lookup<BasicBlockAnnotationSet>(*basicBlockNode),
          BasicBlockAnnotationSet({ v1 }, { v2, v3 }, { v2, v3 }));
    }

    auto exitNode = aggregationTreeRoot->child(1);
    EXPECT_EQ(
        demandMap->Lookup<ExitAnnotationSet>(*exitNode),
        ExitAnnotationSet({ v3, v4 }, {}, {}));
  }
}

TEST(ControlStructureTreeTests, TestBranchInLoopAnnotation)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto SetupAggregationTree = [](InterProceduralGraphModule & module)
  {
    auto vt = jlm::rvsdg::TestType::createValueType();

    auto v1 = module.create_variable(vt, "v1");
    auto v3 = module.create_variable(vt, "v3");

    ThreeAddressCodeList tl_cb1, tl_cb2;
    tl_cb1.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { v1 }));
    auto v2 = tl_cb1.last()->result(0);

    tl_cb1.append_last(ThreeAddressCodeBuilder::createAssignment(v1, v3));
    tl_cb1.append_last(ThreeAddressCode::create(TestOperation::create({ vt }, { vt }), { v1 }));
    auto v4 = tl_cb1.last()->result(0);

    tl_cb2.append_last(ThreeAddressCodeBuilder::createAssignment(v1, v3));
    tl_cb2.append_last(ThreeAddressCodeBuilder::createAssignment(v4, v3));

    auto exitNode = ExitAggregationNode::create({ v2, v3 });

    auto basicBlock1 = BasicBlockAggregationNode::create(std::move(tl_cb1));
    auto basicBlock2 = BasicBlockAggregationNode::create(std::move(tl_cb2));

    auto branchNode = BranchAggregationNode::create();
    branchNode->add_child(std::move(basicBlock1));
    branchNode->add_child(std::move(basicBlock2));

    auto loopNode = LoopAggregationNode::create(std::move(branchNode));

    auto root = LinearAggregationNode::create(std::move(loopNode), std::move(exitNode));

    return std::make_tuple(std::move(root), v1, v2, v3, v4);
  };

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto [aggregationTreeRoot, v1, v2, v3, v4] = SetupAggregationTree(module);

  // Act
  auto demandMap = Annotate(*aggregationTreeRoot);
  std::cout << AggregationNode::toAscii(*aggregationTreeRoot, *demandMap);

  // Assert
  EXPECT_EQ(
      demandMap->Lookup<LinearAnnotationSet>(*aggregationTreeRoot),
      LinearAnnotationSet({ v1, v2, v4 }, { v2, v3, v4 }, { v3 }));
  {
    auto loopNode = aggregationTreeRoot->child(0);
    EXPECT_EQ(
        demandMap->Lookup<LoopAnnotationSet>(*loopNode),
        LoopAnnotationSet({ v1, v4 }, { v2, v3, v4 }, { v3 }, { v1, v2, v3, v4 }));
    {
      auto branchNode = loopNode->child(0);
      EXPECT_EQ(
          demandMap->Lookup<BranchAnnotationSet>(*branchNode),
          BranchAnnotationSet({ v1, v4 }, { v2, v3, v4 }, { v3 }, { v1, v2, v4 }, { v2, v3, v4 }));
      {
        auto basicBlockNode1 = branchNode->child(0);
        EXPECT_EQ(
            demandMap->Lookup<BasicBlockAnnotationSet>(*basicBlockNode1),
            BasicBlockAnnotationSet({ v1 }, { v2, v3, v4 }, { v2, v3, v4 }));

        auto basicBlockNode2 = branchNode->child(1);
        EXPECT_EQ(
            demandMap->Lookup<BasicBlockAnnotationSet>(*basicBlockNode2),
            BasicBlockAnnotationSet({ v1, v4 }, { v3 }, { v3 }));
      }
    }

    auto exitNode = aggregationTreeRoot->child(1);
    EXPECT_EQ(
        demandMap->Lookup<ExitAnnotationSet>(*exitNode),
        ExitAnnotationSet({ v2, v3 }, {}, {}));
  }
}

TEST(ControlStructureTreeTests, TestAssignmentAnnotation)
{
  using namespace jlm::llvm;

  // Arrange
  auto SetupAggregationTree = [](InterProceduralGraphModule & module)
  {
    auto vt = jlm::rvsdg::TestType::createValueType();

    auto v1 = module.create_variable(vt, "v1");
    auto v2 = module.create_variable(vt, "v2");

    ThreeAddressCodeList bb;
    bb.append_last(ThreeAddressCodeBuilder::createAssignment(v1, v2));

    auto root = BasicBlockAggregationNode::create(std::move(bb));

    return std::make_tuple(std::move(root), v1, v2);
  };

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto [aggregationTreeRoot, v1, v2] = SetupAggregationTree(module);

  // Act
  auto demandMap = Annotate(*aggregationTreeRoot);
  std::cout << AggregationNode::toAscii(*aggregationTreeRoot, *demandMap);

  // Assert
  EXPECT_EQ(
      demandMap->Lookup<BasicBlockAnnotationSet>(*aggregationTreeRoot),
      BasicBlockAnnotationSet({ v1 }, { v2 }, { v2 }));
}

TEST(ControlStructureTreeTests, TestBranchPassByAnnotation)
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  // Arrange
  auto SetupAggregationTree = [](InterProceduralGraphModule & module)
  {
    auto vt = jlm::rvsdg::TestType::createValueType();

    auto v3 = module.create_variable(vt, "v3");

    ThreeAddressCodeList tlsplit, tlb1, tlb2;
    tlsplit.append_last(ThreeAddressCode::create(TestOperation::create({}, { vt }), {}));
    auto v1 = tlsplit.last()->result(0);

    tlsplit.append_last(ThreeAddressCode::create(TestOperation::create({}, { vt }), {}));
    auto v2 = tlsplit.last()->result(0);

    tlb1.append_last(ThreeAddressCodeBuilder::createAssignment(v1, v2));
    tlb1.append_last(ThreeAddressCodeBuilder::createAssignment(v1, v3));
    tlb2.append_last(ThreeAddressCodeBuilder::createAssignment(v1, v3));

    auto splitNode = BasicBlockAggregationNode::create(std::move(tlsplit));

    auto basicBlockNode1 = BasicBlockAggregationNode::create(std::move(tlb1));
    auto basicBlockNode2 = BasicBlockAggregationNode::create(std::move(tlb2));

    auto branchNode = BranchAggregationNode::create();
    branchNode->add_child(std::move(basicBlockNode1));
    branchNode->add_child(std::move(basicBlockNode2));

    auto joinNode = BasicBlockAggregationNode::create();

    auto exitNode = ExitAggregationNode::create({ v1, v2, v3 });

    auto root = LinearAggregationNode::create(std::move(splitNode), std::move(branchNode));
    root->add_child(std::move(joinNode));
    root->add_child(std::move(exitNode));

    return std::make_tuple(std::move(root), v1, v2, v3);
  };

  InterProceduralGraphModule module(jlm::util::FilePath(""), "", "");
  auto [aggregationTreeRoot, v1, v2, v3] = SetupAggregationTree(module);

  // Act
  auto demandMap = Annotate(*aggregationTreeRoot);
  std::cout << AggregationNode::toAscii(*aggregationTreeRoot, *demandMap);

  // Assert
  EXPECT_EQ(
      demandMap->Lookup<LinearAnnotationSet>(*aggregationTreeRoot),
      LinearAnnotationSet({}, { v1, v2, v3 }, { v1, v2, v3 }));
  {
    auto splitNode = aggregationTreeRoot->child(0);
    EXPECT_EQ(
        demandMap->Lookup<BasicBlockAnnotationSet>(*splitNode),
        BasicBlockAnnotationSet({}, { v1, v2 }, { v1, v2 }));

    auto branchNode = aggregationTreeRoot->child(1);
    EXPECT_EQ(
        demandMap->Lookup<BranchAnnotationSet>(*branchNode),
        BranchAnnotationSet({ v1 }, { v2, v3 }, { v3 }, { v1, v2 }, { v2, v3 }));
    {
      auto basicBlockNode1 = branchNode->child(0);
      EXPECT_EQ(
          demandMap->Lookup<BasicBlockAnnotationSet>(*basicBlockNode1),
          BasicBlockAnnotationSet({ v1 }, { v2, v3 }, { v2, v3 }));

      auto basicBlockNode2 = branchNode->child(1);
      EXPECT_EQ(
          demandMap->Lookup<BasicBlockAnnotationSet>(*basicBlockNode2),
          BasicBlockAnnotationSet({ v1 }, { v3 }, { v3 }));
    }

    auto joinNode = aggregationTreeRoot->child(2);
    EXPECT_EQ(
        demandMap->Lookup<BasicBlockAnnotationSet>(*joinNode),
        BasicBlockAnnotationSet({}, {}, {}));

    auto exitNode = aggregationTreeRoot->child(3);
    EXPECT_EQ(
        demandMap->Lookup<ExitAnnotationSet>(*exitNode),
        ExitAnnotationSet({ v1, v2, v3 }, {}, {}));
  }
}
