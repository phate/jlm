/*
 * Copyright 2026 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/llvm/opt/DeadArgumentElimination.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/StructuralNode.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/util/Statistics.hpp>

static void
RunDeadArgumentElimination(jlm::llvm::LlvmRvsdgModule & rvsdgModule)
{
  jlm::util::StatisticsCollector statisticsCollector;
  jlm::llvm::DeadArgumentElimination deadArgumentElimination;
  deadArgumentElimination.Run(rvsdgModule, statisticsCollector);
}

static jlm::rvsdg::SimpleNode *
FindSingleCallNode(jlm::rvsdg::LambdaNode & lambdaNode)
{
  jlm::rvsdg::SimpleNode * callNode = nullptr;
  for (auto & node : lambdaNode.subregion()->Nodes())
  {
    if (!jlm::rvsdg::is<jlm::llvm::CallOperation>(&node))
      continue;

    if (callNode != nullptr)
      return nullptr;
    callNode = dynamic_cast<jlm::rvsdg::SimpleNode *>(&node);
  }
  return callNode;
}

TEST(DeadArgumentEliminationTests, RemovesDeadArgument)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);

  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  auto * usedCalleeArgument = calleeArguments[1];
  callee.finalize({ usedCalleeArgument, calleeArguments[2], calleeArguments[3] });

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerIo = *caller.GetFunctionArguments()[0];
  auto & callerMem = *caller.GetFunctionArguments()[1];
  auto & deadValue = IntegerConstantOperation::createNode(*caller.subregion(), 32, 0);
  auto & survivedValue = IntegerConstantOperation::createNode(*caller.subregion(), 32, 7);

  auto & callNode = CallOperation::CreateNode(
      calleeContextVar.inner,
      calleeType,
      { deadValue.output(0), survivedValue.output(0), &callerIo, &callerMem });
  caller.finalize({ callNode.output(0), callNode.output(1), callNode.output(2) });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * newCalleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  EXPECT_EQ(newCalleeOperation->type().NumArguments(), 3u);
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(0), *bits32Type);
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(1), *ioStateType);
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(2), *memoryStateType);

  auto newCalleeArguments = callee.GetFunctionArguments();
  ASSERT_EQ(newCalleeArguments.size(), 3u);
  EXPECT_EQ(newCalleeArguments[0], usedCalleeArgument);
  EXPECT_EQ(*calleeContextVar.input->Type(), newCalleeOperation->type());
  EXPECT_EQ(*calleeContextVar.inner->Type(), newCalleeOperation->type());

  auto * newCallNode = FindSingleCallNode(caller);
  ASSERT_NE(newCallNode, nullptr);
  auto * newCallOperation = util::assertedCast<const CallOperation>(&newCallNode->GetOperation());
  EXPECT_EQ(*newCallOperation->GetFunctionType(), newCalleeOperation->type());
  EXPECT_EQ(CallOperation::NumArguments(*newCallNode), 3u);
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 0)->origin(), survivedValue.output(0));
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 1)->origin(), &callerIo);
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 2)->origin(), &callerMem);
  EXPECT_EQ(CallOperation::GetFunctionInput(*newCallNode).origin(), calleeContextVar.inner);
}

TEST(DeadArgumentEliminationTests, DoesNotRemoveUsedArguments)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  auto & sum = IntegerAddOperation::createNode(32, *calleeArguments[0], *calleeArguments[1]);
  callee.finalize({ sum.output(0), calleeArguments[2], calleeArguments[3] });

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerIo = *caller.GetFunctionArguments()[0];
  auto & callerMem = *caller.GetFunctionArguments()[1];
  auto & value = IntegerConstantOperation::createNode(*caller.subregion(), 32, 7);

  auto & callNode = CallOperation::CreateNode(
      calleeContextVar.inner,
      calleeType,
      { value.output(0), value.output(0), &callerIo, &callerMem });
  caller.finalize({ callNode.output(0), callNode.output(1), callNode.output(2) });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * calleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  EXPECT_EQ(calleeOperation->type(), *calleeType);
  EXPECT_EQ(callee.subregion()->narguments(), 4u);
  EXPECT_EQ(FindSingleCallNode(caller), &callNode);
}

TEST(DeadArgumentEliminationTests, PreservesParameterAttributes)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);

  AttributeSet functionAttributes;
  functionAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoInline));
  AttributeSet returnAttributes;
  returnAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUndef));
  AttributeSet deadParameterAttributes;
  deadParameterAttributes.InsertIntAttribute(IntAttribute(Attribute::kind::Alignment, 16));
  AttributeSet liveParameterAttributes;
  liveParameterAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoCapture));
  liveParameterAttributes.InsertIntAttribute(IntAttribute(Attribute::kind::Alignment, 8));
  AttributeList calleeAttributes(
      functionAttributes,
      returnAttributes,
      { deadParameterAttributes, liveParameterAttributes });

  AttributeSet callDeadParameterAttributes;
  callDeadParameterAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::ReadOnly));
  AttributeSet callLiveParameterAttributes;
  callLiveParameterAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NonNull));
  AttributeList callAttributes(
      AttributeSet(),
      AttributeSet(),
      { callDeadParameterAttributes, callLiveParameterAttributes });

  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(
          calleeType,
          "callee",
          Linkage::internalLinkage,
          CallingConvention::Default,
          calleeAttributes));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[1], calleeArguments[2], calleeArguments[3] });

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerIo = *caller.GetFunctionArguments()[0];
  auto & callerMem = *caller.GetFunctionArguments()[1];
  auto & value = IntegerConstantOperation::createNode(*caller.subregion(), 32, 7);

  auto & callNode = CallOperation::CreateNode(
      calleeContextVar.inner,
      calleeType,
      CallingConvention::Default,
      callAttributes,
      { value.output(0), value.output(0), &callerIo, &callerMem });
  caller.finalize({ callNode.output(0), callNode.output(1), callNode.output(2) });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * newCalleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  const auto & newCalleeAttributes = newCalleeOperation->attributeList();
  EXPECT_EQ(newCalleeAttributes.getFunctionAttributes(), functionAttributes);
  EXPECT_EQ(newCalleeAttributes.getReturnAttributes(), returnAttributes);
  ASSERT_EQ(newCalleeAttributes.numParametersWithSets(), 1u);
  EXPECT_EQ(newCalleeAttributes.getParameterAttributes(0), liveParameterAttributes);

  auto * newCallNode = FindSingleCallNode(caller);
  ASSERT_NE(newCallNode, nullptr);
  auto * newCallOperation = util::assertedCast<const CallOperation>(&newCallNode->GetOperation());
  const auto & newCallAttributes = newCallOperation->getAttributes();
  EXPECT_EQ(newCallAttributes.getFunctionAttributes(), AttributeSet());
  EXPECT_EQ(newCallAttributes.getReturnAttributes(), AttributeSet());
  ASSERT_EQ(newCallAttributes.numParametersWithSets(), 1u);
  EXPECT_EQ(newCallAttributes.getParameterAttributes(0), callLiveParameterAttributes);
}

TEST(DeadArgumentEliminationTests, SkipsExportedLambda)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[1], calleeArguments[2], calleeArguments[3] });
  rvsdg::GraphExport::Create(*callee.output(), "callee");

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerIo = *caller.GetFunctionArguments()[0];
  auto & callerMem = *caller.GetFunctionArguments()[1];
  auto & value = IntegerConstantOperation::createNode(*caller.subregion(), 32, 7);

  auto & callNode = CallOperation::CreateNode(
      calleeContextVar.inner,
      calleeType,
      { value.output(0), value.output(0), &callerIo, &callerMem });
  caller.finalize({ callNode.output(0), callNode.output(1), callNode.output(2) });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * calleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  EXPECT_EQ(calleeOperation->type(), *calleeType);
  EXPECT_EQ(FindSingleCallNode(caller), &callNode);
}

TEST(DeadArgumentEliminationTests, SkipsAddressTakenLambda)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto pointerType = PointerType::Create();
  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[0], calleeArguments[1], calleeArguments[2] });

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { pointerType, ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerIo = *caller.GetFunctionArguments()[0];
  auto & callerMem = *caller.GetFunctionArguments()[1];
  auto & functionPointerNode = FunctionToPointerOperation::createNode(*calleeContextVar.inner);
  caller.finalize({ functionPointerNode.output(0), &callerIo, &callerMem });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * calleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  EXPECT_EQ(calleeOperation->type(), *calleeType);
  EXPECT_EQ(*calleeContextVar.inner->Type(), *calleeType);
}

TEST(DeadArgumentEliminationTests, SkipsLambdaWithMixedDirectAndOtherUsers)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto pointerType = PointerType::Create();
  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[0], calleeArguments[1], calleeArguments[2] });

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, pointerType, ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerIo = *caller.GetFunctionArguments()[0];
  auto & callerMem = *caller.GetFunctionArguments()[1];
  auto & value = IntegerConstantOperation::createNode(*caller.subregion(), 32, 7);

  auto & callNode = CallOperation::CreateNode(
      calleeContextVar.inner,
      calleeType,
      { value.output(0), &callerIo, &callerMem });
  auto & functionPointerNode = FunctionToPointerOperation::createNode(*calleeContextVar.inner);
  caller.finalize({ callNode.output(0),
                    functionPointerNode.output(0),
                    callNode.output(1),
                    callNode.output(2) });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * calleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  EXPECT_EQ(calleeOperation->type(), *calleeType);
  EXPECT_EQ(FindSingleCallNode(caller), &callNode);
}

TEST(DeadArgumentEliminationTests, UpdatesMultipleCallers)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[1], calleeArguments[2], calleeArguments[3] });

  struct CallerInfo
  {
    rvsdg::LambdaNode * lambdaNode;
    rvsdg::LambdaNode::ContextVar contextVar;
    rvsdg::Output * survivedValue;
  };

  std::vector<CallerInfo> callers;

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  for (const char * name : { "caller1", "caller2" })
  {
    auto & caller = *rvsdg::LambdaNode::Create(
        graph.GetRootRegion(),
        LlvmLambdaOperation::Create(callerType, name, Linkage::externalLinkage));
    auto calleeContextVar = caller.AddContextVar(*callee.output());
    auto & callerIo = *caller.GetFunctionArguments()[0];
    auto & callerMem = *caller.GetFunctionArguments()[1];
    auto & deadValue = IntegerConstantOperation::createNode(*caller.subregion(), 32, 0);
    auto & survivedValue = IntegerConstantOperation::createNode(*caller.subregion(), 32, 7);

    auto & callNode = CallOperation::CreateNode(
        calleeContextVar.inner,
        calleeType,
        { deadValue.output(0), survivedValue.output(0), &callerIo, &callerMem });
    caller.finalize({ callNode.output(0), callNode.output(1), callNode.output(2) });
    rvsdg::GraphExport::Create(*caller.output(), name);
    callers.push_back(CallerInfo{ &caller, calleeContextVar, survivedValue.output(0) });
  }

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * newCalleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  EXPECT_EQ(newCalleeOperation->type().NumArguments(), 3u);

  for (auto & callerInfo : callers)
  {
    EXPECT_EQ(*callerInfo.contextVar.input->Type(), newCalleeOperation->type());
    EXPECT_EQ(*callerInfo.contextVar.inner->Type(), newCalleeOperation->type());

    auto * callNode = FindSingleCallNode(*callerInfo.lambdaNode);
    ASSERT_NE(callNode, nullptr);
    auto * callOperation = util::assertedCast<const CallOperation>(&callNode->GetOperation());
    EXPECT_EQ(*callOperation->GetFunctionType(), newCalleeOperation->type());
    EXPECT_EQ(CallOperation::NumArguments(*callNode), 3u);
    EXPECT_EQ(CallOperation::Argument(*callNode, 0)->origin(), callerInfo.survivedValue);
  }
}

TEST(DeadArgumentEliminationTests, FunctionUsedInsideGammaBranch)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[0], calleeArguments[1], calleeArguments[2] });

  const auto callerType = rvsdg::FunctionType::Create(
      { bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerValue = *caller.GetFunctionArguments()[0];
  auto & callerIo = *caller.GetFunctionArguments()[1];
  auto & callerMem = *caller.GetFunctionArguments()[2];

  auto & predicate = rvsdg::ControlConstantOperation::create(*caller.subregion(), 2, 0);
  auto & gammaNode = *rvsdg::GammaNode::create(&predicate, 2);
  auto calleeEntryVar = gammaNode.AddEntryVar(calleeContextVar.inner);
  auto valueEntryVar = gammaNode.AddEntryVar(&callerValue);
  auto ioEntryVar = gammaNode.AddEntryVar(&callerIo);
  auto memEntryVar = gammaNode.AddEntryVar(&callerMem);

  auto & callNode = CallOperation::CreateNode(
      calleeEntryVar.branchArgument[0],
      calleeType,
      { valueEntryVar.branchArgument[0],
        ioEntryVar.branchArgument[0],
        memEntryVar.branchArgument[0] });

  auto valueExitVar = gammaNode.AddExitVar({ callNode.output(0), valueEntryVar.branchArgument[1] });
  auto ioExitVar = gammaNode.AddExitVar({ callNode.output(1), ioEntryVar.branchArgument[1] });
  auto memExitVar = gammaNode.AddExitVar({ callNode.output(2), memEntryVar.branchArgument[1] });

  caller.finalize({ valueExitVar.output, ioExitVar.output, memExitVar.output });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * newCalleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  EXPECT_EQ(newCalleeOperation->type().NumArguments(), 3u);

  rvsdg::SimpleNode * newCallNode = nullptr;
  for (auto & node : gammaNode.subregion(0)->Nodes())
  {
    if (is<CallOperation>(&node))
      newCallNode = dynamic_cast<rvsdg::SimpleNode *>(&node);
  }
  ASSERT_NE(newCallNode, nullptr);
  auto * newCallOperation = util::assertedCast<const CallOperation>(&newCallNode->GetOperation());
  EXPECT_EQ(*newCallOperation->GetFunctionType(), newCalleeOperation->type());
  EXPECT_EQ(newCallOperation->getAttributes(), AttributeList::createEmptyList());
  EXPECT_EQ(*calleeEntryVar.branchArgument[0]->Type(), newCalleeOperation->type());
  EXPECT_EQ(*calleeEntryVar.branchArgument[1]->Type(), newCalleeOperation->type());
}

TEST(DeadArgumentEliminationTests, FunctionUsedInsideInvariantThetaLoop)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);

  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[1], calleeArguments[2], calleeArguments[3] });

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerIo = *caller.GetFunctionArguments()[0];
  auto & callerMem = *caller.GetFunctionArguments()[1];

  auto & thetaNode = *rvsdg::ThetaNode::create(caller.subregion());
  auto & predicate = rvsdg::ControlConstantOperation::create(*thetaNode.subregion(), 2, 0);
  auto calleeLoopVar = thetaNode.AddLoopVar(calleeContextVar.inner);
  auto ioLoopVar = thetaNode.AddLoopVar(&callerIo);
  auto memLoopVar = thetaNode.AddLoopVar(&callerMem);

  auto & deadValue = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 3);
  auto & liveValue = IntegerConstantOperation::createNode(*thetaNode.subregion(), 32, 7);
  auto & callNode = CallOperation::CreateNode(
      calleeLoopVar.pre,
      calleeType,
      { deadValue.output(0), liveValue.output(0), ioLoopVar.pre, memLoopVar.pre });
  ioLoopVar.post->divert_to(callNode.output(1));
  memLoopVar.post->divert_to(callNode.output(2));
  thetaNode.set_predicate(&predicate);

  caller.finalize({ thetaNode.output(1), thetaNode.output(2) });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * newCalleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  EXPECT_EQ(newCalleeOperation->type().NumArguments(), 3u);
  const auto & newType = newCalleeOperation->type();

  EXPECT_EQ(*calleeContextVar.input->Type(), newType);
  EXPECT_EQ(*calleeContextVar.inner->Type(), newType);
  EXPECT_EQ(*calleeLoopVar.input->origin()->Type(), newType);
  EXPECT_EQ(*calleeLoopVar.input->Type(), newType);
  EXPECT_EQ(*calleeLoopVar.pre->Type(), newType);
  EXPECT_EQ(*calleeLoopVar.post->Type(), newType);
  EXPECT_EQ(*calleeLoopVar.output->Type(), newType);

  rvsdg::SimpleNode * newCallNode = nullptr;
  for (auto & node : thetaNode.subregion()->Nodes())
  {
    if (is<CallOperation>(&node))
      newCallNode = dynamic_cast<rvsdg::SimpleNode *>(&node);
  }
  ASSERT_NE(newCallNode, nullptr);
  auto * newCallOperation = util::assertedCast<const CallOperation>(&newCallNode->GetOperation());
  EXPECT_EQ(*newCallOperation->GetFunctionType(), newType);
  EXPECT_EQ(CallOperation::NumArguments(*newCallNode), 3u);
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 0)->origin(), liveValue.output(0));
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 1)->origin(), ioLoopVar.pre);
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 2)->origin(), memLoopVar.pre);
}

TEST(DeadArgumentEliminationTests, PreservesVariableArgumentPlaceholder)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto variableArgumentType = VariableArgumentType::Create();
  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, variableArgumentType, ioStateType, memoryStateType },
      { ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[2], calleeArguments[3] });

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerIo = *caller.GetFunctionArguments()[0];
  auto & callerMem = *caller.GetFunctionArguments()[1];
  auto & deadValue = IntegerConstantOperation::createNode(*caller.subregion(), 32, 0);
  auto * variableArguments = VariadicArgumentListOperation::Create(*caller.subregion(), {});

  auto & callNode = CallOperation::CreateNode(
      calleeContextVar.inner,
      calleeType,
      { deadValue.output(0), variableArguments, &callerIo, &callerMem });
  caller.finalize({ callNode.output(0), callNode.output(1) });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * newCalleeOperation = util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation());
  ASSERT_EQ(newCalleeOperation->type().NumArguments(), 3u);
  EXPECT_TRUE(rvsdg::is<VariableArgumentType>(newCalleeOperation->type().ArgumentType(0)));
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(1), *ioStateType);
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(2), *memoryStateType);

  auto * newCallNode = FindSingleCallNode(caller);
  ASSERT_NE(newCallNode, nullptr);
  EXPECT_EQ(CallOperation::NumArguments(*newCallNode), 3u);
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 0)->origin(), variableArguments);
}

TEST(DeadArgumentEliminationTests, Idempotent)
{
  using namespace jlm;
  using namespace jlm::llvm;

  // Arrange
  LlvmRvsdgModule rvsdgModule(util::FilePath(""), "", "");
  auto & graph = rvsdgModule.Rvsdg();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto bits32Type = IntegerType::create(32);
  const auto calleeType = rvsdg::FunctionType::Create(
      { bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[0], calleeArguments[1], calleeArguments[2] });

  const auto callerType = rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });
  auto & caller = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
  auto calleeContextVar = caller.AddContextVar(*callee.output());
  auto & callerIo = *caller.GetFunctionArguments()[0];
  auto & callerMem = *caller.GetFunctionArguments()[1];
  auto & value = IntegerConstantOperation::createNode(*caller.subregion(), 32, 7);

  auto & callNode = CallOperation::CreateNode(
      calleeContextVar.inner,
      calleeType,
      { value.output(0), &callerIo, &callerMem });
  caller.finalize({ callNode.output(0), callNode.output(1), callNode.output(2) });
  rvsdg::GraphExport::Create(*caller.output(), "caller");

  RunDeadArgumentElimination(rvsdgModule);
  auto & typeAfterFirstRun =
      util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation())->type();
  auto * callAfterFirstRun = FindSingleCallNode(caller);
  ASSERT_NE(callAfterFirstRun, nullptr);

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto & typeAfterSecondRun =
      util::assertedCast<const LlvmLambdaOperation>(&callee.GetOperation())->type();
  EXPECT_EQ(typeAfterSecondRun, typeAfterFirstRun);
  EXPECT_EQ(FindSingleCallNode(caller), callAfterFirstRun);
}
