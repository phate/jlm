/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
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
#include <jlm/llvm/ir/Trace.hpp>
#include <jlm/llvm/opt/DeadArgumentElimination.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/region.hpp>
#include <jlm/rvsdg/StructuralNode.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/util/Statistics.hpp>

#include <string>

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

static jlm::rvsdg::LambdaNode *
FindLambdaByName(jlm::rvsdg::Region & region, const std::string & name)
{
  for (auto & node : region.Nodes())
  {
    auto lambdaNode = dynamic_cast<jlm::rvsdg::LambdaNode *>(&node);
    if (!lambdaNode)
      continue;

    auto operation =
        dynamic_cast<const jlm::llvm::LlvmLambdaOperation *>(&lambdaNode->GetOperation());
    if (operation && operation->name() == name)
      return lambdaNode;
  }
  return nullptr;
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
  auto * newCallee = FindLambdaByName(graph.GetRootRegion(), "callee");
  ASSERT_NE(newCallee, nullptr);
  auto * newCalleeOperation =
      util::assertedCast<const LlvmLambdaOperation>(&newCallee->GetOperation());
  EXPECT_EQ(newCalleeOperation->type().NumArguments(), 3u);
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(0), *bits32Type);
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(1), *ioStateType);
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(2), *memoryStateType);

  auto newCalleeArguments = newCallee->GetFunctionArguments();
  ASSERT_EQ(newCalleeArguments.size(), 3u);

  auto * newCaller = FindLambdaByName(graph.GetRootRegion(), "caller");
  ASSERT_NE(newCaller, nullptr);
  auto newContextVars = newCaller->GetContextVars();
  ASSERT_EQ(newContextVars.size(), 1u);
  EXPECT_EQ(newContextVars[0].input->origin(), newCallee->output());
  EXPECT_EQ(*newContextVars[0].input->Type(), newCalleeOperation->type());
  EXPECT_EQ(*newContextVars[0].inner->Type(), newCalleeOperation->type());

  auto * newCallNode = FindSingleCallNode(*newCaller);
  ASSERT_NE(newCallNode, nullptr);
  auto * newCallOperation = util::assertedCast<const CallOperation>(&newCallNode->GetOperation());
  EXPECT_EQ(*newCallOperation->GetFunctionType(), newCalleeOperation->type());
  EXPECT_EQ(CallOperation::NumArguments(*newCallNode), 3u);
  EXPECT_EQ(tryGetConstantSignedInteger(*CallOperation::Argument(*newCallNode, 0)->origin()), 7);
  auto newCallerArguments = newCaller->GetFunctionArguments();
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 1)->origin(), newCallerArguments[0]);
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 2)->origin(), newCallerArguments[1]);
  EXPECT_EQ(CallOperation::GetFunctionInput(*newCallNode).origin(), newContextVars[0].inner);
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
  auto * newCallee = FindLambdaByName(graph.GetRootRegion(), "callee");
  ASSERT_NE(newCallee, nullptr);
  auto * newCalleeOperation =
      util::assertedCast<const LlvmLambdaOperation>(&newCallee->GetOperation());
  const auto & newCalleeAttributes = newCalleeOperation->attributeList();
  EXPECT_EQ(newCalleeAttributes.getFunctionAttributes(), functionAttributes);
  EXPECT_EQ(newCalleeAttributes.getReturnAttributes(), returnAttributes);
  ASSERT_EQ(newCalleeAttributes.numParametersWithSets(), 1u);
  EXPECT_EQ(newCalleeAttributes.getParameterAttributes(0), liveParameterAttributes);

  auto * newCaller = FindLambdaByName(graph.GetRootRegion(), "caller");
  ASSERT_NE(newCaller, nullptr);
  auto * newCallNode = FindSingleCallNode(*newCaller);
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
  }

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * newCallee = FindLambdaByName(graph.GetRootRegion(), "callee");
  ASSERT_NE(newCallee, nullptr);
  auto * newCalleeOperation =
      util::assertedCast<const LlvmLambdaOperation>(&newCallee->GetOperation());
  EXPECT_EQ(newCalleeOperation->type().NumArguments(), 3u);

  for (const char * name : { "caller1", "caller2" })
  {
    auto * newCaller = FindLambdaByName(graph.GetRootRegion(), name);
    ASSERT_NE(newCaller, nullptr);
    auto contextVars = newCaller->GetContextVars();
    ASSERT_EQ(contextVars.size(), 1u);
    EXPECT_EQ(*contextVars[0].input->Type(), newCalleeOperation->type());
    EXPECT_EQ(*contextVars[0].inner->Type(), newCalleeOperation->type());

    auto * callNode = FindSingleCallNode(*newCaller);
    ASSERT_NE(callNode, nullptr);
    auto * callOperation = util::assertedCast<const CallOperation>(&callNode->GetOperation());
    EXPECT_EQ(*callOperation->GetFunctionType(), newCalleeOperation->type());
    EXPECT_EQ(CallOperation::NumArguments(*callNode), 3u);
    EXPECT_EQ(tryGetConstantSignedInteger(*CallOperation::Argument(*callNode, 0)->origin()), 7);
  }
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
  auto * newCallee = FindLambdaByName(graph.GetRootRegion(), "callee");
  ASSERT_NE(newCallee, nullptr);
  auto * newCalleeOperation =
      util::assertedCast<const LlvmLambdaOperation>(&newCallee->GetOperation());
  ASSERT_EQ(newCalleeOperation->type().NumArguments(), 3u);
  EXPECT_TRUE(rvsdg::is<VariableArgumentType>(newCalleeOperation->type().ArgumentType(0)));
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(1), *ioStateType);
  EXPECT_EQ(newCalleeOperation->type().ArgumentType(2), *memoryStateType);

  auto * newCaller = FindLambdaByName(graph.GetRootRegion(), "caller");
  ASSERT_NE(newCaller, nullptr);
  auto * newCallNode = FindSingleCallNode(*newCaller);
  ASSERT_NE(newCallNode, nullptr);
  EXPECT_EQ(CallOperation::NumArguments(*newCallNode), 3u);
  auto * variadicArgument = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(
      *CallOperation::Argument(*newCallNode, 0)->origin());
  ASSERT_NE(variadicArgument, nullptr);
  EXPECT_TRUE(rvsdg::is<VariadicArgumentListOperation>(variadicArgument->GetOperation()));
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
      { bits32Type, bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[0], calleeArguments[2], calleeArguments[3] });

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

  RunDeadArgumentElimination(rvsdgModule);
  auto * calleeAfterFirstRun = FindLambdaByName(graph.GetRootRegion(), "callee");
  ASSERT_NE(calleeAfterFirstRun, nullptr);
  auto * callerAfterFirstRun = FindLambdaByName(graph.GetRootRegion(), "caller");
  ASSERT_NE(callerAfterFirstRun, nullptr);
  auto & typeAfterFirstRun =
      util::assertedCast<const LlvmLambdaOperation>(&calleeAfterFirstRun->GetOperation())->type();
  ASSERT_EQ(typeAfterFirstRun.NumArguments(), 3u);
  auto * callAfterFirstRun = FindSingleCallNode(*callerAfterFirstRun);
  ASSERT_NE(callAfterFirstRun, nullptr);

  // Act
  RunDeadArgumentElimination(rvsdgModule);

  // Assert
  auto * calleeAfterSecondRun = FindLambdaByName(graph.GetRootRegion(), "callee");
  auto * callerAfterSecondRun = FindLambdaByName(graph.GetRootRegion(), "caller");
  EXPECT_EQ(calleeAfterSecondRun, calleeAfterFirstRun);
  EXPECT_EQ(callerAfterSecondRun, callerAfterFirstRun);
  auto & typeAfterSecondRun =
      util::assertedCast<const LlvmLambdaOperation>(&calleeAfterSecondRun->GetOperation())->type();
  EXPECT_EQ(typeAfterSecondRun, typeAfterFirstRun);
  EXPECT_EQ(FindSingleCallNode(*callerAfterSecondRun), callAfterFirstRun);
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
      { bits32Type, bits32Type, ioStateType, memoryStateType },
      { bits32Type, ioStateType, memoryStateType });

  auto & callee = *rvsdg::LambdaNode::Create(
      graph.GetRootRegion(),
      LlvmLambdaOperation::Create(calleeType, "callee", Linkage::internalLinkage));
  auto calleeArguments = callee.GetFunctionArguments();
  callee.finalize({ calleeArguments[1], calleeArguments[2], calleeArguments[3] });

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
  auto & deadValue = IntegerConstantOperation::createNode(*gammaNode.subregion(0), 32, 0);

  auto & callNode = CallOperation::CreateNode(
      calleeEntryVar.branchArgument[0],
      calleeType,
      { deadValue.output(0),
        valueEntryVar.branchArgument[0],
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
  auto * newCallee = FindLambdaByName(graph.GetRootRegion(), "callee");
  ASSERT_NE(newCallee, nullptr);
  auto * newCalleeOperation =
      util::assertedCast<const LlvmLambdaOperation>(&newCallee->GetOperation());
  EXPECT_EQ(newCalleeOperation->type().NumArguments(), 3u);

  auto * newCaller = FindLambdaByName(graph.GetRootRegion(), "caller");
  ASSERT_NE(newCaller, nullptr);
  auto contextVars = newCaller->GetContextVars();
  ASSERT_EQ(contextVars.size(), 1u);
  EXPECT_EQ(*contextVars[0].input->Type(), newCalleeOperation->type());
  EXPECT_EQ(*contextVars[0].inner->Type(), newCalleeOperation->type());

  rvsdg::GammaNode * newGamma = nullptr;
  for (auto & node : newCaller->subregion()->Nodes())
  {
    if (auto gamma = dynamic_cast<rvsdg::GammaNode *>(&node))
    {
      EXPECT_EQ(newGamma, nullptr);
      newGamma = gamma;
    }
  }
  ASSERT_NE(newGamma, nullptr);

  rvsdg::SimpleNode * newCallNode = nullptr;
  for (auto & node : newGamma->subregion(0)->Nodes())
  {
    if (is<CallOperation>(&node))
      newCallNode = dynamic_cast<rvsdg::SimpleNode *>(&node);
  }
  ASSERT_NE(newCallNode, nullptr);
  auto * newCallOperation = util::assertedCast<const CallOperation>(&newCallNode->GetOperation());
  EXPECT_EQ(*newCallOperation->GetFunctionType(), newCalleeOperation->type());
  EXPECT_EQ(newCallOperation->getAttributes(), AttributeList::createEmptyList());
  EXPECT_EQ(CallOperation::NumArguments(*newCallNode), 3u);

  auto * functionInput = CallOperation::GetFunctionInput(*newCallNode).origin();
  bool foundFunctionEntryVar = false;
  for (auto & entryVar : newGamma->GetEntryVars())
  {
    if (entryVar.branchArgument[0] != functionInput)
      continue;

    foundFunctionEntryVar = true;
    EXPECT_EQ(*entryVar.input->Type(), newCalleeOperation->type());
    EXPECT_EQ(*entryVar.branchArgument[0]->Type(), newCalleeOperation->type());
    EXPECT_EQ(*entryVar.branchArgument[1]->Type(), newCalleeOperation->type());
  }
  EXPECT_TRUE(foundFunctionEntryVar);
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
  auto * newCallee = FindLambdaByName(graph.GetRootRegion(), "callee");
  ASSERT_NE(newCallee, nullptr);
  auto * newCalleeOperation =
      util::assertedCast<const LlvmLambdaOperation>(&newCallee->GetOperation());
  const auto & newType = newCalleeOperation->type();
  EXPECT_EQ(newType.NumArguments(), 3u);

  auto * newCaller = FindLambdaByName(graph.GetRootRegion(), "caller");
  ASSERT_NE(newCaller, nullptr);
  auto contextVars = newCaller->GetContextVars();
  ASSERT_EQ(contextVars.size(), 1u);
  EXPECT_EQ(*contextVars[0].input->Type(), newType);
  EXPECT_EQ(*contextVars[0].inner->Type(), newType);

  rvsdg::ThetaNode * newTheta = nullptr;
  for (auto & node : newCaller->subregion()->Nodes())
  {
    if (auto theta = dynamic_cast<rvsdg::ThetaNode *>(&node))
    {
      EXPECT_EQ(newTheta, nullptr);
      newTheta = theta;
    }
  }
  ASSERT_NE(newTheta, nullptr);

  bool foundFunctionLoopVar = false;
  rvsdg::ThetaNode::LoopVar ioLoopVarAfter = {};
  rvsdg::ThetaNode::LoopVar memLoopVarAfter = {};
  auto newCallerArguments = newCaller->GetFunctionArguments();
  for (auto & loopVar : newTheta->GetLoopVars())
  {
    if (loopVar.input->origin() == contextVars[0].inner)
    {
      foundFunctionLoopVar = true;
      EXPECT_EQ(*loopVar.input->Type(), newType);
      EXPECT_EQ(*loopVar.pre->Type(), newType);
      EXPECT_EQ(*loopVar.post->Type(), newType);
      EXPECT_EQ(*loopVar.output->Type(), newType);
    }
    if (loopVar.input->origin() == newCallerArguments[0])
      ioLoopVarAfter = loopVar;
    if (loopVar.input->origin() == newCallerArguments[1])
      memLoopVarAfter = loopVar;
  }
  EXPECT_TRUE(foundFunctionLoopVar);
  ASSERT_NE(ioLoopVarAfter.pre, nullptr);
  ASSERT_NE(memLoopVarAfter.pre, nullptr);

  rvsdg::SimpleNode * newCallNode = nullptr;
  for (auto & node : newTheta->subregion()->Nodes())
  {
    if (is<CallOperation>(&node))
      newCallNode = dynamic_cast<rvsdg::SimpleNode *>(&node);
  }
  ASSERT_NE(newCallNode, nullptr);
  auto * newCallOperation = util::assertedCast<const CallOperation>(&newCallNode->GetOperation());
  EXPECT_EQ(*newCallOperation->GetFunctionType(), newType);
  EXPECT_EQ(CallOperation::NumArguments(*newCallNode), 3u);
  EXPECT_EQ(tryGetConstantSignedInteger(*CallOperation::Argument(*newCallNode, 0)->origin()), 7);
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 1)->origin(), ioLoopVarAfter.pre);
  EXPECT_EQ(CallOperation::Argument(*newCallNode, 2)->origin(), memLoopVarAfter.pre);
}
