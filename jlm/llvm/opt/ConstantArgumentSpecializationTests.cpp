/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/llvm/opt/ConstantArgumentSpecialization.hpp>
#include <jlm/rvsdg/FunctionType.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/TestOperations.hpp>
#include <jlm/rvsdg/TestType.hpp>
#include <jlm/util/Statistics.hpp>

#include <optional>
#include <string>
#include <vector>

namespace
{

using namespace jlm::llvm;
using namespace jlm::rvsdg;

jlm::rvsdg::LambdaNode &
createIdentityLambda(
    jlm::rvsdg::Region & region,
    const std::shared_ptr<const jlm::rvsdg::FunctionType> & functionType,
    const std::string & name,
    const Linkage & linkage)
{
  auto lambdaNode = jlm::rvsdg::LambdaNode::Create(
      region,
      LlvmLambdaOperation::Create(functionType, name, linkage));
  const auto argument = lambdaNode->GetFunctionArguments()[0];
  lambdaNode->finalize({ argument,
                         &LlvmLambdaOperation::getIOStateArgument(*lambdaNode),
                         &LlvmLambdaOperation::getMemoryStateArgument(*lambdaNode) });
  return *lambdaNode;
}

jlm::rvsdg::LambdaNode &
createCallerWithConstantArguments(
    jlm::rvsdg::Region & region,
    jlm::rvsdg::Output & callee,
    const std::shared_ptr<const jlm::rvsdg::FunctionType> & calleeFunctionType,
    const std::shared_ptr<const jlm::rvsdg::FunctionType> & callerFunctionType,
    const std::string & name,
    const std::vector<int64_t> & argumentValues)
{
  auto callerNode = jlm::rvsdg::LambdaNode::Create(
      region,
      LlvmLambdaOperation::Create(callerFunctionType, name, Linkage::internalLinkage));
  const auto calleeContextVar = callerNode->AddContextVar(callee).inner;

  std::vector<jlm::rvsdg::Output *> callArguments;
  for (size_t n = 0; n < argumentValues.size(); ++n)
  {
    const auto & argumentType = calleeFunctionType->ArgumentType(n);
    const auto integerType = dynamic_cast<const IntegerType *>(&argumentType);
    JLM_ASSERT(integerType);

    const auto & constantNode = IntegerConstantOperation::createNode(
        *callerNode->subregion(),
        integerType->numBits(),
        argumentValues[n]);
    callArguments.push_back(constantNode.output(0));
  }
  callArguments.push_back(&LlvmLambdaOperation::getIOStateArgument(*callerNode));
  callArguments.push_back(&LlvmLambdaOperation::getMemoryStateArgument(*callerNode));

  const auto callResults =
      CallOperation::Create(calleeContextVar, calleeFunctionType, callArguments);
  const auto callerOutput = callerNode->finalize(callResults);
  jlm::rvsdg::GraphExport::Create(*callerOutput, name);
  return *callerNode;
}

const IntegerConstantOperation *
getIntegerConstant(const jlm::rvsdg::Output & output)
{
  auto [node, operation] =
      jlm::rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(output);
  return operation;
}

}

TEST(ConstantArgumentSpecializationTests, SpecializesIdenticalConstantArguments)
{
  using namespace jlm::util;

  // Arrange
  const auto integerType = IntegerType::create(64);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto calleeFunctionType = jlm::rvsdg::FunctionType::Create(
      { integerType, ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });
  const auto callerFunctionType = jlm::rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });

  LlvmRvsdgModule module(FilePath(""), "", "");
  auto & rootRegion = module.Rvsdg().GetRootRegion();

  auto & callee =
      createIdentityLambda(rootRegion, calleeFunctionType, "callee", Linkage::internalLinkage);
  const auto argument = callee.GetFunctionArguments()[0];

  createCallerWithConstantArguments(
      rootRegion,
      *callee.output(),
      calleeFunctionType,
      callerFunctionType,
      "caller1",
      { 42 });
  createCallerWithConstantArguments(
      rootRegion,
      *callee.output(),
      calleeFunctionType,
      callerFunctionType,
      "caller2",
      { 42 });

  // Act
  ConstantArgumentSpecialization specialization;
  StatisticsCollector statisticsCollector;
  specialization.Run(module, statisticsCollector);

  // Assert
  EXPECT_TRUE(argument->IsDead());

  const auto constantOperation = getIntegerConstant(*callee.subregion()->result(0)->origin());
  ASSERT_NE(constantOperation, nullptr);
  EXPECT_EQ(constantOperation->Representation(), 42);
  EXPECT_EQ(constantOperation->Representation().nbits(), 64u);
  EXPECT_EQ(callee.subregion()->numNodes(), 1u);

  // Specialization is idempotent
  specialization.Run(module, statisticsCollector);
  EXPECT_EQ(callee.subregion()->numNodes(), 1u);
  EXPECT_TRUE(argument->IsDead());
}

TEST(ConstantArgumentSpecializationTests, DoesNotSpecializeDifferentConstantArguments)
{
  using namespace jlm::util;

  // Arrange
  const auto integerType = IntegerType::create(64);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto calleeFunctionType = jlm::rvsdg::FunctionType::Create(
      { integerType, ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });
  const auto callerFunctionType = jlm::rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });

  LlvmRvsdgModule module(FilePath(""), "", "");
  auto & rootRegion = module.Rvsdg().GetRootRegion();

  auto & callee =
      createIdentityLambda(rootRegion, calleeFunctionType, "callee", Linkage::internalLinkage);
  const auto argument = callee.GetFunctionArguments()[0];

  createCallerWithConstantArguments(
      rootRegion,
      *callee.output(),
      calleeFunctionType,
      callerFunctionType,
      "caller1",
      { 42 });
  createCallerWithConstantArguments(
      rootRegion,
      *callee.output(),
      calleeFunctionType,
      callerFunctionType,
      "caller2",
      { 43 });

  // Act
  ConstantArgumentSpecialization specialization;
  StatisticsCollector statisticsCollector;
  specialization.Run(module, statisticsCollector);

  // Assert
  EXPECT_FALSE(argument->IsDead());
  EXPECT_EQ(callee.subregion()->result(0)->origin(), argument);
  EXPECT_EQ(callee.subregion()->numNodes(), 0u);
}

TEST(ConstantArgumentSpecializationTests, DoesNotSpecializeNonConstantArguments)
{
  using namespace jlm::util;

  // Arrange
  const auto integerType = IntegerType::create(64);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto calleeFunctionType = jlm::rvsdg::FunctionType::Create(
      { integerType, ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });
  const auto callerFunctionType = jlm::rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });
  const auto passingCallerFunctionType = jlm::rvsdg::FunctionType::Create(
      { integerType, ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });

  LlvmRvsdgModule module(FilePath(""), "", "");
  auto & rootRegion = module.Rvsdg().GetRootRegion();

  auto & callee =
      createIdentityLambda(rootRegion, calleeFunctionType, "callee", Linkage::internalLinkage);
  const auto argument = callee.GetFunctionArguments()[0];

  createCallerWithConstantArguments(
      rootRegion,
      *callee.output(),
      calleeFunctionType,
      callerFunctionType,
      "caller1",
      { 42 });

  auto callerNode = jlm::rvsdg::LambdaNode::Create(
      rootRegion,
      LlvmLambdaOperation::Create(passingCallerFunctionType, "caller2", Linkage::internalLinkage));
  const auto calleeContextVar = callerNode->AddContextVar(*callee.output()).inner;
  const auto callResults = CallOperation::Create(
      calleeContextVar,
      calleeFunctionType,
      { callerNode->GetFunctionArguments()[0],
        &LlvmLambdaOperation::getIOStateArgument(*callerNode),
        &LlvmLambdaOperation::getMemoryStateArgument(*callerNode) });
  const auto callerOutput = callerNode->finalize(callResults);
  jlm::rvsdg::GraphExport::Create(*callerOutput, "caller2");

  // Act
  ConstantArgumentSpecialization specialization;
  StatisticsCollector statisticsCollector;
  specialization.Run(module, statisticsCollector);

  // Assert
  EXPECT_FALSE(argument->IsDead());
  EXPECT_EQ(callee.subregion()->result(0)->origin(), argument);
  EXPECT_EQ(callee.subregion()->numNodes(), 0u);
}

TEST(ConstantArgumentSpecializationTests, SpecializesConstantWhileKeepingVariableArguments)
{
  using namespace jlm::util;

  // Arrange
  const auto integerType = IntegerType::create(64);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto calleeFunctionType = jlm::rvsdg::FunctionType::Create(
      { integerType, integerType, ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });
  const auto callerFunctionType = jlm::rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });

  LlvmRvsdgModule module(FilePath(""), "", "");
  auto & rootRegion = module.Rvsdg().GetRootRegion();

  auto calleeNode = jlm::rvsdg::LambdaNode::Create(
      rootRegion,
      LlvmLambdaOperation::Create(calleeFunctionType, "callee", Linkage::internalLinkage));
  const auto argumentA = calleeNode->GetFunctionArguments()[0];
  const auto argumentB = calleeNode->GetFunctionArguments()[1];
  auto & addNode = IntegerAddOperation::createNode(64, *argumentA, *argumentB);
  calleeNode->finalize({ addNode.output(0),
                         &LlvmLambdaOperation::getIOStateArgument(*calleeNode),
                         &LlvmLambdaOperation::getMemoryStateArgument(*calleeNode) });

  createCallerWithConstantArguments(
      rootRegion,
      *calleeNode->output(),
      calleeFunctionType,
      callerFunctionType,
      "caller1",
      { 42, 1 });
  createCallerWithConstantArguments(
      rootRegion,
      *calleeNode->output(),
      calleeFunctionType,
      callerFunctionType,
      "caller2",
      { 42, 2 });

  // Act
  ConstantArgumentSpecialization specialization;
  StatisticsCollector statisticsCollector;
  specialization.Run(module, statisticsCollector);

  // Assert
  EXPECT_TRUE(argumentA->IsDead());
  EXPECT_FALSE(argumentB->IsDead());

  const auto constantOperation = getIntegerConstant(*addNode.input(0)->origin());
  ASSERT_NE(constantOperation, nullptr);
  EXPECT_EQ(constantOperation->Representation(), 42);
  EXPECT_EQ(addNode.input(1)->origin(), argumentB);
}

TEST(ConstantArgumentSpecializationTests, SpecializesThroughConversions)
{
  using namespace jlm::util;

  // Arrange
  const auto integer32Type = IntegerType::create(32);
  const auto integer64Type = IntegerType::create(64);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto calleeFunctionType = jlm::rvsdg::FunctionType::Create(
      { integer64Type, ioStateType, memoryStateType },
      { integer64Type, ioStateType, memoryStateType });
  const auto callerFunctionType = jlm::rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { integer64Type, ioStateType, memoryStateType });

  LlvmRvsdgModule module(FilePath(""), "", "");
  auto & rootRegion = module.Rvsdg().GetRootRegion();

  auto & callee =
      createIdentityLambda(rootRegion, calleeFunctionType, "callee", Linkage::internalLinkage);
  const auto argument = callee.GetFunctionArguments()[0];

  createCallerWithConstantArguments(
      rootRegion,
      *callee.output(),
      calleeFunctionType,
      callerFunctionType,
      "caller1",
      { -7 });

  auto callerNode = jlm::rvsdg::LambdaNode::Create(
      rootRegion,
      LlvmLambdaOperation::Create(callerFunctionType, "caller2", Linkage::internalLinkage));
  const auto calleeContextVar = callerNode->AddContextVar(*callee.output()).inner;
  const auto & constant32Node =
      IntegerConstantOperation::createNode(*callerNode->subregion(), integer32Type->numBits(), -7);
  auto & signExtensionNode = SExtOperation::createNode(64, *constant32Node.output(0));
  const auto callResults = CallOperation::Create(
      calleeContextVar,
      calleeFunctionType,
      { signExtensionNode.output(0),
        &LlvmLambdaOperation::getIOStateArgument(*callerNode),
        &LlvmLambdaOperation::getMemoryStateArgument(*callerNode) });
  const auto callerOutput = callerNode->finalize(callResults);
  jlm::rvsdg::GraphExport::Create(*callerOutput, "caller2");

  // Act
  ConstantArgumentSpecialization specialization;
  StatisticsCollector statisticsCollector;
  specialization.Run(module, statisticsCollector);

  // Assert
  EXPECT_TRUE(argument->IsDead());
  const auto constantOperation = getIntegerConstant(*callee.subregion()->result(0)->origin());
  ASSERT_NE(constantOperation, nullptr);
  EXPECT_EQ(constantOperation->Representation(), -7);
  EXPECT_EQ(constantOperation->Representation().nbits(), 64u);
}

TEST(ConstantArgumentSpecializationTests, DoesNotSpecializeExportedLambda)
{
  using namespace jlm::util;

  // Arrange
  const auto integerType = IntegerType::create(64);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto calleeFunctionType = jlm::rvsdg::FunctionType::Create(
      { integerType, ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });
  const auto callerFunctionType = jlm::rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });

  LlvmRvsdgModule module(FilePath(""), "", "");
  auto & rootRegion = module.Rvsdg().GetRootRegion();

  auto & callee =
      createIdentityLambda(rootRegion, calleeFunctionType, "callee", Linkage::externalLinkage);
  const auto argument = callee.GetFunctionArguments()[0];
  jlm::rvsdg::GraphExport::Create(*callee.output(), "callee");

  createCallerWithConstantArguments(
      rootRegion,
      *callee.output(),
      calleeFunctionType,
      callerFunctionType,
      "caller",
      { 42 });

  // Act
  ConstantArgumentSpecialization specialization;
  StatisticsCollector statisticsCollector;
  specialization.Run(module, statisticsCollector);

  // Assert
  EXPECT_FALSE(argument->IsDead());
  EXPECT_EQ(callee.subregion()->result(0)->origin(), argument);
  EXPECT_EQ(callee.subregion()->numNodes(), 0u);
}

TEST(ConstantArgumentSpecializationTests, DoesNotSpecializeLambdaWithOtherUsers)
{
  using namespace jlm::util;

  // Arrange
  const auto integerType = IntegerType::create(64);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto calleeFunctionType = jlm::rvsdg::FunctionType::Create(
      { integerType, ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });
  const auto callerFunctionType = jlm::rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });

  LlvmRvsdgModule module(FilePath(""), "", "");
  auto & rootRegion = module.Rvsdg().GetRootRegion();

  auto & callee =
      createIdentityLambda(rootRegion, calleeFunctionType, "callee", Linkage::internalLinkage);
  const auto argument = callee.GetFunctionArguments()[0];

  createCallerWithConstantArguments(
      rootRegion,
      *callee.output(),
      calleeFunctionType,
      callerFunctionType,
      "caller",
      { 42 });

  const auto otherUser = jlm::rvsdg::TestOperation::createNode(
      &rootRegion,
      { callee.output() },
      { jlm::rvsdg::TestType::createValueType() });
  jlm::rvsdg::GraphExport::Create(*otherUser->output(0), "other");

  // Act
  ConstantArgumentSpecialization specialization;
  StatisticsCollector statisticsCollector;
  specialization.Run(module, statisticsCollector);

  // Assert
  EXPECT_FALSE(argument->IsDead());
  EXPECT_EQ(callee.subregion()->result(0)->origin(), argument);
  EXPECT_EQ(callee.subregion()->numNodes(), 0u);
}

TEST(ConstantArgumentSpecializationTests, DoesNotSpecializeNonIntegerArgument)
{
  using namespace jlm::util;

  // Arrange
  const auto valueType = jlm::rvsdg::TestType::createValueType();
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto calleeFunctionType = jlm::rvsdg::FunctionType::Create(
      { valueType, ioStateType, memoryStateType },
      { valueType, ioStateType, memoryStateType });
  const auto callerFunctionType = jlm::rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { valueType, ioStateType, memoryStateType });

  LlvmRvsdgModule module(FilePath(""), "", "");
  auto & rootRegion = module.Rvsdg().GetRootRegion();

  auto & callee =
      createIdentityLambda(rootRegion, calleeFunctionType, "callee", Linkage::internalLinkage);
  const auto argument = callee.GetFunctionArguments()[0];

  for (const auto & name : { "caller1", "caller2" })
  {
    auto callerNode = jlm::rvsdg::LambdaNode::Create(
        rootRegion,
        LlvmLambdaOperation::Create(callerFunctionType, name, Linkage::internalLinkage));
    const auto calleeContextVar = callerNode->AddContextVar(*callee.output()).inner;
    const auto callArgument =
        jlm::rvsdg::TestOperation::createNode(callerNode->subregion(), {}, { valueType });
    const auto callResults = CallOperation::Create(
        calleeContextVar,
        calleeFunctionType,
        { callArgument->output(0),
          &LlvmLambdaOperation::getIOStateArgument(*callerNode),
          &LlvmLambdaOperation::getMemoryStateArgument(*callerNode) });
    const auto callerOutput = callerNode->finalize(callResults);
    jlm::rvsdg::GraphExport::Create(*callerOutput, name);
  }

  // Act
  ConstantArgumentSpecialization specialization;
  StatisticsCollector statisticsCollector;
  specialization.Run(module, statisticsCollector);

  // Assert
  EXPECT_FALSE(argument->IsDead());
  EXPECT_EQ(callee.subregion()->result(0)->origin(), argument);
  EXPECT_EQ(callee.subregion()->numNodes(), 0u);
}

TEST(ConstantArgumentSpecializationTests, PropagatesConstantsThroughCallChain)
{
  using namespace jlm::util;

  // Arrange
  const auto integerType = IntegerType::create(64);
  const auto ioStateType = IOStateType::Create();
  const auto memoryStateType = MemoryStateType::Create();
  const auto calleeFunctionType = jlm::rvsdg::FunctionType::Create(
      { integerType, ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });
  const auto callerFunctionType = jlm::rvsdg::FunctionType::Create(
      { ioStateType, memoryStateType },
      { integerType, ioStateType, memoryStateType });

  LlvmRvsdgModule module(FilePath(""), "", "");
  auto & rootRegion = module.Rvsdg().GetRootRegion();

  // Define the innermost function first so that it is visited before its caller.
  auto & inner =
      createIdentityLambda(rootRegion, calleeFunctionType, "inner", Linkage::internalLinkage);
  const auto innerArgument = inner.GetFunctionArguments()[0];

  auto outerNode = jlm::rvsdg::LambdaNode::Create(
      rootRegion,
      LlvmLambdaOperation::Create(calleeFunctionType, "outer", Linkage::internalLinkage));
  const auto innerContextVar = outerNode->AddContextVar(*inner.output()).inner;
  const auto innerCallResults = CallOperation::Create(
      innerContextVar,
      calleeFunctionType,
      { outerNode->GetFunctionArguments()[0],
        &LlvmLambdaOperation::getIOStateArgument(*outerNode),
        &LlvmLambdaOperation::getMemoryStateArgument(*outerNode) });
  const auto outerOutput = outerNode->finalize(innerCallResults);
  const auto outerArgument = outerNode->GetFunctionArguments()[0];

  createCallerWithConstantArguments(
      rootRegion,
      *outerOutput,
      calleeFunctionType,
      callerFunctionType,
      "caller1",
      { 10 });
  createCallerWithConstantArguments(
      rootRegion,
      *outerOutput,
      calleeFunctionType,
      callerFunctionType,
      "caller2",
      { 10 });

  // Act
  ConstantArgumentSpecialization specialization;
  StatisticsCollector statisticsCollector;
  specialization.Run(module, statisticsCollector);

  // Assert
  EXPECT_TRUE(outerArgument->IsDead());
  EXPECT_TRUE(innerArgument->IsDead());

  const auto constantOperation = getIntegerConstant(*inner.subregion()->result(0)->origin());
  ASSERT_NE(constantOperation, nullptr);
  EXPECT_EQ(constantOperation->Representation(), 10);
}
