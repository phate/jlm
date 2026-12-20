/*
 * Copyright 2024 Louis Maurin <louis7maurin@gmail.com>
 * Copyright 2024 Magnus Själander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/mlir/frontend/MlirToJlmConverter.hpp>
#include <jlm/rvsdg/traverser.hpp>

#include <jlm/rvsdg/view.hpp>

TEST(MlirToJlmConverterTests, TestLambda)
{
  {
    using namespace mlir::rvsdg;
    using namespace mlir::jlm;

    // Setup MLIR Context and load dialects
    std::cout << "Creating MLIR context" << std::endl;
    auto context = std::make_unique<mlir::MLIRContext>();
    context->getOrLoadDialect<RVSDGDialect>();
    context->getOrLoadDialect<JLMDialect>();
    context->getOrLoadDialect<mlir::arith::ArithDialect>();
    context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
    auto Builder_ = std::make_unique<mlir::OpBuilder>(context.get());

    auto omega = Builder_->create<OmegaNode>(Builder_->getUnknownLoc());
    auto & omegaRegion = omega.getRegion();
    auto * omegaBlock = new mlir::Block;
    omegaRegion.push_back(omegaBlock);

    // Handle function arguments
    std::cout << "Creating function arguments" << std::endl;
    ::llvm::SmallVector<mlir::Type> arguments;
    arguments.push_back(Builder_->getType<IOStateEdgeType>());
    arguments.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef argumentsArray(arguments);

    // Handle function results
    std::cout << "Creating function results" << std::endl;
    ::llvm::SmallVector<mlir::Type> results;
    results.push_back(Builder_->getIntegerType(32));
    results.push_back(Builder_->getType<IOStateEdgeType>());
    results.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef resultsArray(results);

    // Add function attributes
    std::cout << "Creating function attributes" << std::endl;
    ::llvm::SmallVector<mlir::NamedAttribute> attributes;
    auto attributeName = Builder_->getStringAttr("sym_name");
    auto attributeValue = Builder_->getStringAttr("test");
    auto symbolName = Builder_->getNamedAttr(attributeName, attributeValue);
    attributes.push_back(symbolName);
    auto linkageName = Builder_->getStringAttr("linkage");
    auto linkageValue = Builder_->getStringAttr("external_linkage");
    auto linkage = Builder_->getNamedAttr(linkageName, linkageValue);
    attributes.push_back(linkage);
    ::llvm::ArrayRef<::mlir::NamedAttribute> attributesRef(attributes);

    // Add inputs to the function
    ::llvm::SmallVector<mlir::Value> inputs;

    // Create the lambda node and add it to the region/block it resides in
    std::cout << "Creating LambdaNode" << std::endl;
    auto lambda = Builder_->create<LambdaNode>(
        Builder_->getUnknownLoc(),
        Builder_->getType<mlir::FunctionType>(arguments, results),
        inputs,
        attributesRef);
    omegaBlock->push_back(lambda);
    auto & lambdaRegion = lambda.getRegion();
    auto * lambdaBlock = new mlir::Block;
    lambdaRegion.push_back(lambdaBlock);

    // Add arguments to the region
    std::cout << "Adding arguments to the region" << std::endl;
    lambdaBlock->addArgument(Builder_->getType<IOStateEdgeType>(), Builder_->getUnknownLoc());
    lambdaBlock->addArgument(Builder_->getType<MemStateEdgeType>(), Builder_->getUnknownLoc());

    auto constOp = Builder_->create<mlir::arith::ConstantIntOp>(Builder_->getUnknownLoc(), 1, 32);
    lambdaBlock->push_back(constOp);

    ::llvm::SmallVector<mlir::Value> regionResults;
    regionResults.push_back(constOp);
    regionResults.push_back(lambdaBlock->getArgument(0));
    regionResults.push_back(lambdaBlock->getArgument(1));

    // Handle the result of the lambda
    std::cout << "Creating LambdaResult" << std::endl;
    auto lambdaResult = Builder_->create<LambdaResult>(Builder_->getUnknownLoc(), regionResults);
    lambdaBlock->push_back(lambdaResult);

    // Handle the result of the omega
    std::cout << "Creating OmegaResult" << std::endl;
    ::llvm::SmallVector<mlir::Value> omegaRegionResults;
    omegaRegionResults.push_back(lambda.getResult());
    ::llvm::SmallVector<mlir::Type> omegaResultTypes;
    omegaResultTypes.push_back(lambda.getResult().getType());

    // Create exportNames ArrayAttr
    ::llvm::SmallVector<::mlir::Attribute> exportNamesList;
    exportNamesList.push_back(Builder_->getStringAttr("test"));
    auto exportNamesAttr = ::mlir::ArrayAttr::get(Builder_->getContext(), exportNamesList);
    ::llvm::SmallVector<::mlir::NamedAttribute> namedAttrs;
    namedAttrs.push_back({ Builder_->getStringAttr("exportNames"), exportNamesAttr });

    auto omegaResult = Builder_->create<OmegaResult>(
        Builder_->getUnknownLoc(),
        omegaResultTypes,
        omegaRegionResults,
        namedAttrs);
    omegaBlock->push_back(omegaResult);

    std::unique_ptr<mlir::Block> rootBlock = std::make_unique<mlir::Block>();
    rootBlock->push_back(omega);

    // Convert the MLIR to RVSDG and check the result
    std::cout << "Converting MLIR to RVSDG" << std::endl;
    auto rvsdgModule = jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock);
    auto region = &rvsdgModule->Rvsdg().GetRootRegion();
    {
      using namespace jlm::rvsdg;
      std::cout << "Checking the result" << std::endl;

      EXPECT_EQ(region->numNodes(), 1u);
      auto convertedLambda =
          jlm::util::assertedCast<jlm::rvsdg::LambdaNode>(region->Nodes().begin().ptr());
      EXPECT_TRUE(is<jlm::llvm::LlvmLambdaOperation>(convertedLambda->GetOperation()));

      EXPECT_EQ(convertedLambda->subregion()->numNodes(), 2u);
      EXPECT_TRUE(is<jlm::llvm::IntegerConstantOperation>(
          convertedLambda->subregion()->Nodes().begin().ptr()));
    }
  }
}

/** \brief TestICmpIntegerOperands
 *
 * LLVM IR compares integers and pointers with the same icmp instruction, so an llvm.icmp with
 * integer operands is the dialect's canonical integer comparison. The frontend must route on the
 * operand type and convert it to the integer comparison operation rather than assume it compares
 * pointers.
 */
template<typename ComparisonOperation>
static void
RunICmpIntegerOperandsTest(::mlir::LLVM::ICmpPredicate predicate)
{
  using namespace mlir::rvsdg;
  using namespace mlir::jlm;

  auto context = std::make_unique<mlir::MLIRContext>();
  context->getOrLoadDialect<RVSDGDialect>();
  context->getOrLoadDialect<JLMDialect>();
  context->getOrLoadDialect<mlir::arith::ArithDialect>();
  context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  auto Builder_ = std::make_unique<mlir::OpBuilder>(context.get());

  auto omega = Builder_->create<OmegaNode>(Builder_->getUnknownLoc());
  auto & omegaRegion = omega.getRegion();
  auto * omegaBlock = new mlir::Block;
  omegaRegion.push_back(omegaBlock);

  ::llvm::SmallVector<mlir::Type> arguments;
  arguments.push_back(Builder_->getIntegerType(32));
  arguments.push_back(Builder_->getIntegerType(32));
  arguments.push_back(Builder_->getType<IOStateEdgeType>());
  arguments.push_back(Builder_->getType<MemStateEdgeType>());

  ::llvm::SmallVector<mlir::Type> results;
  results.push_back(Builder_->getI1Type());
  results.push_back(Builder_->getType<IOStateEdgeType>());
  results.push_back(Builder_->getType<MemStateEdgeType>());

  ::llvm::SmallVector<mlir::NamedAttribute> attributes;
  attributes.push_back(
      Builder_->getNamedAttr(Builder_->getStringAttr("sym_name"), Builder_->getStringAttr("test")));
  attributes.push_back(Builder_->getNamedAttr(
      Builder_->getStringAttr("linkage"),
      Builder_->getStringAttr("external_linkage")));
  ::llvm::ArrayRef attributesRef(attributes);

  ::llvm::SmallVector<mlir::Value> inputs;
  auto lambda = Builder_->create<LambdaNode>(
      Builder_->getUnknownLoc(),
      Builder_->getType<mlir::FunctionType>(arguments, results),
      inputs,
      attributesRef);
  omegaBlock->push_back(lambda);
  auto & lambdaRegion = lambda.getRegion();
  auto * lambdaBlock = new mlir::Block;
  lambdaRegion.push_back(lambdaBlock);

  auto lhs = lambdaBlock->addArgument(Builder_->getIntegerType(32), Builder_->getUnknownLoc());
  auto rhs = lambdaBlock->addArgument(Builder_->getIntegerType(32), Builder_->getUnknownLoc());
  lambdaBlock->addArgument(Builder_->getType<IOStateEdgeType>(), Builder_->getUnknownLoc());
  lambdaBlock->addArgument(Builder_->getType<MemStateEdgeType>(), Builder_->getUnknownLoc());

  auto icmpOp =
      Builder_->create<mlir::LLVM::ICmpOp>(Builder_->getUnknownLoc(), predicate, lhs, rhs);
  lambdaBlock->push_back(icmpOp);

  ::llvm::SmallVector<mlir::Value> regionResults;
  regionResults.push_back(icmpOp.getResult());
  regionResults.push_back(lambdaBlock->getArgument(2));
  regionResults.push_back(lambdaBlock->getArgument(3));
  auto lambdaResult = Builder_->create<LambdaResult>(Builder_->getUnknownLoc(), regionResults);
  lambdaBlock->push_back(lambdaResult);

  ::llvm::SmallVector<mlir::Value> omegaRegionResults;
  omegaRegionResults.push_back(lambda.getResult());
  ::llvm::SmallVector<mlir::Type> omegaResultTypes;
  omegaResultTypes.push_back(lambda.getResult().getType());
  ::llvm::SmallVector<::mlir::Attribute> exportNamesList;
  exportNamesList.push_back(Builder_->getStringAttr("test"));
  auto exportNamesAttr = ::mlir::ArrayAttr::get(Builder_->getContext(), exportNamesList);
  ::llvm::SmallVector<::mlir::NamedAttribute> namedAttrs;
  namedAttrs.push_back({ Builder_->getStringAttr("exportNames"), exportNamesAttr });
  auto omegaResult = Builder_->create<OmegaResult>(
      Builder_->getUnknownLoc(),
      omegaResultTypes,
      omegaRegionResults,
      namedAttrs);
  omegaBlock->push_back(omegaResult);

  std::unique_ptr<mlir::Block> rootBlock = std::make_unique<mlir::Block>();
  rootBlock->push_back(omega);

  auto rvsdgModule = jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock);
  auto region = &rvsdgModule->Rvsdg().GetRootRegion();
  {
    using namespace jlm::rvsdg;

    EXPECT_EQ(region->numNodes(), 1u);
    auto convertedLambda =
        jlm::util::assertedCast<jlm::rvsdg::LambdaNode>(region->Nodes().begin().ptr());
    EXPECT_TRUE(is<jlm::llvm::LlvmLambdaOperation>(convertedLambda->GetOperation()));

    // The icmp must convert to an integer comparison and bridge its result to the MLIR bit type.
    EXPECT_EQ(convertedLambda->subregion()->numNodes(), 4u);
    auto compareNode = std::find_if(
        convertedLambda->subregion()->Nodes().begin(),
        convertedLambda->subregion()->Nodes().end(),
        [](const auto & node)
        {
          return is<ComparisonOperation>(node.GetOperation());
        });
    ASSERT_NE(compareNode, convertedLambda->subregion()->Nodes().end());

    auto resultNode =
        TryGetOwnerNode<SimpleNode>(*convertedLambda->subregion()->result(0)->origin());
    ASSERT_NE(resultNode, nullptr);
    EXPECT_TRUE(is<jlm::llvm::IntegerToBitTypeOperation>(resultNode->GetOperation()));
    EXPECT_TRUE(is<BitType>(resultNode->output(0)->Type()));
  }
}

TEST(MlirToJlmConverterTests, TestICmpIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerEqOperation>(::mlir::LLVM::ICmpPredicate::eq);
}

TEST(MlirToJlmConverterTests, TestICmpNotEqualIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerNeOperation>(::mlir::LLVM::ICmpPredicate::ne);
}

TEST(MlirToJlmConverterTests, TestICmpSignedGreaterOrEqualIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerSgeOperation>(::mlir::LLVM::ICmpPredicate::sge);
}

TEST(MlirToJlmConverterTests, TestICmpSignedGreaterIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerSgtOperation>(::mlir::LLVM::ICmpPredicate::sgt);
}

TEST(MlirToJlmConverterTests, TestICmpSignedLessOrEqualIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerSleOperation>(::mlir::LLVM::ICmpPredicate::sle);
}

TEST(MlirToJlmConverterTests, TestICmpSignedLessIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerSltOperation>(::mlir::LLVM::ICmpPredicate::slt);
}

TEST(MlirToJlmConverterTests, TestICmpUnsignedGreaterOrEqualIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerUgeOperation>(::mlir::LLVM::ICmpPredicate::uge);
}

TEST(MlirToJlmConverterTests, TestICmpUnsignedGreaterIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerUgtOperation>(::mlir::LLVM::ICmpPredicate::ugt);
}

TEST(MlirToJlmConverterTests, TestICmpUnsignedLessOrEqualIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerUleOperation>(::mlir::LLVM::ICmpPredicate::ule);
}

TEST(MlirToJlmConverterTests, TestICmpUnsignedLessIntegerOperands)
{
  RunICmpIntegerOperandsTest<jlm::llvm::IntegerUltOperation>(::mlir::LLVM::ICmpPredicate::ult);
}

/** \brief TestDivOperation
 *
 * This test is similar to TestLambda, but it adds a division operation to the
 * lambda block and do a graph traversal.
 * This function is similar to the TestAddOperation function in the backend tests.
 */
TEST(MlirToJlmConverterTests, TestDivOperation)
{
  {
    using namespace mlir::rvsdg;
    using namespace mlir::jlm;

    // Setup MLIR Context and load dialects
    std::cout << "Creating MLIR context" << std::endl;
    auto context = std::make_unique<mlir::MLIRContext>();
    context->getOrLoadDialect<RVSDGDialect>();
    context->getOrLoadDialect<JLMDialect>();
    context->getOrLoadDialect<mlir::arith::ArithDialect>();
    context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
    auto Builder_ = std::make_unique<mlir::OpBuilder>(context.get());

    auto omega = Builder_->create<OmegaNode>(Builder_->getUnknownLoc());
    auto & omegaRegion = omega.getRegion();
    auto * omegaBlock = new mlir::Block;
    omegaRegion.push_back(omegaBlock);

    // Handle function arguments
    std::cout << "Creating function arguments" << std::endl;
    ::llvm::SmallVector<mlir::Type> arguments;
    arguments.push_back(Builder_->getIntegerType(32));
    arguments.push_back(Builder_->getType<IOStateEdgeType>());
    arguments.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef argumentsArray(arguments);

    // Handle function results
    std::cout << "Creating function results" << std::endl;
    ::llvm::SmallVector<mlir::Type> results;
    results.push_back(Builder_->getIntegerType(32));
    results.push_back(Builder_->getType<IOStateEdgeType>());
    results.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef resultsArray(results);

    // Add function attributes
    std::cout << "Creating function attributes" << std::endl;
    ::llvm::SmallVector<mlir::NamedAttribute> attributes;
    auto attributeName = Builder_->getStringAttr("sym_name");
    auto attributeValue = Builder_->getStringAttr("test");
    auto symbolName = Builder_->getNamedAttr(attributeName, attributeValue);
    attributes.push_back(symbolName);
    auto linkageName = Builder_->getStringAttr("linkage");
    auto linkageValue = Builder_->getStringAttr("external_linkage");
    auto linkage = Builder_->getNamedAttr(linkageName, linkageValue);
    attributes.push_back(linkage);
    ::llvm::ArrayRef<::mlir::NamedAttribute> attributesRef(attributes);

    // Add inputs to the function
    ::llvm::SmallVector<mlir::Value> inputs;

    // Create the lambda node and add it to the region/block it resides in
    std::cout << "Creating LambdaNode" << std::endl;
    auto lambda = Builder_->create<LambdaNode>(
        Builder_->getUnknownLoc(),
        Builder_->getType<mlir::FunctionType>(arguments, results),
        inputs,
        attributesRef);
    omegaBlock->push_back(lambda);
    auto & lambdaRegion = lambda.getRegion();
    auto * lambdaBlock = new mlir::Block;
    lambdaRegion.push_back(lambdaBlock);

    // Add arguments to the region
    std::cout << "Adding arguments to the region" << std::endl;
    lambdaBlock->addArgument(Builder_->getIntegerType(32), Builder_->getUnknownLoc());
    lambdaBlock->addArgument(Builder_->getType<IOStateEdgeType>(), Builder_->getUnknownLoc());
    lambdaBlock->addArgument(Builder_->getType<MemStateEdgeType>(), Builder_->getUnknownLoc());

    // ConstOp1 is not connected to anything
    auto constOp1 = Builder_->create<mlir::arith::ConstantIntOp>(Builder_->getUnknownLoc(), 20, 32);
    lambdaBlock->push_back(constOp1);

    // ConstOp2 is connected as second argument of the divide operation
    auto constOp2 = Builder_->create<mlir::arith::ConstantIntOp>(Builder_->getUnknownLoc(), 5, 32);
    lambdaBlock->push_back(constOp2);

    // lambdaBlock->getArguments();
    for (unsigned int i = 0; i < lambdaBlock->getNumArguments(); ++i)
    {
      auto arg = lambdaBlock->getArgument(i);
      if (arg.getType().isa<IOStateEdgeType>())
      {
        std::cout << "Argument " << i << " is an IOStateEdgeType" << std::endl;
      }
      else if (arg.getType().isa<MemStateEdgeType>())
      {
        std::cout << "Argument " << i << " is a MemStateEdgeType" << std::endl;
      }
      else if (arg.getType().isa<mlir::IntegerType>())
      {
        std::cout << "Argument " << i << " is an IntegerType" << std::endl;
      }
    }

    //! The divide op has to be connected to a lambda block argument and not only to constants
    //! because the rvsdg Builder_ has a constant propagation pass
    auto divideOp = Builder_->create<mlir::arith::DivUIOp>(
        Builder_->getUnknownLoc(),
        lambdaBlock->getArgument(0),
        constOp2);
    lambdaBlock->push_back(divideOp);

    ::llvm::SmallVector<mlir::Value> regionResults;
    regionResults.push_back(divideOp->getResult(0));
    regionResults.push_back(lambdaBlock->getArgument(1));
    regionResults.push_back(lambdaBlock->getArgument(2));

    // Handle the result of the lambda
    std::cout << "Creating LambdaResult" << std::endl;
    auto lambdaResult = Builder_->create<LambdaResult>(Builder_->getUnknownLoc(), regionResults);
    lambdaBlock->push_back(lambdaResult);

    // Handle the result of the omega
    std::cout << "Creating OmegaResult" << std::endl;
    ::llvm::SmallVector<mlir::Value> omegaRegionResults;
    omegaRegionResults.push_back(lambda.getResult());
    ::llvm::SmallVector<mlir::Type> omegaResultTypes;
    omegaResultTypes.push_back(lambda.getResult().getType());

    // Create exportNames ArrayAttr
    ::llvm::SmallVector<::mlir::Attribute> exportNamesList;
    exportNamesList.push_back(Builder_->getStringAttr("test"));
    auto exportNamesAttr = ::mlir::ArrayAttr::get(Builder_->getContext(), exportNamesList);
    ::llvm::SmallVector<::mlir::NamedAttribute> namedAttrs;
    namedAttrs.push_back({ Builder_->getStringAttr("exportNames"), exportNamesAttr });

    auto omegaResult = Builder_->create<OmegaResult>(
        Builder_->getUnknownLoc(),
        omegaResultTypes,
        omegaRegionResults,
        namedAttrs);
    omegaBlock->push_back(omegaResult);

    std::unique_ptr<mlir::Block> rootBlock = std::make_unique<mlir::Block>();
    rootBlock->push_back(omega);

    // Convert the MLIR to RVSDG and check the result
    std::cout << "Converting MLIR to RVSDG" << std::endl;
    auto rvsdgModule = jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock);
    auto region = &rvsdgModule->Rvsdg().GetRootRegion();

    jlm::rvsdg::view(region, stdout);

    {
      using namespace jlm::rvsdg;

      EXPECT_EQ(region->numNodes(), 1u);

      // Get the lambda block
      auto convertedLambda =
          jlm::util::assertedCast<jlm::rvsdg::LambdaNode>(region->Nodes().begin().ptr());
      EXPECT_TRUE(is<jlm::llvm::LlvmLambdaOperation>(convertedLambda));

      // 2 Constants + 2 IntegerToBitTypeOps + 2 BitToIntegerTypeOps + DivUIOp + result conversion
      EXPECT_EQ(convertedLambda->subregion()->numNodes(), 8u);

      // Traverse the rvsgd graph upwards to check connections
      NodeOutput * lambdaResultOriginNodeOutput =
          dynamic_cast<jlm::rvsdg::NodeOutput *>(convertedLambda->subregion()->result(0)->origin());
      EXPECT_NE(lambdaResultOriginNodeOutput, nullptr);
      Node * resultConversionNode = lambdaResultOriginNodeOutput->node();
      EXPECT_TRUE(is<jlm::llvm::IntegerToBitTypeOperation>(resultConversionNode->GetOperation()));
      Node * lambdaResultOriginNode =
          dynamic_cast<jlm::rvsdg::NodeOutput *>(resultConversionNode->input(0)->origin())->node();
      EXPECT_TRUE(is<jlm::llvm::IntegerUDivOperation>(lambdaResultOriginNode->GetOperation()));
      EXPECT_EQ(lambdaResultOriginNode->ninputs(), 2u);

      // Check first input
      auto DivInput0Conversion = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *lambdaResultOriginNode->input(0)->origin());
      ASSERT_NE(DivInput0Conversion, nullptr);
      ASSERT_TRUE(is<jlm::llvm::BitToIntegerTypeOperation>(DivInput0Conversion->GetOperation()));
      EXPECT_TRUE(is<const jlm::llvm::IntegerType>(DivInput0Conversion->output(0)->Type()));
      EXPECT_EQ(
          std::dynamic_pointer_cast<const jlm::llvm::IntegerType>(
              DivInput0Conversion->output(0)->Type())
              ->numBits(),
          32u);

      // Check second input
      auto DivInput1Conversion = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *lambdaResultOriginNode->input(1)->origin());
      ASSERT_NE(DivInput1Conversion, nullptr);
      ASSERT_TRUE(is<jlm::llvm::BitToIntegerTypeOperation>(DivInput1Conversion->GetOperation()));
      auto DivInput1BitConversion = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *DivInput1Conversion->input(0)->origin());
      ASSERT_NE(DivInput1BitConversion, nullptr);
      ASSERT_TRUE(is<jlm::llvm::IntegerToBitTypeOperation>(DivInput1BitConversion->GetOperation()));
      EXPECT_TRUE(is<const jlm::rvsdg::BitType>(DivInput1BitConversion->output(0)->Type()));
      EXPECT_EQ(
          std::dynamic_pointer_cast<const jlm::llvm::IntegerType>(
              DivInput1Conversion->output(0)->Type())
              ->numBits(),
          32u);

      auto DivInput1Node = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *DivInput1BitConversion->input(0)->origin());
      ASSERT_NE(DivInput1Node, nullptr);
      ASSERT_TRUE(is<jlm::llvm::IntegerConstantOperation>(DivInput1Node->GetOperation()));
      auto DivInput1Constant =
          dynamic_cast<const jlm::llvm::IntegerConstantOperation *>(&DivInput1Node->GetOperation());
      ASSERT_NE(DivInput1Constant, nullptr);
      EXPECT_EQ(DivInput1Constant->Representation().to_int(), 5u);
      EXPECT_TRUE(is<const jlm::llvm::IntegerType>(DivInput1Constant->result(0)));
      EXPECT_EQ(
          std::dynamic_pointer_cast<const jlm::llvm::IntegerType>(DivInput1Constant->result(0))
              ->numBits(),
          32u);
    }
  }
}

/** \brief TestCompZeroExt
 *
 * This test is similar to TestLambda, but it adds an add operation, a comparison operation and a
 * zero extension operation to the lambda block and do a graph traversal check. This function is
 * similar to the TestComZeroExt function in the backend tests.
 *
 */
TEST(MlirToJlmConverterTests, TestCompZeroExt)
{
  {
    using namespace mlir::rvsdg;
    using namespace mlir::jlm;

    // Setup MLIR Context and load dialects
    std::cout << "Creating MLIR context" << std::endl;
    auto context = std::make_unique<mlir::MLIRContext>();
    context->getOrLoadDialect<RVSDGDialect>();
    context->getOrLoadDialect<JLMDialect>();
    context->getOrLoadDialect<mlir::arith::ArithDialect>();
    context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
    auto Builder_ = std::make_unique<mlir::OpBuilder>(context.get());

    auto omega = Builder_->create<OmegaNode>(Builder_->getUnknownLoc());
    auto & omegaRegion = omega.getRegion();
    auto * omegaBlock = new mlir::Block;
    omegaRegion.push_back(omegaBlock);

    // Handle function arguments
    std::cout << "Creating function arguments" << std::endl;
    ::llvm::SmallVector<mlir::Type> arguments;
    arguments.push_back(Builder_->getIntegerType(32));
    arguments.push_back(Builder_->getType<IOStateEdgeType>());
    arguments.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef argumentsArray(arguments);

    // Handle function results
    std::cout << "Creating function results" << std::endl;
    ::llvm::SmallVector<mlir::Type> results;
    results.push_back(Builder_->getIntegerType(32));
    results.push_back(Builder_->getType<IOStateEdgeType>());
    results.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef resultsArray(results);

    // Add function attributes
    std::cout << "Creating function attributes" << std::endl;
    ::llvm::SmallVector<mlir::NamedAttribute> attributes;
    auto attributeName = Builder_->getStringAttr("sym_name");
    auto attributeValue = Builder_->getStringAttr("test");
    auto symbolName = Builder_->getNamedAttr(attributeName, attributeValue);
    attributes.push_back(symbolName);
    auto linkageName = Builder_->getStringAttr("linkage");
    auto linkageValue = Builder_->getStringAttr("external_linkage");
    auto linkage = Builder_->getNamedAttr(linkageName, linkageValue);
    attributes.push_back(linkage);
    ::llvm::ArrayRef<::mlir::NamedAttribute> attributesRef(attributes);

    // Add inputs to the function
    ::llvm::SmallVector<mlir::Value> inputs;

    // Create the lambda node and add it to the region/block it resides in
    std::cout << "Creating LambdaNode" << std::endl;
    auto lambda = Builder_->create<LambdaNode>(
        Builder_->getUnknownLoc(),
        Builder_->getType<mlir::FunctionType>(arguments, results),
        inputs,
        attributesRef);
    omegaBlock->push_back(lambda);
    auto & lambdaRegion = lambda.getRegion();
    auto * lambdaBlock = new mlir::Block;
    lambdaRegion.push_back(lambdaBlock);

    // Add arguments to the region
    std::cout << "Adding arguments to the region" << std::endl;
    lambdaBlock->addArgument(Builder_->getIntegerType(32), Builder_->getUnknownLoc());
    lambdaBlock->addArgument(Builder_->getType<IOStateEdgeType>(), Builder_->getUnknownLoc());
    lambdaBlock->addArgument(Builder_->getType<MemStateEdgeType>(), Builder_->getUnknownLoc());

    // ConstOp1 is connected to the second argument of the add operation
    auto constOp1 = Builder_->create<mlir::arith::ConstantIntOp>(Builder_->getUnknownLoc(), 20, 32);
    lambdaBlock->push_back(constOp1);

    // ConstOp2 is connected as second argument of the compare operation
    auto constOp2 = Builder_->create<mlir::arith::ConstantIntOp>(Builder_->getUnknownLoc(), 5, 32);
    lambdaBlock->push_back(constOp2);

    //! The divide op has to be connected to a lambda block argument and not only to constants
    //! because the rvsdg Builder_ has a constant propagation pass
    auto AddOp = Builder_->create<mlir::arith::AddIOp>(
        Builder_->getUnknownLoc(),
        lambdaBlock->getArgument(0),
        constOp1);
    lambdaBlock->push_back(AddOp);

    auto compOp = Builder_->create<mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        mlir::arith::CmpIPredicate::eq,
        AddOp.getResult(),
        constOp2);
    lambdaBlock->push_back(compOp);

    auto zeroExtOp = Builder_->create<mlir::arith::ExtUIOp>(
        Builder_->getUnknownLoc(),
        Builder_->getIntegerType(32),
        compOp.getResult());
    lambdaBlock->push_back(zeroExtOp);

    // Handle the result of the lambda
    ::llvm::SmallVector<mlir::Value> regionResults;
    regionResults.push_back(zeroExtOp->getResult(0));
    regionResults.push_back(lambdaBlock->getArgument(1));
    regionResults.push_back(lambdaBlock->getArgument(2));
    std::cout << "Creating LambdaResult" << std::endl;
    auto lambdaResult = Builder_->create<LambdaResult>(Builder_->getUnknownLoc(), regionResults);
    lambdaBlock->push_back(lambdaResult);

    // Handle the result of the omega
    std::cout << "Creating OmegaResult" << std::endl;
    ::llvm::SmallVector<mlir::Value> omegaRegionResults;
    omegaRegionResults.push_back(lambda.getResult());
    ::llvm::SmallVector<mlir::Type> omegaResultTypes;
    omegaResultTypes.push_back(lambda.getResult().getType());

    // Create exportNames ArrayAttr
    ::llvm::SmallVector<::mlir::Attribute> exportNamesList;
    exportNamesList.push_back(Builder_->getStringAttr("test"));
    auto exportNamesAttr = ::mlir::ArrayAttr::get(Builder_->getContext(), exportNamesList);
    ::llvm::SmallVector<::mlir::NamedAttribute> namedAttrs;
    namedAttrs.push_back({ Builder_->getStringAttr("exportNames"), exportNamesAttr });

    auto omegaResult = Builder_->create<OmegaResult>(
        Builder_->getUnknownLoc(),
        omegaResultTypes,
        omegaRegionResults,
        namedAttrs);
    omegaBlock->push_back(omegaResult);

    std::unique_ptr<mlir::Block> rootBlock = std::make_unique<mlir::Block>();
    rootBlock->push_back(omega);

    // Convert the MLIR to RVSDG and check the result
    std::cout << "Converting MLIR to RVSDG" << std::endl;
    auto rvsdgModule = jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock);
    auto region = &rvsdgModule->Rvsdg().GetRootRegion();

    {
      using namespace jlm::rvsdg;

      std::cout << "Checking the result" << std::endl;

      EXPECT_EQ(region->numNodes(), 1u);

      // Get the lambda block
      auto convertedLambda =
          jlm::util::assertedCast<jlm::rvsdg::LambdaNode>(region->Nodes().begin().ptr());
      EXPECT_TRUE(is<jlm::llvm::LlvmLambdaOperation>(convertedLambda));

      // 2 Constants + AddOp + CompOp + ZeroExtOp and the conversion nodes around integer
      // operations.
      EXPECT_EQ(convertedLambda->subregion()->numNodes(), 15u);

      // Traverse the rvsgd graph upwards to check connections
      std::cout << "Testing lambdaResultOriginNodeOuput\n";
      auto ZExtResultConversionNode = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *convertedLambda->subregion()->result(0)->origin());
      ASSERT_NE(ZExtResultConversionNode, nullptr);
      EXPECT_TRUE(
          is<jlm::llvm::IntegerToBitTypeOperation>(ZExtResultConversionNode->GetOperation()));
      auto ZExtNode = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *ZExtResultConversionNode->input(0)->origin());
      ASSERT_NE(ZExtNode, nullptr);
      EXPECT_TRUE(is<jlm::llvm::ZExtOperation>(ZExtNode->GetOperation()));
      EXPECT_EQ(ZExtNode->ninputs(), 1u);

      // Check ZExt
      auto ZExtOp = dynamic_cast<const jlm::llvm::ZExtOperation *>(&ZExtNode->GetOperation());
      EXPECT_EQ(ZExtOp->nsrcbits(), 1u);
      EXPECT_EQ(ZExtOp->ndstbits(), 32u);

      // Check ZExt input
      std::cout << "Testing input 0\n";
      auto BitToIntegerNode =
          jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(*ZExtNode->input(0)->origin());
      ASSERT_NE(BitToIntegerNode, nullptr);
      EXPECT_TRUE(is<jlm::llvm::BitToIntegerTypeOperation>(BitToIntegerNode->GetOperation()));

      auto IntegerToBitNode = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *BitToIntegerNode->input(0)->origin());
      ASSERT_NE(IntegerToBitNode, nullptr);
      EXPECT_TRUE(is<jlm::llvm::IntegerToBitTypeOperation>(IntegerToBitNode->GetOperation()));

      auto BitEqNode = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *IntegerToBitNode->input(0)->origin());
      ASSERT_NE(BitEqNode, nullptr);
      EXPECT_TRUE(is<jlm::llvm::IntegerEqOperation>(BitEqNode->GetOperation()));

      // Check BitEq
      auto comparisonResultType = BitEqNode->GetOperation().result(0);
      EXPECT_TRUE(is<const jlm::llvm::IntegerType>(comparisonResultType));
      EXPECT_EQ(
          jlm::util::assertedCast<const jlm::llvm::IntegerType>(comparisonResultType.get())
              ->numBits(),
          1u);
      EXPECT_EQ(BitEqNode->ninputs(), 2u);

      // Check BitEq input 0
      auto BitToIntegerNode1 =
          jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(*BitEqNode->input(0)->origin());
      ASSERT_NE(BitToIntegerNode1, nullptr);
      EXPECT_TRUE(is<jlm::llvm::BitToIntegerTypeOperation>(BitToIntegerNode1->GetOperation()));
      auto AddNode = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *BitToIntegerNode1->input(0)->origin());
      ASSERT_NE(AddNode, nullptr);
      ASSERT_TRUE(is<jlm::llvm::IntegerToBitTypeOperation>(AddNode->GetOperation()));
      AddNode = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(*AddNode->input(0)->origin());
      ASSERT_NE(AddNode, nullptr);
      EXPECT_TRUE(is<jlm::llvm::IntegerAddOperation>(AddNode->GetOperation()));
      EXPECT_EQ(AddNode->ninputs(), 2u);

      // Check BitEq input 1
      auto BitToIntegerNode2 =
          jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(*BitEqNode->input(1)->origin());
      ASSERT_NE(BitToIntegerNode2, nullptr);
      EXPECT_TRUE(is<jlm::llvm::BitToIntegerTypeOperation>(BitToIntegerNode2->GetOperation()));
      auto Const2ConversionNode = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *BitToIntegerNode2->input(0)->origin());
      ASSERT_NE(Const2ConversionNode, nullptr);
      ASSERT_TRUE(is<jlm::llvm::IntegerToBitTypeOperation>(Const2ConversionNode->GetOperation()));
      auto Const2Node = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *Const2ConversionNode->input(0)->origin());
      ASSERT_NE(Const2Node, nullptr);
      EXPECT_TRUE(is<jlm::llvm::IntegerConstantOperation>(Const2Node->GetOperation()));

      // Check Const2
      auto Const2Op =
          dynamic_cast<const jlm::llvm::IntegerConstantOperation *>(&Const2Node->GetOperation());
      ASSERT_NE(Const2Op, nullptr);
      EXPECT_EQ(Const2Op->Representation().to_int(), 5u);
      EXPECT_TRUE(is<const jlm::llvm::IntegerType>(Const2Op->result(0)));
      EXPECT_EQ(
          std::dynamic_pointer_cast<const jlm::llvm::IntegerType>(Const2Op->result(0))->numBits(),
          32u);

      // Check add op
      auto AddOp = dynamic_cast<const jlm::llvm::IntegerAddOperation *>(&AddNode->GetOperation());
      EXPECT_EQ(AddOp->Type().numBits(), 32u);

      // Check add input0
      auto AddInput0Conversion =
          jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(*AddNode->input(0)->origin());
      ASSERT_NE(AddInput0Conversion, nullptr);
      ASSERT_TRUE(is<jlm::llvm::BitToIntegerTypeOperation>(AddInput0Conversion->GetOperation()));
      EXPECT_TRUE(jlm::rvsdg::is<jlm::llvm::IntegerType>(AddInput0Conversion->output(0)->Type()));
      EXPECT_EQ(
          std::dynamic_pointer_cast<const jlm::llvm::IntegerType>(
              AddInput0Conversion->output(0)->Type())
              ->numBits(),
          32u);

      // Check add input1
      auto Const1ConversionNode =
          jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(*AddNode->input(1)->origin());
      ASSERT_NE(Const1ConversionNode, nullptr);
      ASSERT_TRUE(is<jlm::llvm::BitToIntegerTypeOperation>(Const1ConversionNode->GetOperation()));
      auto Const1BitConversionNode = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *Const1ConversionNode->input(0)->origin());
      ASSERT_NE(Const1BitConversionNode, nullptr);
      ASSERT_TRUE(
          is<jlm::llvm::IntegerToBitTypeOperation>(Const1BitConversionNode->GetOperation()));
      auto Const1Node = jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(
          *Const1BitConversionNode->input(0)->origin());
      ASSERT_NE(Const1Node, nullptr);
      ASSERT_TRUE(is<jlm::llvm::IntegerConstantOperation>(Const1Node->GetOperation()));

      // Check Const1
      auto Const1Op =
          dynamic_cast<const jlm::llvm::IntegerConstantOperation *>(&Const1Node->GetOperation());
      ASSERT_NE(Const1Op, nullptr);
      EXPECT_EQ(Const1Op->Representation().to_int(), 20u);
      EXPECT_TRUE(is<const jlm::llvm::IntegerType>(Const1Op->result(0)));
      EXPECT_EQ(
          std::dynamic_pointer_cast<const jlm::llvm::IntegerType>(Const1Op->result(0))->numBits(),
          32u);
    }
  }
}

/** \brief TestMatchOp
 *
 * This function tests the Match operation. It creates a lambda block with a Match operation.
 *
 */
TEST(MlirToJlmConverterTests, TestMatchOp)
{
  {
    using namespace mlir::rvsdg;
    using namespace mlir::jlm;

    // Setup MLIR Context and load dialects
    std::cout << "Creating MLIR context" << std::endl;
    auto context = std::make_unique<mlir::MLIRContext>();
    context->getOrLoadDialect<RVSDGDialect>();
    context->getOrLoadDialect<JLMDialect>();
    context->getOrLoadDialect<mlir::arith::ArithDialect>();
    context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
    auto Builder_ = std::make_unique<mlir::OpBuilder>(context.get());

    auto omega = Builder_->create<OmegaNode>(Builder_->getUnknownLoc());
    auto & omegaRegion = omega.getRegion();
    auto * omegaBlock = new mlir::Block;
    omegaRegion.push_back(omegaBlock);

    // Handle function arguments
    std::cout << "Creating function arguments" << std::endl;
    ::llvm::SmallVector<mlir::Type> arguments;
    arguments.push_back(Builder_->getIntegerType(32));
    arguments.push_back(Builder_->getType<IOStateEdgeType>());
    arguments.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef argumentsArray(arguments);

    // Handle function results
    std::cout << "Creating function results" << std::endl;
    ::llvm::SmallVector<mlir::Type> results;
    results.push_back(::mlir::rvsdg::RVSDG_CTRLType::get(Builder_->getContext(), 4));
    results.push_back(Builder_->getType<IOStateEdgeType>());
    results.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef resultsArray(results);

    // Add function attributes
    std::cout << "Creating function attributes" << std::endl;
    ::llvm::SmallVector<mlir::NamedAttribute> attributes;
    auto attributeName = Builder_->getStringAttr("sym_name");
    auto attributeValue = Builder_->getStringAttr("test");
    auto symbolName = Builder_->getNamedAttr(attributeName, attributeValue);
    attributes.push_back(symbolName);
    auto linkageName = Builder_->getStringAttr("linkage");
    auto linkageValue = Builder_->getStringAttr("external_linkage");
    auto linkage = Builder_->getNamedAttr(linkageName, linkageValue);
    attributes.push_back(linkage);
    ::llvm::ArrayRef<::mlir::NamedAttribute> attributesRef(attributes);

    // Add inputs to the function
    ::llvm::SmallVector<mlir::Value> inputs;

    // Create the lambda node and add it to the region/block it resides in
    std::cout << "Creating LambdaNode" << std::endl;
    auto lambda = Builder_->create<LambdaNode>(
        Builder_->getUnknownLoc(),
        Builder_->getType<mlir::FunctionType>(arguments, results),
        inputs,
        attributesRef);
    omegaBlock->push_back(lambda);
    auto & lambdaRegion = lambda.getRegion();
    auto * lambdaBlock = new mlir::Block;
    lambdaRegion.push_back(lambdaBlock);

    // Add arguments to the region
    std::cout << "Adding arguments to the region" << std::endl;
    lambdaBlock->addArgument(Builder_->getIntegerType(32), Builder_->getUnknownLoc());
    lambdaBlock->addArgument(Builder_->getType<IOStateEdgeType>(), Builder_->getUnknownLoc());
    lambdaBlock->addArgument(Builder_->getType<MemStateEdgeType>(), Builder_->getUnknownLoc());

    ::llvm::SmallVector<::mlir::Attribute> mappingVector;

    mappingVector.push_back(::mlir::rvsdg::MatchRuleAttr::get(
        Builder_->getContext(),
        ::llvm::ArrayRef(static_cast<int64_t>(0)),
        1));
    mappingVector.push_back(::mlir::rvsdg::MatchRuleAttr::get(
        Builder_->getContext(),
        ::llvm::ArrayRef(static_cast<int64_t>(1)),
        2));
    mappingVector.push_back(::mlir::rvsdg::MatchRuleAttr::get(
        Builder_->getContext(),
        ::llvm::ArrayRef(static_cast<int64_t>(2)),
        2));
    //! The default alternative has an empty mapping
    mappingVector.push_back(
        ::mlir::rvsdg::MatchRuleAttr::get(Builder_->getContext(), ::llvm::ArrayRef<int64_t>(), 0));

    auto Match = Builder_->create<::mlir::rvsdg::Match>(
        Builder_->getUnknownLoc(),
        ::mlir::rvsdg::RVSDG_CTRLType::get(
            Builder_->getContext(),
            mappingVector.size()), // Control, ouput type
        // omegaBlock->getArgument(0),                           // input
        lambdaBlock->getArgument(0), // input
        ::mlir::ArrayAttr::get(Builder_->getContext(), ::llvm::ArrayRef(mappingVector)));
    lambdaBlock->push_back(Match);

    // Handle the result of the lambda
    ::llvm::SmallVector<mlir::Value> regionResults;
    regionResults.push_back(Match->getResult(0));
    regionResults.push_back(lambdaBlock->getArgument(1));
    regionResults.push_back(lambdaBlock->getArgument(2));
    std::cout << "Creating LambdaResult" << std::endl;
    auto lambdaResult = Builder_->create<LambdaResult>(Builder_->getUnknownLoc(), regionResults);
    lambdaBlock->push_back(lambdaResult);

    // Handle the result of the omega
    std::cout << "Creating OmegaResult" << std::endl;
    ::llvm::SmallVector<mlir::Value> omegaRegionResults;
    omegaRegionResults.push_back(lambda.getResult());
    ::llvm::SmallVector<mlir::Type> omegaResultTypes;
    omegaResultTypes.push_back(lambda.getResult().getType());

    // Create exportNames ArrayAttr
    ::llvm::SmallVector<::mlir::Attribute> exportNamesList;
    exportNamesList.push_back(Builder_->getStringAttr("test"));
    auto exportNamesAttr = ::mlir::ArrayAttr::get(Builder_->getContext(), exportNamesList);
    ::llvm::SmallVector<::mlir::NamedAttribute> namedAttrs;
    namedAttrs.push_back({ Builder_->getStringAttr("exportNames"), exportNamesAttr });

    auto omegaResult = Builder_->create<OmegaResult>(
        Builder_->getUnknownLoc(),
        omegaResultTypes,
        omegaRegionResults,
        namedAttrs);
    omegaBlock->push_back(omegaResult);

    // Convert the MLIR to RVSDG and check the result
    std::cout << "Converting MLIR to RVSDG" << std::endl;
    std::unique_ptr<mlir::Block> rootBlock = std::make_unique<mlir::Block>();
    rootBlock->push_back(omega);
    auto rvsdgModule = jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock);
    auto region = &rvsdgModule->Rvsdg().GetRootRegion();

    {
      using namespace jlm::rvsdg;

      // Get the lambda block
      auto convertedLambda =
          jlm::util::assertedCast<jlm::rvsdg::LambdaNode>(region->Nodes().begin().ptr());
      EXPECT_TRUE(is<jlm::llvm::LlvmLambdaOperation>(convertedLambda));

      auto lambdaRegion = convertedLambda->subregion();

      auto matchNode =
          jlm::rvsdg::TryGetOwnerNode<jlm::rvsdg::SimpleNode>(*lambdaRegion->result(0)->origin());
      EXPECT_TRUE(is<jlm::llvm::MatchOperation>(matchNode->GetOperation()));

      auto matchOp = dynamic_cast<const jlm::llvm::MatchOperation *>(&matchNode->GetOperation());
      EXPECT_EQ(matchOp->narguments(), 1u);
      EXPECT_TRUE(is<const jlm::llvm::IntegerType>(matchOp->argument(0)));
      EXPECT_EQ(
          std::dynamic_pointer_cast<const jlm::llvm::IntegerType>(matchOp->argument(0))->numBits(),
          32u);

      // 3 alternatives + default
      EXPECT_EQ(matchOp->nalternatives(), 4u);

      EXPECT_EQ(matchOp->default_alternative(), 0u);

      for (auto mapping : *matchOp)
      {
        EXPECT_TRUE(
            (mapping.first == 0 && mapping.second == 1)
            || (mapping.first == 1 && mapping.second == 2)
            || (mapping.first == 2 && mapping.second == 2));
      }
    }
  }
}

/** \brief TestMatchOp
 *
 * This function tests the Gamma operation. It creates a lambda block with a Gamma operation.
 *
 */
TEST(MlirToJlmConverterTests, TestGammaOp)
{
  {
    using namespace mlir::rvsdg;
    using namespace mlir::jlm;

    // Setup MLIR Context and load dialects
    std::cout << "Creating MLIR context" << std::endl;
    auto context = std::make_unique<mlir::MLIRContext>();
    context->getOrLoadDialect<RVSDGDialect>();
    context->getOrLoadDialect<JLMDialect>();
    context->getOrLoadDialect<mlir::arith::ArithDialect>();
    context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
    auto Builder_ = std::make_unique<mlir::OpBuilder>(context.get());

    auto omega = Builder_->create<OmegaNode>(Builder_->getUnknownLoc());
    auto & omegaRegion = omega.getRegion();
    auto * omegaBlock = new mlir::Block;
    omegaRegion.push_back(omegaBlock);

    // Handle function arguments
    std::cout << "Creating function arguments" << std::endl;
    ::llvm::SmallVector<mlir::Type> arguments;
    arguments.push_back(::mlir::rvsdg::RVSDG_CTRLType::get(Builder_->getContext(), 3));
    arguments.push_back(Builder_->getType<IOStateEdgeType>());
    arguments.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef argumentsArray(arguments);

    // Handle function results
    std::cout << "Creating function results" << std::endl;
    ::llvm::SmallVector<mlir::Type> results;
    results.push_back(Builder_->getIntegerType(32));
    results.push_back(Builder_->getIntegerType(32));
    results.push_back(Builder_->getType<IOStateEdgeType>());
    results.push_back(Builder_->getType<MemStateEdgeType>());
    ::llvm::ArrayRef resultsArray(results);

    // Add function attributes
    std::cout << "Creating function attributes" << std::endl;
    ::llvm::SmallVector<mlir::NamedAttribute> attributes;
    auto attributeName = Builder_->getStringAttr("sym_name");
    auto attributeValue = Builder_->getStringAttr("test");
    auto symbolName = Builder_->getNamedAttr(attributeName, attributeValue);
    attributes.push_back(symbolName);
    auto linkageName = Builder_->getStringAttr("linkage");
    auto linkageValue = Builder_->getStringAttr("external_linkage");
    auto linkage = Builder_->getNamedAttr(linkageName, linkageValue);
    attributes.push_back(linkage);
    ::llvm::ArrayRef<::mlir::NamedAttribute> attributesRef(attributes);

    // Add inputs to the function
    ::llvm::SmallVector<mlir::Value> inputs;

    // Create the lambda node and add it to the region/block it resides in
    std::cout << "Creating LambdaNode" << std::endl;
    auto lambda = Builder_->create<LambdaNode>(
        Builder_->getUnknownLoc(),
        Builder_->getType<mlir::FunctionType>(arguments, results),
        inputs,
        attributesRef);
    omegaBlock->push_back(lambda);
    auto & lambdaRegion = lambda.getRegion();
    auto * lambdaBlock = new mlir::Block;
    lambdaRegion.push_back(lambdaBlock);

    // Add arguments to the region
    std::cout << "Adding arguments to the region" << std::endl;
    lambdaBlock->addArgument(
        ::mlir::rvsdg::RVSDG_CTRLType::get(Builder_->getContext(), 3),
        Builder_->getUnknownLoc());
    lambdaBlock->addArgument(Builder_->getType<IOStateEdgeType>(), Builder_->getUnknownLoc());
    lambdaBlock->addArgument(Builder_->getType<MemStateEdgeType>(), Builder_->getUnknownLoc());

    auto entryVar1 = Builder_->create<mlir::arith::ConstantIntOp>(Builder_->getUnknownLoc(), 5, 32);
    lambdaBlock->push_back(entryVar1);
    auto entryVar2 = Builder_->create<mlir::arith::ConstantIntOp>(Builder_->getUnknownLoc(), 6, 32);
    lambdaBlock->push_back(entryVar2);

    ::llvm::SmallVector<::mlir::Type> typeRangeOuput;
    typeRangeOuput.push_back(::mlir::IntegerType::get(Builder_->getContext(), 32));
    typeRangeOuput.push_back(::mlir::IntegerType::get(Builder_->getContext(), 32));
    ::mlir::rvsdg::GammaNode gamma = Builder_->create<::mlir::rvsdg::GammaNode>(
        Builder_->getUnknownLoc(),
        ::mlir::TypeRange(::llvm::ArrayRef(typeRangeOuput)), // Ouputs types
        lambdaBlock->getArgument(0),                         // predicate
        ::mlir::ValueRange(::llvm::ArrayRef<::mlir::Value>({ entryVar1, entryVar2 })), // Inputs
        static_cast<unsigned>(3) // regionsCount
    );
    lambdaBlock->push_back(gamma);

    for (size_t i = 0; i < gamma.getNumRegions(); ++i)
    {
      auto & gammaBlock = gamma.getRegion(i).emplaceBlock();
      gammaBlock.addArgument(
          ::mlir::rvsdg::RVSDG_CTRLType::get(Builder_->getContext(), 3),
          Builder_->getUnknownLoc());
      gammaBlock.addArgument(Builder_->getIntegerType(32), Builder_->getUnknownLoc());
      gammaBlock.addArgument(Builder_->getIntegerType(32), Builder_->getUnknownLoc());
      auto exitvar1 =
          Builder_->create<mlir::arith::ConstantIntOp>(Builder_->getUnknownLoc(), i + 1, 32);
      gammaBlock.push_back(exitvar1);
      auto exitvar2 =
          Builder_->create<mlir::arith::ConstantIntOp>(Builder_->getUnknownLoc(), 10 * (i + 1), 32);
      gammaBlock.push_back(exitvar2);
      auto gammaResult = Builder_->create<::mlir::rvsdg::GammaResult>(
          Builder_->getUnknownLoc(),
          ::llvm::SmallVector<mlir::Value>({ exitvar1, exitvar2 }));
      gammaBlock.push_back(gammaResult);
    }

    // Handle the result of the lambda
    ::llvm::SmallVector<mlir::Value> regionResults;
    regionResults.push_back(gamma->getResult(0));
    regionResults.push_back(gamma->getResult(1));
    regionResults.push_back(lambdaBlock->getArgument(1));
    regionResults.push_back(lambdaBlock->getArgument(2));
    std::cout << "Creating LambdaResult" << std::endl;
    auto lambdaResult = Builder_->create<LambdaResult>(Builder_->getUnknownLoc(), regionResults);
    lambdaBlock->push_back(lambdaResult);

    // Handle the result of the omega
    std::cout << "Creating OmegaResult" << std::endl;
    ::llvm::SmallVector<mlir::Value> omegaRegionResults;
    omegaRegionResults.push_back(lambda.getResult());
    ::llvm::SmallVector<mlir::Type> omegaResultTypes;
    omegaResultTypes.push_back(lambda.getResult().getType());

    // Create exportNames ArrayAttr
    ::llvm::SmallVector<::mlir::Attribute> exportNamesList;
    exportNamesList.push_back(Builder_->getStringAttr("test"));
    auto exportNamesAttr = ::mlir::ArrayAttr::get(Builder_->getContext(), exportNamesList);
    ::llvm::SmallVector<::mlir::NamedAttribute> namedAttrs;
    namedAttrs.push_back({ Builder_->getStringAttr("exportNames"), exportNamesAttr });

    auto omegaResult = Builder_->create<OmegaResult>(
        Builder_->getUnknownLoc(),
        omegaResultTypes,
        omegaRegionResults,
        namedAttrs);
    omegaBlock->push_back(omegaResult);

    // Convert the MLIR to RVSDG and check the result
    std::cout << "Converting MLIR to RVSDG" << std::endl;
    std::unique_ptr<mlir::Block> rootBlock = std::make_unique<mlir::Block>();
    rootBlock->push_back(omega);
    auto rvsdgModule = jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock);
    auto region = &rvsdgModule->Rvsdg().GetRootRegion();

    {
      using namespace jlm::rvsdg;

      EXPECT_EQ(region->numNodes(), 1u);

      // Get the lambda block
      auto convertedLambda =
          jlm::util::assertedCast<jlm::rvsdg::LambdaNode>(region->Nodes().begin().ptr());
      EXPECT_TRUE(is<jlm::llvm::LlvmLambdaOperation>(convertedLambda->GetOperation()));

      auto lambdaRegion = convertedLambda->subregion();

      // 2 constants + 2 conversions + gamma
      EXPECT_EQ(lambdaRegion->numNodes(), 5u);

      auto gammaNode = &jlm::rvsdg::AssertGetOwnerNode<jlm::rvsdg::GammaNode>(
          *lambdaRegion->result(0)->origin());

      std::cout << "Checking gamma operation" << std::endl;
      auto gammaOp = dynamic_cast<const GammaOperation *>(&gammaNode->GetOperation());
      EXPECT_EQ(gammaNode->ninputs(), 3u);
      EXPECT_EQ(gammaOp->nalternatives(), 3u);
      EXPECT_EQ(gammaNode->noutputs(), 2u);
    }
  }
}

/** \brief TestThetaOp
 *
 * This function tests the Theta operation. It creates a lambda block with a Theta operation.
 *
 */
TEST(MlirToJlmConverterTests, TestThetaOp)
{
  {
    using namespace mlir::rvsdg;
    using namespace mlir::jlm;

    // Setup MLIR Context and load dialects
    std::cout << "Creating MLIR context" << std::endl;
    auto context = std::make_unique<mlir::MLIRContext>();
    context->getOrLoadDialect<RVSDGDialect>();
    context->getOrLoadDialect<JLMDialect>();
    context->getOrLoadDialect<mlir::arith::ArithDialect>();
    context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
    auto Builder_ = std::make_unique<mlir::OpBuilder>(context.get());

    auto omega = Builder_->create<OmegaNode>(Builder_->getUnknownLoc());
    auto & omegaRegion = omega.getRegion();
    auto * omegaBlock = new mlir::Block;
    omegaRegion.push_back(omegaBlock);

    // Add function attributes
    std::cout << "Creating function attributes" << std::endl;
    auto attributeName = Builder_->getStringAttr("sym_name");
    auto attributeValue = Builder_->getStringAttr("test");
    auto symbolName = Builder_->getNamedAttr(attributeName, attributeValue);
    auto linkageName = Builder_->getStringAttr("linkage");
    auto linkageValue = Builder_->getStringAttr("external_linkage");
    auto linkage = Builder_->getNamedAttr(linkageName, linkageValue);

    auto iotype = Builder_->getType<IOStateEdgeType>();
    auto memtype = Builder_->getType<MemStateEdgeType>();

    // Create the lambda node and add it to the region/block it resides in
    std::cout << "Creating LambdaNode" << std::endl;
    auto lambda = Builder_->create<LambdaNode>(
        Builder_->getUnknownLoc(),
        Builder_->getType<mlir::FunctionType>(
            ::mlir::TypeRange({ iotype, memtype }),
            ::mlir::TypeRange({ iotype, memtype })),
        ::llvm::SmallVector<mlir::Value>(),
        ::llvm::ArrayRef<::mlir::NamedAttribute>({ symbolName, linkage }));
    omegaBlock->push_back(lambda);
    auto & lambdaRegion = lambda.getRegion();
    auto * lambdaBlock = new mlir::Block;
    lambdaRegion.push_back(lambdaBlock);

    // Add arguments to the region
    std::cout << "Adding arguments to the region" << std::endl;
    lambdaBlock->addArgument(iotype, Builder_->getUnknownLoc());
    lambdaBlock->addArgument(memtype, Builder_->getUnknownLoc());

    auto theta = Builder_->create<::mlir::rvsdg::ThetaNode>(
        Builder_->getUnknownLoc(),
        ::mlir::TypeRange({ iotype, memtype }), // Ouputs types
        ::mlir::ValueRange({ lambdaBlock->getArgument(0), lambdaBlock->getArgument(1) }), // Inputs
        ::llvm::SmallVector<::mlir::NamedAttribute>({}));
    lambdaBlock->push_back(theta);

    auto & thetaBlock = theta.getRegion().emplaceBlock();
    thetaBlock.addArgument(iotype, Builder_->getUnknownLoc());
    thetaBlock.addArgument(memtype, Builder_->getUnknownLoc());
    auto predicate = Builder_->create<mlir::rvsdg::ConstantCtrl>(
        Builder_->getUnknownLoc(),
        Builder_->getType<::mlir::rvsdg::RVSDG_CTRLType>(2),
        0);
    thetaBlock.push_back(predicate);

    auto thetaResult = Builder_->create<::mlir::rvsdg::ThetaResult>(
        Builder_->getUnknownLoc(),
        predicate,
        ::llvm::SmallVector<mlir::Value>(thetaBlock.getArguments()));
    thetaBlock.push_back(thetaResult);

    // Handle the result of the lambda
    ::llvm::SmallVector<mlir::Value> regionResults;
    regionResults.push_back(theta->getResult(0));
    regionResults.push_back(theta->getResult(1));
    std::cout << "Creating LambdaResult" << std::endl;
    auto lambdaResult = Builder_->create<LambdaResult>(Builder_->getUnknownLoc(), regionResults);
    lambdaBlock->push_back(lambdaResult);

    // Handle the result of the omega
    std::cout << "Creating OmegaResult" << std::endl;
    ::llvm::SmallVector<mlir::Value> omegaRegionResults;
    omegaRegionResults.push_back(lambda.getResult());
    ::llvm::SmallVector<mlir::Type> omegaResultTypes;
    omegaResultTypes.push_back(lambda.getResult().getType());

    // Create exportNames ArrayAttr
    ::llvm::SmallVector<::mlir::Attribute> exportNamesList;
    exportNamesList.push_back(Builder_->getStringAttr("test"));
    auto exportNamesAttr = ::mlir::ArrayAttr::get(Builder_->getContext(), exportNamesList);
    ::llvm::SmallVector<::mlir::NamedAttribute> namedAttrs;
    namedAttrs.push_back({ Builder_->getStringAttr("exportNames"), exportNamesAttr });

    auto omegaResult = Builder_->create<OmegaResult>(
        Builder_->getUnknownLoc(),
        omegaResultTypes,
        omegaRegionResults,
        namedAttrs);
    omegaBlock->push_back(omegaResult);

    // Convert the MLIR to RVSDG and check the result
    std::cout << "Converting MLIR to RVSDG" << std::endl;
    std::unique_ptr<mlir::Block> rootBlock = std::make_unique<mlir::Block>();
    rootBlock->push_back(omega);
    auto rvsdgModule = jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock);
    auto region = &rvsdgModule->Rvsdg().GetRootRegion();

    {
      using namespace jlm::rvsdg;

      EXPECT_EQ(region->numNodes(), 1u);

      // Get the lambda block
      auto convertedLambda =
          jlm::util::assertedCast<jlm::rvsdg::LambdaNode>(region->Nodes().begin().ptr());
      EXPECT_TRUE(is<jlm::llvm::LlvmLambdaOperation>(convertedLambda->GetOperation()));

      auto lambdaRegion = convertedLambda->subregion();

      // Just the theta node
      EXPECT_EQ(lambdaRegion->numNodes(), 1u);

      auto thetaNode = &jlm::rvsdg::AssertGetOwnerNode<jlm::rvsdg::ThetaNode>(
          *lambdaRegion->result(0)->origin());

      std::cout << "Checking theta node" << std::endl;
      EXPECT_EQ(thetaNode->ninputs(), 2u);
      EXPECT_EQ(thetaNode->GetLoopVars().size(), 2u);
      EXPECT_EQ(thetaNode->noutputs(), 2u);
      EXPECT_EQ(thetaNode->nsubregions(), 1u);
      EXPECT_TRUE(is<jlm::rvsdg::ControlType>(thetaNode->predicate()->Type()));
      auto predicateType =
          std::dynamic_pointer_cast<const ControlType>(thetaNode->predicate()->Type());
      EXPECT_EQ(predicateType->nalternatives(), 2u);
      std::cout << predicate.getValue() << std::endl;
    }
  }
}
