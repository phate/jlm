/*
 * Copyright 2022 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/backend/IpGraphToLlvmConverter.hpp>
#include <jlm/llvm/backend/RvsdgToIpGraphConverter.hpp>
#include <jlm/llvm/frontend/InterProceduralGraphConversion.hpp>
#include <jlm/llvm/frontend/LlvmModuleConversion.hpp>
#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/InterProceduralGraphModule.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/llvm/ir/TypeConverter.hpp>
#include <jlm/util/Statistics.hpp>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>

TEST(AttributeConversionTests, TestAttributeListConversion)
{
  // Arrange
  llvm::LLVMContext context;
  llvm::AttrBuilder functionAttributeBuilder(context);
  functionAttributeBuilder.addAttribute(llvm::Attribute::NoUnwind);

  llvm::AttrBuilder returnAttributeBuilder(context);
  returnAttributeBuilder.addAttribute(llvm::Attribute::NoReturn);

  llvm::AttrBuilder parameter0AttributeBuilder(context);
  parameter0AttributeBuilder.addAttribute(llvm::Attribute::ZExt);

  llvm::AttrBuilder parameter1AttributeBuilder(context);
  parameter1AttributeBuilder.addAttribute(llvm::Attribute::NoUndef);

  auto llvmFunctionAttributes = llvm::AttributeSet::get(context, functionAttributeBuilder);
  auto llvmReturnAttributes = llvm::AttributeSet::get(context, returnAttributeBuilder);
  auto llvmParameter0Attributes = llvm::AttributeSet::get(context, parameter0AttributeBuilder);
  auto llvmParameter1Attributes = llvm::AttributeSet::get(context, parameter1AttributeBuilder);

  auto llvmAttributeList = llvm::AttributeList::get(
      context,
      llvmFunctionAttributes,
      llvmReturnAttributes,
      { llvmParameter0Attributes, llvmParameter1Attributes });

  // Act
  jlm::llvm::TypeConverter typeConverter;
  auto jlmAttributeList = jlm::llvm::convertAttributeList(llvmAttributeList, 2, typeConverter);

  // Assert
  auto jlmFunctionAttributes = jlmAttributeList.getFunctionAttributes();
  EXPECT_EQ(jlmFunctionAttributes.numAttributes(), 1u);
  EXPECT_EQ(
      *jlmFunctionAttributes.EnumAttributes().begin(),
      jlm::llvm::EnumAttribute(jlm::llvm::Attribute::kind::NoUnwind));

  auto jlmReturnAttributes = jlmAttributeList.getReturnAttributes();
  EXPECT_EQ(jlmReturnAttributes.numAttributes(), 1u);
  EXPECT_EQ(
      *jlmReturnAttributes.EnumAttributes().begin(),
      jlm::llvm::EnumAttribute(jlm::llvm::Attribute::kind::NoReturn));

  EXPECT_EQ(jlmAttributeList.numParametersWithSets(), 2u);
  auto jlmParameter0Attributes = jlmAttributeList.getParameterAttributes(0);
  auto jlmParameter1Attributes = jlmAttributeList.getParameterAttributes(1);

  EXPECT_EQ(jlmParameter0Attributes.numAttributes(), 1u);
  EXPECT_EQ(
      *jlmParameter0Attributes.EnumAttributes().begin(),
      jlm::llvm::EnumAttribute(jlm::llvm::Attribute::kind::ZExt));

  EXPECT_EQ(jlmParameter1Attributes.numAttributes(), 1u);
  EXPECT_EQ(
      *jlmParameter1Attributes.EnumAttributes().begin(),
      jlm::llvm::EnumAttribute(jlm::llvm::Attribute::kind::NoUndef));
}

/**
 * Checks that the zeroext attribute on the i1 return value of a function
 * survives conversion to the RVSDG representation and back to LLVM.
 */
TEST(AttributeConversionTests, TestFunctionReturnAttributeRoundtrip)
{
  // Arrange
  llvm::LLVMContext ctx;
  auto module = std::make_unique<llvm::Module>("module", ctx);

  auto i1Type = llvm::Type::getInt1Ty(ctx);
  auto functionType = llvm::FunctionType::get(i1Type, {}, false);
  auto function =
      llvm::Function::Create(functionType, llvm::GlobalValue::ExternalLinkage, "f", module.get());

  auto entry = llvm::BasicBlock::Create(ctx, "entry", function);
  auto builder = llvm::IRBuilder<>(entry);
  builder.CreateRet(llvm::ConstantInt::getFalse(i1Type));
  ASSERT_FALSE(llvm::verifyFunction(*function));

  llvm::AttrBuilder returnAttributeBuilder(ctx);
  returnAttributeBuilder.addAttribute(llvm::Attribute::ZExt);
  function->setAttributes(llvm::AttributeList::get(
      ctx,
      llvm::AttributeSet(),
      llvm::AttributeSet::get(ctx, returnAttributeBuilder),
      {}));

  // Act: convert to the RVSDG representation and back to LLVM
  auto ipgModule = jlm::llvm::ConvertLlvmModule(*module);
  jlm::util::StatisticsCollector statisticsCollector;
  auto rvsdgModule = jlm::llvm::ConvertInterProceduralGraphModule(*ipgModule, statisticsCollector);
  auto roundtrippedIpgModule =
      jlm::llvm::RvsdgToIpGraphConverter::CreateAndConvertModule(*rvsdgModule, statisticsCollector);
  auto convertedModule =
      jlm::llvm::IpGraphToLlvmConverter::CreateAndConvertModule(*roundtrippedIpgModule, ctx);

  // Assert
  ASSERT_FALSE(llvm::verifyModule(*convertedModule, &llvm::errs()));
  auto convertedFunction = convertedModule->getFunction("f");
  ASSERT_NE(convertedFunction, nullptr);
  EXPECT_TRUE(convertedFunction->getAttributes().hasAttributeAtIndex(
      llvm::AttributeList::ReturnIndex,
      llvm::Attribute::AttrKind::ZExt));
}

TEST(AttributeConversionTests, TestByRefAndElementTypeAttributeListConversion)
{
  // Arrange
  llvm::LLVMContext context;
  auto i32Type = llvm::Type::getInt32Ty(context);

  llvm::AttrBuilder parameterAttributeBuilder(context);
  parameterAttributeBuilder.addByRefAttr(i32Type);
  parameterAttributeBuilder.addAttribute(
      llvm::Attribute::get(context, llvm::Attribute::ElementType, i32Type));

  auto parameterAttributes = llvm::AttributeSet::get(context, parameterAttributeBuilder);
  auto llvmAttributeList = llvm::AttributeList::get(
      context,
      llvm::AttributeSet(),
      llvm::AttributeSet(),
      { parameterAttributes });

  // Act
  jlm::llvm::TypeConverter typeConverter;
  auto jlmAttributeList = jlm::llvm::convertAttributeList(llvmAttributeList, 1, typeConverter);

  // Assert
  const auto & jlmParameterAttributes = jlmAttributeList.getParameterAttributes(0);
  EXPECT_EQ(jlmParameterAttributes.numAttributes(), 2u);

  const auto jlmI32Type = typeConverter.ConvertLlvmType(*i32Type);
  bool foundByRef = false;
  bool foundElementType = false;
  for (const auto & attribute : jlmParameterAttributes.TypeAttributes())
  {
    if (attribute.kind() == jlm::llvm::Attribute::kind::ByRef)
    {
      foundByRef = true;
      EXPECT_EQ(attribute.type(), *jlmI32Type);
    }
    else if (attribute.kind() == jlm::llvm::Attribute::kind::ElementType)
    {
      foundElementType = true;
      EXPECT_EQ(attribute.type(), *jlmI32Type);
    }
  }
  EXPECT_TRUE(foundByRef);
  EXPECT_TRUE(foundElementType);
}

TEST(AttributeConversionTests, TestByRefAndElementTypeAttributeRoundtrip)
{
  // Arrange
  llvm::LLVMContext ctx;
  auto module = std::make_unique<llvm::Module>("module", ctx);

  auto i8Type = llvm::Type::getInt8Ty(ctx);
  auto i32Type = llvm::Type::getInt32Ty(ctx);
  auto pointerType = llvm::PointerType::getUnqual(ctx);
  auto voidType = llvm::Type::getVoidTy(ctx);

  auto byRefFunctionType = llvm::FunctionType::get(voidType, { pointerType }, false);
  auto byRefFunction = llvm::Function::Create(
      byRefFunctionType,
      llvm::GlobalValue::ExternalLinkage,
      "byref_function",
      module.get());
  llvm::AttrBuilder byRefAttributeBuilder(ctx);
  byRefAttributeBuilder.addByRefAttr(i32Type);
  byRefFunction->setAttributes(llvm::AttributeList::get(
      ctx,
      llvm::AttributeSet(),
      llvm::AttributeSet(),
      { llvm::AttributeSet::get(ctx, byRefAttributeBuilder) }));
  auto byRefEntry = llvm::BasicBlock::Create(ctx, "entry", byRefFunction);
  llvm::IRBuilder<>(byRefEntry).CreateRetVoid();

  auto elementTypeFunctionType =
      llvm::FunctionType::get(voidType, { pointerType, pointerType, pointerType }, false);
  auto elementTypeFunction = llvm::Function::Create(
      elementTypeFunctionType,
      llvm::GlobalValue::ExternalLinkage,
      "elementtype_function",
      module.get());
  auto elementTypeEntry = llvm::BasicBlock::Create(ctx, "entry", elementTypeFunction);
  llvm::IRBuilder<> elementTypeBuilder(elementTypeEntry);
  auto annotationDeclaration = llvm::Intrinsic::getDeclaration(
      module.get(),
      llvm::Intrinsic::var_annotation,
      { pointerType, pointerType });
  auto annotationCall = elementTypeBuilder.CreateCall(
      annotationDeclaration,
      { elementTypeFunction->getArg(0),
        elementTypeFunction->getArg(1),
        elementTypeFunction->getArg(2),
        llvm::ConstantInt::get(i32Type, 0),
        llvm::ConstantPointerNull::get(pointerType) });
  annotationCall->addParamAttr(0, llvm::Attribute::get(ctx, llvm::Attribute::ElementType, i8Type));
  elementTypeBuilder.CreateRetVoid();
  ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

  // Act: convert to the RVSDG representation and back to LLVM
  auto ipgModule = jlm::llvm::ConvertLlvmModule(*module);
  jlm::util::StatisticsCollector statisticsCollector;
  auto rvsdgModule = jlm::llvm::ConvertInterProceduralGraphModule(*ipgModule, statisticsCollector);
  auto roundtrippedIpgModule =
      jlm::llvm::RvsdgToIpGraphConverter::CreateAndConvertModule(*rvsdgModule, statisticsCollector);
  auto convertedModule =
      jlm::llvm::IpGraphToLlvmConverter::CreateAndConvertModule(*roundtrippedIpgModule, ctx);

  // Assert
  ASSERT_FALSE(llvm::verifyModule(*convertedModule, &llvm::errs()));

  auto convertedByRefFunction = convertedModule->getFunction("byref_function");
  ASSERT_NE(convertedByRefFunction, nullptr);
  EXPECT_EQ(convertedByRefFunction->getAttributes().getParamByRefType(0), i32Type);

  auto convertedElementTypeFunction = convertedModule->getFunction("elementtype_function");
  ASSERT_NE(convertedElementTypeFunction, nullptr);
  llvm::CallInst * convertedAnnotationCall = nullptr;
  for (auto & instruction : convertedElementTypeFunction->getEntryBlock())
  {
    auto callInstruction = llvm::dyn_cast<llvm::CallInst>(&instruction);
    if (callInstruction && callInstruction->getCalledFunction()
        && callInstruction->getCalledFunction()->getIntrinsicID()
               == llvm::Intrinsic::var_annotation)
    {
      convertedAnnotationCall = callInstruction;
      break;
    }
  }
  ASSERT_NE(convertedAnnotationCall, nullptr);
  EXPECT_EQ(convertedAnnotationCall->getAttributes().getParamElementType(0), i8Type);
}
