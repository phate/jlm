/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/mlir/MLIRAttributes.hpp>

#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/MLIRContext.h>

namespace
{

using namespace jlm::llvm;
using namespace jlm::mlir;

/**
 * Converts the types the same way the converters do, so a type-carrying attribute is exercised the
 * same way it would be on an actual module.
 */
class AttributeRoundtripTest : public ::testing::Test
{
protected:
  void
  SetUp() override
  {
    Context_ = std::make_unique<::mlir::MLIRContext>();
    Context_->getOrLoadDialect<::mlir::LLVM::LLVMDialect>();
    Builder_ = std::make_unique<::mlir::OpBuilder>(Context_.get());

    JlmToMlir = [this](const jlm::rvsdg::Type & type) -> ::mlir::Type
    {
      if (auto * arrayType = dynamic_cast<const ArrayType *>(&type))
      {
        return ::mlir::LLVM::LLVMArrayType::get(
            JlmToMlir(*arrayType->GetElementType()),
            arrayType->nelements());
      }
      if (jlm::rvsdg::is<PointerType>(type))
      {
        return ::mlir::LLVM::LLVMPointerType::get(Context_.get(), 0);
      }
      if (auto * integerType = dynamic_cast<const IntegerType *>(&type))
      {
        return ::mlir::IntegerType::get(Context_.get(), integerType->numBits());
      }
      return nullptr;
    };

    MlirToJlm = [this](const ::mlir::Type & type) -> std::shared_ptr<const jlm::rvsdg::Type>
    {
      if (auto arrayType = ::mlir::dyn_cast<::mlir::LLVM::LLVMArrayType>(type))
      {
        return ArrayType::Create(MlirToJlm(arrayType.getElementType()), arrayType.getNumElements());
      }
      if (::mlir::isa<::mlir::LLVM::LLVMPointerType>(type))
      {
        return PointerType::Create();
      }
      if (auto integerType = ::mlir::dyn_cast<::mlir::IntegerType>(type))
      {
        return IntegerType::create(integerType.getWidth());
      }
      return nullptr;
    };
  }

  void
  TearDown() override
  {
    for (auto * operation : createdOperations_)
    {
      operation->destroy();
    }
    Builder_.reset();
    Context_.reset();
  }

  /**
   * Encodes a set as the op would and decodes it again, which is the whole of what the MLIR hop
   * does to it.
   */
  AttributeSet
  RoundtripSet(const AttributeSet & attributeSet)
  {
    auto encoded = SerializeAttributeSet(*Builder_, attributeSet, JlmToMlir);
    EXPECT_TRUE(encoded) << "serialization produced nothing";

    return DeserializeAttributeSet(encoded, MlirToJlm);
  }

  ::mlir::LLVM::LLVMFuncOp
  CreateFuncOp(::llvm::StringRef name)
  {
    auto functionType =
        ::mlir::LLVM::LLVMFunctionType::get(::mlir::LLVM::LLVMVoidType::get(Context_.get()), {});
    auto operation =
        Builder_->create<::mlir::LLVM::LLVMFuncOp>(Builder_->getUnknownLoc(), name, functionType);
    createdOperations_.push_back(operation.getOperation());
    return operation;
  }

  std::unique_ptr<::mlir::MLIRContext> Context_;
  std::unique_ptr<::mlir::OpBuilder> Builder_;
  JlmToMlirTypeConverter JlmToMlir;
  MlirToJlmTypeConverter MlirToJlm;
  ::llvm::SmallVector<::mlir::Operation *> createdOperations_;
};

TEST_F(AttributeRoundtripTest, EmptySetSurvives)
{
  auto roundtripped = RoundtripSet(AttributeSet());

  EXPECT_TRUE(roundtripped == AttributeSet());
}

TEST_F(AttributeRoundtripTest, EnumAttributeSurvives)
{
  AttributeSet attributeSet;
  attributeSet.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUnwind));

  auto roundtripped = RoundtripSet(attributeSet);

  EXPECT_TRUE(roundtripped == attributeSet);
}

TEST_F(AttributeRoundtripTest, IntegerAttributeSurvives)
{
  AttributeSet attributeSet;
  attributeSet.InsertIntAttribute(IntAttribute(Attribute::kind::Alignment, 8));

  auto roundtripped = RoundtripSet(attributeSet);

  EXPECT_TRUE(roundtripped == attributeSet);
}

TEST_F(AttributeRoundtripTest, TypeAttributeSurvives)
{
  AttributeSet attributeSet;
  attributeSet.InsertTypeAttribute(
      TypeAttribute(Attribute::kind::ByVal, ArrayType::Create(IntegerType::create(64), 3)));

  auto roundtripped = RoundtripSet(attributeSet);

  EXPECT_TRUE(roundtripped == attributeSet);
}

TEST_F(AttributeRoundtripTest, StringAttributeSurvives)
{
  AttributeSet attributeSet;
  attributeSet.InsertStringAttribute(StringAttribute("target-cpu", "x86-64"));

  auto roundtripped = RoundtripSet(attributeSet);

  EXPECT_TRUE(roundtripped == attributeSet);
}

TEST_F(AttributeRoundtripTest, AttributesOfEveryClassSurvive)
{
  AttributeSet attributeSet;
  attributeSet.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUnwind));
  attributeSet.InsertIntAttribute(IntAttribute(Attribute::kind::Alignment, 8));
  attributeSet.InsertTypeAttribute(
      TypeAttribute(Attribute::kind::ByVal, ArrayType::Create(IntegerType::create(64), 3)));
  attributeSet.InsertStringAttribute(StringAttribute("target-cpu", "x86-64"));

  auto roundtripped = RoundtripSet(attributeSet);

  EXPECT_TRUE(roundtripped == attributeSet);
}

// An argument attribute set is padded out to the region's argument count, so each set lands on its
// own argument and the empty ones stay empty.
TEST_F(AttributeRoundtripTest, ArgumentAttributesSurvive)
{
  std::vector<AttributeSet> argumentAttributes(2);
  argumentAttributes[0].InsertEnumAttribute(EnumAttribute(Attribute::kind::NoCapture));
  argumentAttributes[1].InsertTypeAttribute(
      TypeAttribute(Attribute::kind::ByVal, ArrayType::Create(IntegerType::create(64), 3)));

  auto encoded = SerializeArgumentAttributes(*Builder_, argumentAttributes, 3, JlmToMlir);
  ASSERT_TRUE(encoded);
  EXPECT_EQ(encoded.size(), 3u);

  auto roundtripped = DeserializeArgumentAttributes(encoded, MlirToJlm);
  EXPECT_EQ(roundtripped.size(), 3u);
  EXPECT_TRUE(roundtripped[0] == argumentAttributes[0]);
  EXPECT_TRUE(roundtripped[1] == argumentAttributes[1]);
  EXPECT_TRUE(roundtripped[2] == AttributeSet());
}

// An empty attribute list is recorded by absence, while a non-empty list keeps its length even
// when every set is empty.
TEST_F(AttributeRoundtripTest, ArgumentAttributeListLengthIsPreserved)
{
  EXPECT_FALSE(SerializeArgumentAttributes(*Builder_, {}, 2, JlmToMlir));

  std::vector<AttributeSet> emptySets(2);
  auto encoded = SerializeArgumentAttributes(*Builder_, emptySets, 2, JlmToMlir);
  ASSERT_TRUE(encoded);
  EXPECT_EQ(encoded.size(), 2u);

  auto roundtripped = DeserializeArgumentAttributes(encoded, MlirToJlm);
  EXPECT_EQ(roundtripped.size(), 2u);
  EXPECT_TRUE(roundtripped[0] == AttributeSet());
  EXPECT_TRUE(roundtripped[1] == AttributeSet());

  EXPECT_TRUE(DeserializeArgumentAttributes(::mlir::ArrayAttr(), MlirToJlm).empty());
}

// A set without an argument to ride on would be dropped by the padding, so it is refused.
TEST_F(AttributeRoundtripTest, TooManyArgumentAttributeSetsIsRejected)
{
  std::vector<AttributeSet> argumentAttributes(3);
  argumentAttributes[2].InsertEnumAttribute(EnumAttribute(Attribute::kind::NoCapture));

  EXPECT_THROW(
      SerializeArgumentAttributes(*Builder_, argumentAttributes, 2, JlmToMlir),
      jlm::util::Error);
}

// An array entry that is not a dictionary is a malformed module rather than a foreign attribute
// that can be skipped.
TEST_F(AttributeRoundtripTest, MalformedArgumentAttributeEntryIsRejected)
{
  auto array = Builder_->getArrayAttr(
      { Builder_->getDictionaryAttr({}), Builder_->getStringAttr("not a dictionary") });

  EXPECT_THROW(DeserializeArgumentAttributes(array, MlirToJlm), jlm::util::Error);
}

TEST_F(AttributeRoundtripTest, ReturnAttributesSurvive)
{
  AttributeSet returnAttributes;
  returnAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::ZExt));

  auto encoded = SerializeResultAttributes(*Builder_, returnAttributes, 3, JlmToMlir);
  ASSERT_EQ(encoded.size(), 3u);

  auto roundtripped = DeserializeReturnAttributes(encoded, MlirToJlm);
  EXPECT_TRUE(roundtripped == returnAttributes);
}

TEST_F(AttributeRoundtripTest, LaterNonEmptyResultAttributeIsRejected)
{
  auto array = Builder_->getArrayAttr(
      { ::mlir::DictionaryAttr::get(Builder_->getContext(), {}),
        Builder_->getDictionaryAttr(
            { Builder_->getNamedAttr("llvm.noalias", Builder_->getUnitAttr()) }) });

  EXPECT_THROW(DeserializeReturnAttributes(array, MlirToJlm), jlm::util::Error);
}

// No return attributes are recorded by absence, whether or not the callable has results.
TEST_F(AttributeRoundtripTest, NoReturnAttributesAreRecordedByAbsence)
{
  EXPECT_FALSE(SerializeResultAttributes(*Builder_, AttributeSet(), 0, JlmToMlir));
  EXPECT_FALSE(SerializeResultAttributes(*Builder_, AttributeSet(), 2, JlmToMlir));
  EXPECT_TRUE(DeserializeReturnAttributes(::mlir::ArrayAttr(), MlirToJlm) == AttributeSet());
}

// A module written before attributes had a declared home is not a malformed module. It simply has
// no attributes, and an absent array is read that way.
TEST_F(AttributeRoundtripTest, AbsentArrayIsNoAttributes)
{
  EXPECT_TRUE(DeserializeArgumentAttributes(::mlir::ArrayAttr(), MlirToJlm).empty());
  EXPECT_TRUE(DeserializeReturnAttributes(::mlir::ArrayAttr(), MlirToJlm) == AttributeSet());

  auto op = CreateFuncOp("f");
  EXPECT_TRUE(DeserializeFunctionAttributes(*op.getOperation(), MlirToJlm) == AttributeSet());
}

// A key that claims an LLVM spelling is one of ours, so a value of the wrong shape is a malformed
// module rather than a foreign attribute that can be skipped.
TEST_F(AttributeRoundtripTest, MalformedAttributeValueIsRejected)
{
  auto dictionary = Builder_->getDictionaryAttr(
      { Builder_->getNamedAttr("llvm.align", Builder_->getStringAttr("not an integer")) });

  EXPECT_THROW(DeserializeAttributeSet(dictionary, MlirToJlm), jlm::util::Error);

  // A flag written with a value rather than as a flag is the same sort of error.
  auto mislabeled = Builder_->getDictionaryAttr(
      { Builder_->getNamedAttr("llvm.noalias", Builder_->getI64IntegerAttr(1)) });
  EXPECT_THROW(DeserializeAttributeSet(mislabeled, MlirToJlm), jlm::util::Error);
}

// Guessing what an unknown LLVM-prefixed key means would silently relabel it, so it fails.
TEST_F(AttributeRoundtripTest, UnknownLlvmPrefixedKindIsRejected)
{
  auto dictionary = Builder_->getDictionaryAttr(
      { Builder_->getNamedAttr("llvm.notAnAttribute", Builder_->getI64IntegerAttr(1)) });

  EXPECT_THROW(DeserializeAttributeSet(dictionary, MlirToJlm), jlm::util::Error);
}

// String attributes cannot take over the namespace reserved for modeled LLVM kinds.
TEST_F(AttributeRoundtripTest, StringAttributeWithLlvmPrefixIsRejected)
{
  AttributeSet attributeSet;
  attributeSet.InsertStringAttribute(StringAttribute("llvm.custom", "value"));

  EXPECT_THROW(SerializeAttributeSet(*Builder_, attributeSet, JlmToMlir), jlm::util::Error);
}

// A non-string value under an unprefixed key is outside the attribute schema, not a foreign
// annotation that can be skipped.
TEST_F(AttributeRoundtripTest, UnprefixedNonStringAttributeIsRejected)
{
  auto dictionary = Builder_->getDictionaryAttr(
      { Builder_->getNamedAttr("target-cpu", Builder_->getI64IntegerAttr(1)) });

  EXPECT_THROW(DeserializeAttributeSet(dictionary, MlirToJlm), jlm::util::Error);
}

// A result array with attributes needs a result slot to ride on.
TEST_F(AttributeRoundtripTest, NonEmptyReturnAttributesWithoutResultsIsRejected)
{
  AttributeSet returnAttributes;
  returnAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::ZExt));

  EXPECT_THROW(
      SerializeResultAttributes(*Builder_, returnAttributes, 0, JlmToMlir),
      jlm::util::Error);
}

TEST_F(AttributeRoundtripTest, UnknownCallingConventionCannotBeEncoded)
{
  auto unknown = static_cast<CallingConvention>(99);

  EXPECT_THROW(SerializeCallingConventionString(*Builder_, unknown), jlm::util::Error);
}

TEST_F(AttributeRoundtripTest, DuplicateAttributeKeyIsRejected)
{
  AttributeSet attributeSet;
  attributeSet.InsertStringAttribute(StringAttribute("target-cpu", "x86-64"));
  attributeSet.InsertStringAttribute(StringAttribute("target-cpu", "aarch64"));

  EXPECT_THROW(SerializeAttributeSet(*Builder_, attributeSet, JlmToMlir), jlm::util::Error);

  auto op = CreateFuncOp("f");
  EXPECT_THROW(
      SetFunctionAttributes(*op.getOperation(), *Builder_, attributeSet, JlmToMlir),
      jlm::util::Error);
  EXPECT_FALSE(op->getAttr("target-cpu"));
}

TEST_F(AttributeRoundtripTest, IntegerAttributeWiderThan64BitsIsRejected)
{
  auto integerAttr = Builder_->getIntegerAttr(Builder_->getIntegerType(128), 1);
  auto dictionary =
      Builder_->getDictionaryAttr({ Builder_->getNamedAttr("llvm.align", integerAttr) });

  EXPECT_THROW(DeserializeAttributeSet(dictionary, MlirToJlm), jlm::util::Error);
}

// A type-carrying attribute whose type the converters cannot represent cannot be described, and
// silently dropping it would change what the attribute means.
TEST_F(AttributeRoundtripTest, UnconvertibleTypeAttributeIsRejected)
{
  AttributeSet parameterAttributes;
  parameterAttributes.InsertTypeAttribute(
      TypeAttribute(Attribute::kind::ByVal, jlm::rvsdg::FunctionType::Create({}, {})));

  EXPECT_THROW(
      SerializeAttributeSet(
          *Builder_,
          parameterAttributes,
          [](const jlm::rvsdg::Type &)
          {
            return ::mlir::Type();
          }),
      jlm::util::Error);
}

// The function attributes are read out of the same dictionary the operation keeps its declared
// fields in, so the fields that belong to the op have to be excluded rather than read as string
// attributes.
TEST_F(AttributeRoundtripTest, FunctionAttributesSkipTheOpsOwnFields)
{
  auto op = CreateFuncOp("f");
  op->setAttr("CConv", Builder_->getStringAttr("fastcc"));
  op->setAttr("arg_attrs", Builder_->getI64IntegerAttr(0));
  op->setAttr("llvm.noreturn", Builder_->getUnitAttr());
  op->setAttr("target-cpu", Builder_->getStringAttr("x86-64"));

  auto attributeSet = DeserializeFunctionAttributes(*op.getOperation(), MlirToJlm);

  AttributeSet expected;
  expected.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoReturn));
  expected.InsertStringAttribute(StringAttribute("target-cpu", "x86-64"));
  EXPECT_TRUE(attributeSet == expected)
      << "an op's own field was read as one of its attributes, or an attribute was missed";
}

TEST_F(AttributeRoundtripTest, FunctionAttributesAreSetOnTheOperation)
{
  auto op = CreateFuncOp("f");

  AttributeSet attributes;
  attributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUnwind));
  attributes.InsertStringAttribute(StringAttribute("target-cpu", "x86-64"));

  SetFunctionAttributes(*op.getOperation(), *Builder_, attributes, JlmToMlir);

  EXPECT_TRUE(op->getAttr("llvm.nounwind"));
  auto stringAttr = op->getAttrOfType<::mlir::StringAttr>("target-cpu");
  ASSERT_TRUE(stringAttr);
  EXPECT_EQ(stringAttr.getValue(), "x86-64");
}

// A function attribute spelling one of the operation's declared fields would clobber it rather
// than join it, so it is refused, whether or not the field is currently set.
TEST_F(AttributeRoundtripTest, FunctionAttributeCollidingWithDeclaredFieldIsRejected)
{
  auto op = CreateFuncOp("f");

  AttributeSet attributes;
  attributes.InsertStringAttribute(StringAttribute("aaa", "earlier"));
  attributes.InsertStringAttribute(StringAttribute("sym_name", "g"));

  EXPECT_THROW(
      SetFunctionAttributes(*op.getOperation(), *Builder_, attributes, JlmToMlir),
      jlm::util::Error);
  EXPECT_FALSE(op->getAttr("aaa")) << "a rejected attribute set was partially applied";

  AttributeSet optionalAttributes;
  optionalAttributes.InsertStringAttribute(StringAttribute("res_attrs", "g"));

  EXPECT_THROW(
      SetFunctionAttributes(*op.getOperation(), *Builder_, optionalAttributes, JlmToMlir),
      jlm::util::Error);
}

TEST_F(AttributeRoundtripTest, ImportFunctionAttributeCollidingWithControlNameIsRejected)
{
  auto op = CreateFuncOp("f");

  AttributeSet functionAttributes;
  functionAttributes.InsertStringAttribute(StringAttribute("cconv", "fast"));
  auto attributeList = AttributeList(functionAttributes, AttributeSet(), {});

  EXPECT_THROW(
      SetImportAttributes(
          *op.getOperation(),
          *Builder_,
          CallingConvention::Fast,
          attributeList,
          0,
          JlmToMlir),
      jlm::util::Error);
  EXPECT_FALSE(op->getAttr("cconv"));
}

TEST_F(AttributeRoundtripTest, CallingConventionSurvivesAsAString)
{
  // The default convention, C, is recorded by absence rather than by a word.
  EXPECT_FALSE(SerializeCallingConventionString(*Builder_, CallingConvention::C));
  auto fast = SerializeCallingConventionString(*Builder_, CallingConvention::Fast);
  ASSERT_TRUE(fast);
  EXPECT_EQ(fast.getValue(), "fastcc");

  EXPECT_TRUE(
      DeserializeCallingConventionString(::mlir::StringAttr()) == CallingConvention::Default);
  EXPECT_TRUE(
      DeserializeCallingConventionString(Builder_->getStringAttr("ccc")) == CallingConvention::C);
  EXPECT_TRUE(DeserializeCallingConventionString(fast) == CallingConvention::Fast);
  EXPECT_TRUE(
      DeserializeCallingConventionString(Builder_->getStringAttr("coldcc"))
      == CallingConvention::Cold);
  EXPECT_TRUE(
      DeserializeCallingConventionString(Builder_->getStringAttr("tailcc"))
      == CallingConvention::Tail);

  auto cold = SerializeCallingConventionString(*Builder_, CallingConvention::Cold);
  ASSERT_TRUE(cold);
  EXPECT_EQ(cold.getValue(), "coldcc");
  auto tail = SerializeCallingConventionString(*Builder_, CallingConvention::Tail);
  ASSERT_TRUE(tail);
  EXPECT_EQ(tail.getValue(), "tailcc");

  // The former short spellings are not valid LLVM names.
  EXPECT_THROW(
      DeserializeCallingConventionString(Builder_->getStringAttr("fast")),
      jlm::util::Error);

  EXPECT_THROW(
      DeserializeCallingConventionString(Builder_->getStringAttr("somethingelse")),
      jlm::util::Error);
}

}
