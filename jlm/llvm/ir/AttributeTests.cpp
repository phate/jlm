/*
 * Copyright 2024 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/rvsdg/TestType.hpp>

#include <cassert>
#include <type_traits>

TEST(AttributeTests, TestEquality)
{
  using namespace jlm::llvm;

  // Arrange
  auto valueType = jlm::rvsdg::TestType::createValueType();

  EnumAttribute enumAttribute1(Attribute::kind::AllocAlign);
  EnumAttribute enumAttribute2(Attribute::kind::AlwaysInline);

  IntAttribute intAttribute1(Attribute::kind::Alignment, 4);
  IntAttribute intAttribute2(Attribute::kind::AllocSize, 8);

  StringAttribute stringAttribute1("myKind1", "myValue");
  StringAttribute stringAttribute2("myKind2", "myValue");

  TypeAttribute typeAttribute1(Attribute::kind::ByRef, valueType);
  TypeAttribute typeAttribute2(Attribute::kind::ByVal, valueType);

  AttributeSet set1;
  set1.InsertEnumAttribute(enumAttribute1);
  set1.InsertIntAttribute(intAttribute1);
  set1.InsertStringAttribute(stringAttribute1);
  set1.InsertTypeAttribute(typeAttribute1);

  AttributeSet set2;
  set2.InsertEnumAttribute(enumAttribute2);
  set2.InsertIntAttribute(intAttribute2);
  set2.InsertStringAttribute(stringAttribute2);
  set2.InsertTypeAttribute(typeAttribute2);

  AttributeSet set3;
  set3.InsertEnumAttribute(enumAttribute1);
  set3.InsertIntAttribute(intAttribute1);
  set3.InsertStringAttribute(stringAttribute1);
  set3.InsertTypeAttribute(typeAttribute1);

  // Act & Assert
  EXPECT_EQ(set1, set1);
  EXPECT_NE(set1, set2);
  EXPECT_EQ(set1, set3);

  EXPECT_EQ(set2, set2);
  EXPECT_NE(set2, set3);

  EXPECT_EQ(set3, set3);
}

TEST(AttributeTests, TestAttributeKindBijection)
{
  using namespace jlm::llvm;
  using ak = llvm::Attribute::AttrKind;

  for (int k = ak::None; k != ak::EndAttrKinds; k++)
  {
    auto attributeKind = static_cast<ak>(k);
    auto toJlm = convertAttributeKindFromLlvm(attributeKind);
    auto toLlvm = convertAttributeKindToLlvm(toJlm);

    EXPECT_EQ(attributeKind, toLlvm);
  }
}

TEST(AttributeTests, TestAttributeKindName)
{
  using namespace jlm::llvm;

  // Every kind in the map is spellable, and the spelling resolves back onto the kind
  auto kind = Attribute::kind::None;
  while (true)
  {
    auto next = static_cast<std::underlying_type_t<Attribute::kind>>(kind) + 1;
    kind = static_cast<Attribute::kind>(next);

    if (kind == Attribute::kind::EndAttrKinds)
      break;

    auto name = getAttributeKindName(kind);
    auto roundtripKind = getAttributeKindFromName(name);
    EXPECT_TRUE(roundtripKind.has_value());
    EXPECT_EQ(kind, *roundtripKind);
  }

  EXPECT_FALSE(getAttributeKindFromName("notAnAttribute"));
}

TEST(AttributeTests, TestAttributeClass)
{
  using namespace jlm::llvm;

  EXPECT_EQ(getAttributeClass(Attribute::kind::NoUnwind), AttributeClass::Enumeration);
  EXPECT_EQ(getAttributeClass(Attribute::kind::Alignment), AttributeClass::Integer);
  EXPECT_EQ(getAttributeClass(Attribute::kind::ByVal), AttributeClass::Type);
}

TEST(AttributeTests, TestParameterAttributeListCanonicalization)
{
  using namespace jlm::llvm;

  AttributeSet nonEmpty;
  nonEmpty.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUnwind));

  // Trailing empty sets carry no attributes and are trimmed.
  AttributeList trailing(
      AttributeSet(),
      AttributeSet(),
      { nonEmpty, AttributeSet(), AttributeSet() });
  EXPECT_EQ(trailing.numParametersWithSets(), 1u);
  EXPECT_EQ(trailing.getParameterAttributes(0), nonEmpty);

  // A non-empty list keeps one empty set, distinguishing it from an empty list.
  AttributeList onlyEmpty(AttributeSet(), AttributeSet(), { AttributeSet(), AttributeSet() });
  EXPECT_EQ(onlyEmpty.numParametersWithSets(), 1u);
  EXPECT_EQ(onlyEmpty.getParameterAttributes(0), AttributeSet());

  AttributeList empty(AttributeSet(), AttributeSet(), {});
  EXPECT_EQ(empty.numParametersWithSets(), 0u);

  // Mutators restore the canonical form as well.
  AttributeList resized(AttributeSet(), AttributeSet(), {});
  resized.setNumParametersWithSets(3);
  EXPECT_EQ(resized.numParametersWithSets(), 1u);
  resized.setParameterAttributes(0, nonEmpty);
  resized.setNumParametersWithSets(2);
  EXPECT_EQ(resized.numParametersWithSets(), 1u);
  EXPECT_EQ(resized.getParameterAttributes(0), nonEmpty);
  resized.setParameterAttributes(0, AttributeSet());
  EXPECT_EQ(resized.numParametersWithSets(), 1u);
  EXPECT_EQ(resized.getParameterAttributes(0), AttributeSet());
}
