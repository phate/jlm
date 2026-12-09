/*
 * Copyright 2024 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/rvsdg/TestType.hpp>

#include <cassert>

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

  for (int k = 0; k < static_cast<int>(Attribute::kind::EndAttrKinds); k++)
  {
    auto kind = static_cast<Attribute::kind>(k);
    EXPECT_EQ(ConvertAttributeKind(ConvertAttributeKind(kind)), kind);
  }

  for (int k = static_cast<int>(::llvm::Attribute::AttrKind::None);
       k < static_cast<int>(::llvm::Attribute::AttrKind::EndAttrKinds);
       k++)
  {
    auto kind = static_cast<::llvm::Attribute::AttrKind>(k);
    EXPECT_EQ(ConvertAttributeKind(ConvertAttributeKind(kind)), kind);
  }
}

TEST(AttributeTests, TestAttributeKindName)
{
  using namespace jlm::llvm;

  // Every kind in the map is spellable, and the spelling resolves back onto the kind
  for (int k = 0; k < static_cast<int>(Attribute::kind::EndAttrKinds); k++)
  {
    auto kind = static_cast<Attribute::kind>(k);
    auto name = GetAttributeKindName(kind);
    if (kind == Attribute::kind::None)
    {
      EXPECT_FALSE(name);
      continue;
    }
    ASSERT_TRUE(name) << "kind " << k << " has no spelling";
    EXPECT_EQ(GetAttributeKindFromName(*name), kind);
  }

  EXPECT_FALSE(GetAttributeKindFromName("notAnAttribute"));
}

TEST(AttributeTests, TestAttributeClass)
{
  using namespace jlm::llvm;

  EXPECT_EQ(GetAttributeClass(Attribute::kind::NoUnwind), AttributeClass::enumeration);
  EXPECT_EQ(GetAttributeClass(Attribute::kind::Alignment), AttributeClass::integer);
  EXPECT_EQ(GetAttributeClass(Attribute::kind::ByVal), AttributeClass::type);

  // None and EndAttrKinds name no attribute, so they belong to no class
  EXPECT_FALSE(GetAttributeClass(Attribute::kind::None));
  EXPECT_FALSE(GetAttributeClass(Attribute::kind::EndAttrKinds));
}
