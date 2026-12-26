/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/CallingConvention.hpp>
#include <jlm/mlir/MLIRAttributes.hpp>
#include <jlm/util/BijectiveMap.hpp>
#include <jlm/util/common.hpp>
#include <jlm/util/strfmt.hpp>

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/IR/BuiltinAttributes.h>

#include <algorithm>
#include <optional>
#include <utility>

namespace jlm::mlir
{

namespace
{

constexpr ::llvm::StringLiteral llvmAttributePrefix("llvm.");

/**
 * The conventions jlm models, keyed by the words LLVM spells them with. The default convention, C,
 * is recorded by absence on encoding but "c" is accepted when decoding.
 */
const util::BijectiveMap<std::string, jlm::llvm::CallingConvention> &
CallingConventionSpellings()
{
  static const util::BijectiveMap<std::string, jlm::llvm::CallingConvention> spellings = {
    { "c", jlm::llvm::CallingConvention::C },
    { "fast", jlm::llvm::CallingConvention::Fast },
    { "cold", jlm::llvm::CallingConvention::Cold },
    { "tail", jlm::llvm::CallingConvention::Tail }
  };
  return spellings;
}

/**
 * Builds a dictionary from named attributes.
 */
::mlir::DictionaryAttr
MakeDictionary(
    ::mlir::MLIRContext * context,
    ::llvm::ArrayRef<::mlir::NamedAttribute> namedAttributes)
{
  ::llvm::SmallVector<::mlir::NamedAttribute> sorted(
      namedAttributes.begin(),
      namedAttributes.end());
  std::sort(
      sorted.begin(),
      sorted.end(),
      [](const ::mlir::NamedAttribute & lhs, const ::mlir::NamedAttribute & rhs)
      {
        return lhs.getName().getValue() < rhs.getName().getValue();
      });

  for (size_t index = 1; index < sorted.size(); index++)
  {
    if (sorted[index - 1].getName() == sorted[index].getName())
    {
      throw util::Error(util::strfmt(
          "Cannot encode two attributes with the same name '",
          sorted[index].getName().getValue().str(),
          "'."));
    }
  }

  return ::mlir::DictionaryAttr::getWithSorted(context, sorted);
}

::mlir::StringAttr
KeyForKind(::mlir::OpBuilder & builder, ::llvm::StringRef spelling)
{
  return builder.getStringAttr((llvmAttributePrefix + ::llvm::StringRef(spelling)).str());
}

std::optional<::llvm::StringRef>
SpellingOfKey(const ::mlir::StringAttr & name)
{
  if (!name.getValue().starts_with(llvmAttributePrefix))
  {
    return std::nullopt;
  }

  return name.getValue().drop_front(llvmAttributePrefix.size());
}

/**
 * Serializes an attribute set into named attributes. Kinds are spelled with LLVM's own names.
 */
::llvm::SmallVector<::mlir::NamedAttribute>
SerializeAttributeSetEntries(
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & attributeSet,
    const JlmToMlirTypeConverter & convertType)
{
  ::llvm::SmallVector<::mlir::NamedAttribute> namedAttributes;
  namedAttributes.reserve(attributeSet.numAttributes());

  for (const auto & attribute : attributeSet.EnumAttributes())
  {
    namedAttributes.push_back(builder.getNamedAttr(
        KeyForKind(builder, jlm::llvm::getAttributeKindName(attribute.kind())),
        builder.getUnitAttr()));
  }

  for (const auto & attribute : attributeSet.IntAttributes())
  {
    namedAttributes.push_back(builder.getNamedAttr(
        KeyForKind(builder, jlm::llvm::getAttributeKindName(attribute.kind())),
        builder.getI64IntegerAttr(static_cast<int64_t>(attribute.value()))));
  }

  for (const auto & attribute : attributeSet.TypeAttributes())
  {
    const auto name = jlm::llvm::getAttributeKindName(attribute.kind());

    auto mlirType = convertType(attribute.type());
    if (!mlirType)
    {
      throw util::Error(util::strfmt(
          "Cannot encode a ",
          name,
          " attribute of type '",
          attribute.type().debug_string(),
          "' because that type cannot be converted to MLIR."));
    }
    namedAttributes.push_back(
        builder.getNamedAttr(KeyForKind(builder, name), ::mlir::TypeAttr::get(mlirType)));
  }

  for (const auto & attribute : attributeSet.StringAttributes())
  {
    if (::llvm::StringRef(attribute.kind()).starts_with(llvmAttributePrefix))
    {
      throw util::Error(util::strfmt(
          "Cannot encode a string attribute named '",
          attribute.kind(),
          "': the name is reserved for LLVM's own attributes."));
    }
    namedAttributes.push_back(
        builder.getNamedAttr(attribute.kind(), builder.getStringAttr(attribute.value())));
  }

  return namedAttributes;
}

}

::mlir::DictionaryAttr
SerializeAttributeSet(
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & attributeSet,
    const JlmToMlirTypeConverter & convertType)
{
  return MakeDictionary(
      builder.getContext(),
      SerializeAttributeSetEntries(builder, attributeSet, convertType));
}

jlm::llvm::AttributeSet
DeserializeAttributeSet(
    ::mlir::DictionaryAttr attributes,
    const MlirToJlmTypeConverter & convertType)
{
  jlm::llvm::AttributeSet attributeSet;
  if (!attributes)
  {
    return attributeSet;
  }

  for (const auto & namedAttribute : attributes)
  {
    auto key = namedAttribute.getName();
    auto value = namedAttribute.getValue();

    auto spelling = SpellingOfKey(key);
    if (!spelling)
    {
      auto stringAttr = ::mlir::dyn_cast<::mlir::StringAttr>(value);
      if (!stringAttr)
      {
        throw util::Error(util::strfmt(
            "Malformed attribute set: expected a string for the unprefixed key '",
            key.str(),
            "'."));
      }
      attributeSet.InsertStringAttribute(
          jlm::llvm::StringAttribute(key.str(), stringAttr.getValue().str()));
      continue;
    }

    auto kind = jlm::llvm::getAttributeKindFromName(*spelling);
    if (!kind)
    {
      throw util::Error(util::strfmt(
          "Unreadable attribute: '",
          key.str(),
          "' is spelled like an LLVM attribute but is not one jlm models."));
    }

    auto expected = jlm::llvm::getAttributeClass(*kind);
    if (expected == jlm::llvm::AttributeClass::Enumeration)
    {
      if (!::mlir::isa<::mlir::UnitAttr>(value))
      {
        throw util::Error(
            util::strfmt("Malformed attribute set: expected a flag for '", key.str(), "'."));
      }
      attributeSet.InsertEnumAttribute(jlm::llvm::EnumAttribute(*kind));
    }
    else if (expected == jlm::llvm::AttributeClass::Integer)
    {
      auto integerAttr = ::mlir::dyn_cast<::mlir::IntegerAttr>(value);
      if (!integerAttr)
      {
        throw util::Error(util::strfmt(
            "Malformed attribute set: expected an integer value for '",
            key.str(),
            "'."));
      }
      if (integerAttr.getValue().getBitWidth() > 64)
      {
        throw util::Error(util::strfmt(
            "Malformed attribute set: integer value for '",
            key.str(),
            "' is wider than 64 bits."));
      }
      attributeSet.InsertIntAttribute(
          jlm::llvm::IntAttribute(*kind, integerAttr.getValue().getZExtValue()));
    }
    else
    {
      auto typeAttr = ::mlir::dyn_cast<::mlir::TypeAttr>(value);
      if (!typeAttr)
      {
        throw util::Error(
            util::strfmt("Malformed attribute set: expected a type value for '", key.str(), "'."));
      }
      auto type = convertType(typeAttr.getValue());
      if (!type)
      {
        throw util::Error(util::strfmt(
            "Cannot decode the type carried by the '",
            key.str(),
            "' attribute because it cannot be converted to jlm."));
      }
      attributeSet.InsertTypeAttribute(jlm::llvm::TypeAttribute(*kind, std::move(type)));
    }
  }

  return attributeSet;
}

void
SetFunctionAttributes(
    ::mlir::Operation & operation,
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & attributeSet,
    const JlmToMlirTypeConverter & convertType)
{
  ::llvm::ArrayRef<::mlir::StringAttr> declaredNames;
  if (auto registered = operation.getRegisteredInfo())
  {
    declaredNames = registered->getAttributeNames();
  }

  auto dictionary = SerializeAttributeSet(builder, attributeSet, convertType);
  for (const auto & attribute : dictionary)
  {
    if (::llvm::is_contained(declaredNames, attribute.getName()))
    {
      throw util::Error(util::strfmt(
          "Cannot encode the function attribute '",
          attribute.getName().getValue().str(),
          "' because the operation declares a field of that name."));
    }
  }

  for (const auto & attribute : dictionary)
    operation.setAttr(attribute.getName(), attribute.getValue());
}

jlm::llvm::AttributeSet
DeserializeFunctionAttributes(
    ::mlir::Operation & operation,
    const MlirToJlmTypeConverter & convertType)
{
  return DeserializeAttributeSet(operation.getDiscardableAttrDictionary(), convertType);
}

::mlir::ArrayAttr
SerializeArgumentAttributes(
    ::mlir::OpBuilder & builder,
    const std::vector<jlm::llvm::AttributeSet> & argumentAttributes,
    size_t numSlots,
    const JlmToMlirTypeConverter & convertType)
{
  if (argumentAttributes.size() > numSlots)
  {
    throw util::Error(util::strfmt(
        "Cannot encode ",
        argumentAttributes.size(),
        " attribute sets for ",
        numSlots,
        " slots."));
  }

  if (argumentAttributes.empty())
  {
    return ::mlir::ArrayAttr();
  }

  ::llvm::SmallVector<::mlir::Attribute> dictionaries;
  dictionaries.reserve(numSlots);
  for (size_t index = 0; index < numSlots; index++)
  {
    if (index < argumentAttributes.size())
    {
      dictionaries.push_back(
          SerializeAttributeSet(builder, argumentAttributes[index], convertType));
    }
    else
    {
      dictionaries.push_back(::mlir::DictionaryAttr::get(builder.getContext(), {}));
    }
  }

  return ::mlir::ArrayAttr::get(builder.getContext(), dictionaries);
}

std::vector<jlm::llvm::AttributeSet>
DeserializeArgumentAttributes(
    ::mlir::ArrayAttr attributes,
    const MlirToJlmTypeConverter & convertType)
{
  std::vector<jlm::llvm::AttributeSet> argumentAttributes;
  if (!attributes)
  {
    return argumentAttributes;
  }

  const auto & elements = attributes.getValue();
  argumentAttributes.reserve(elements.size());
  for (size_t index = 0; index < elements.size(); index++)
  {
    auto dictionary = ::mlir::dyn_cast_or_null<::mlir::DictionaryAttr>(elements[index]);
    if (!dictionary)
    {
      throw util::Error(
          util::strfmt("Malformed attribute array: expected a dictionary at index ", index));
    }

    argumentAttributes.push_back(DeserializeAttributeSet(dictionary, convertType));
  }

  return argumentAttributes;
}

::mlir::ArrayAttr
SerializeResultAttributes(
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & returnAttributes,
    size_t numResults,
    const JlmToMlirTypeConverter & convertType)
{
  // An empty set is recorded by absence, whether or not the callable has results.
  if (returnAttributes.numAttributes() == 0)
  {
    return ::mlir::ArrayAttr();
  }
  return SerializeArgumentAttributes(builder, { returnAttributes }, numResults, convertType);
}

jlm::llvm::AttributeSet
DeserializeReturnAttributes(
    ::mlir::ArrayAttr attributes,
    const MlirToJlmTypeConverter & convertType)
{
  auto sets = DeserializeArgumentAttributes(attributes, convertType);
  for (size_t index = 1; index < sets.size(); index++)
  {
    if (sets[index].numAttributes() != 0)
    {
      throw util::Error(util::strfmt(
          "Malformed result attributes: only the first result can carry attributes, but index ",
          index,
          " is not empty."));
    }
  }
  if (sets.empty())
  {
    return jlm::llvm::AttributeSet();
  }
  return std::move(sets[0]);
}

::mlir::StringAttr
SerializeCallingConventionString(
    ::mlir::OpBuilder & builder,
    jlm::llvm::CallingConvention callingConvention)
{
  if (callingConvention == jlm::llvm::CallingConvention::Default)
  {
    return ::mlir::StringAttr();
  }

  const auto & spellings = CallingConventionSpellings();
  if (!spellings.HasValue(callingConvention))
  {
    throw util::Error(util::strfmt(
        "Cannot encode a calling convention as an attribute: jlm does not model convention ",
        static_cast<int>(callingConvention),
        "."));
  }
  return builder.getStringAttr(spellings.LookupValue(callingConvention));
}

jlm::llvm::CallingConvention
DeserializeCallingConventionString(::mlir::StringAttr callingConvention)
{
  if (!callingConvention)
  {
    return jlm::llvm::CallingConvention::Default;
  }

  const auto & spellings = CallingConventionSpellings();
  auto name = callingConvention.getValue().str();
  if (!spellings.HasKey(name))
  {
    throw util::Error(util::strfmt(
        "Cannot decode a calling convention: '",
        name,
        "' is not a convention jlm models."));
  }
  return spellings.LookupKey(name);
}

}
