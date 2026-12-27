/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/CallingConvention.hpp>
#include <jlm/mlir/MLIRAttributes.hpp>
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
constexpr ::llvm::StringLiteral cconvAttributeName("cconv");
constexpr ::llvm::StringLiteral argAttrsAttributeName("arg_attrs");
constexpr ::llvm::StringLiteral resAttrsAttributeName("res_attrs");

::llvm::ArrayRef<::llvm::StringRef>
ImportReservedNames()
{
  static const ::llvm::StringRef names[] = {
    cconvAttributeName,
    argAttrsAttributeName,
    resAttrsAttributeName,
  };
  return names;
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

jlm::llvm::AttributeSet
DeserializeAttributeSetEntries(
    ::mlir::DictionaryAttr attributes,
    const MlirToJlmTypeConverter & convertType,
    ::llvm::ArrayRef<::llvm::StringRef> ignoredNames)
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

    if (!ignoredNames.empty()
        && ::llvm::is_contained(ignoredNames, ::llvm::StringRef(key.getValue())))
    {
      continue;
    }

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
  return DeserializeAttributeSetEntries(attributes, convertType, {});
}

void
SetFunctionAttributes(
    ::mlir::Operation & operation,
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & attributeSet,
    const JlmToMlirTypeConverter & convertType,
    ::llvm::ArrayRef<::llvm::StringRef> reservedNames)
{
  ::llvm::ArrayRef<::mlir::StringAttr> declaredNames;
  if (auto registered = operation.getRegisteredInfo())
  {
    declaredNames = registered->getAttributeNames();
  }

  auto dictionary = SerializeAttributeSet(builder, attributeSet, convertType);
  for (const auto & attribute : dictionary)
  {
    const auto name = attribute.getName();
    if (::llvm::is_contained(declaredNames, name)
        || ::llvm::is_contained(reservedNames, ::llvm::StringRef(name.getValue())))
    {
      throw util::Error(util::strfmt(
          "Cannot encode the function attribute '",
          name.getValue().str(),
          "' because the operation declares or reserves a field of that name."));
    }
  }

  for (const auto & attribute : dictionary)
    operation.setDiscardableAttr(attribute.getName(), attribute.getValue());
}

jlm::llvm::AttributeSet
DeserializeFunctionAttributes(
    ::mlir::Operation & operation,
    const MlirToJlmTypeConverter & convertType,
    ::llvm::ArrayRef<::llvm::StringRef> ignoredNames)
{
  return DeserializeAttributeSetEntries(
      operation.getDiscardableAttrDictionary(),
      convertType,
      ignoredNames);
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

void
SetImportAttributes(
    ::mlir::Operation & operation,
    ::mlir::OpBuilder & builder,
    jlm::llvm::CallingConvention callingConvention,
    const jlm::llvm::AttributeList & attributeList,
    size_t numResults,
    const JlmToMlirTypeConverter & convertType)
{
  std::vector<jlm::llvm::AttributeSet> parameterAttributes;
  parameterAttributes.reserve(attributeList.numParametersWithSets());
  for (size_t index = 0; index < attributeList.numParametersWithSets(); index++)
  {
    parameterAttributes.push_back(attributeList.getParameterAttributes(index));
  }

  auto cconv = SerializeCallingConventionString(builder, callingConvention);
  auto argAttrs = SerializeArgumentAttributes(
      builder,
      parameterAttributes,
      parameterAttributes.size(),
      convertType);
  auto resAttrs = SerializeResultAttributes(
      builder,
      attributeList.getReturnAttributes(),
      numResults,
      convertType);

  SetFunctionAttributes(
      operation,
      builder,
      attributeList.getFunctionAttributes(),
      convertType,
      ImportReservedNames());

  if (cconv)
  {
    operation.setAttr(cconvAttributeName, cconv);
  }
  if (argAttrs)
  {
    operation.setAttr(argAttrsAttributeName, argAttrs);
  }
  if (resAttrs)
  {
    operation.setAttr(resAttrsAttributeName, resAttrs);
  }
}

std::pair<jlm::llvm::CallingConvention, jlm::llvm::AttributeList>
DeserializeImportAttributes(
    ::mlir::Operation & operation,
    size_t numParameters,
    size_t numResults,
    const MlirToJlmTypeConverter & convertType)
{
  auto readOptionalArray = [&](::llvm::StringRef name) -> ::mlir::ArrayAttr
  {
    auto attribute = operation.getAttr(name);
    if (!attribute)
    {
      return {};
    }
    auto array = ::mlir::dyn_cast<::mlir::ArrayAttr>(attribute);
    if (!array)
    {
      throw util::Error(
          util::strfmt("Malformed import attribute: expected an array for '", name.str(), "'."));
    }
    return array;
  };

  ::mlir::StringAttr cconvString;
  if (auto cconvAttribute = operation.getAttr(cconvAttributeName))
  {
    cconvString = ::mlir::dyn_cast<::mlir::StringAttr>(cconvAttribute);
    if (!cconvString)
    {
      throw util::Error("Malformed import attribute: expected a string for 'cconv'.");
    }
  }

  auto argAttrs = readOptionalArray(argAttrsAttributeName);
  auto resAttrs = readOptionalArray(resAttrsAttributeName);
  if (resAttrs && resAttrs.size() != numResults)
  {
    throw util::Error(util::strfmt(
        "Malformed import result attributes: expected ",
        numResults,
        " entries, got ",
        resAttrs.size(),
        "."));
  }

  auto parameterAttributes = DeserializeArgumentAttributes(argAttrs, convertType);
  for (size_t index = numParameters; index < parameterAttributes.size(); index++)
  {
    if (parameterAttributes[index].numAttributes() != 0)
    {
      throw util::Error(util::strfmt(
          "Import carries parameter attributes on argument ",
          index,
          ", but has only ",
          numParameters,
          " parameters."));
    }
  }

  auto functionAttributes =
      DeserializeFunctionAttributes(operation, convertType, ImportReservedNames());
  auto returnAttributes = DeserializeReturnAttributes(resAttrs, convertType);
  auto callingConvention = DeserializeCallingConventionString(cconvString);

  return { callingConvention,
           jlm::llvm::AttributeList(
               std::move(functionAttributes),
               std::move(returnAttributes),
               std::move(parameterAttributes)) };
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

  return builder.getStringAttr(jlm::llvm::callingConventionToString(callingConvention));
}

jlm::llvm::CallingConvention
DeserializeCallingConventionString(::mlir::StringAttr callingConvention)
{
  if (!callingConvention)
  {
    return jlm::llvm::CallingConvention::Default;
  }

  auto name = callingConvention.getValue();
  auto decoded = jlm::llvm::callingConventionFromString(name);
  if (!decoded)
  {
    throw util::Error(util::strfmt(
        "Cannot decode a calling convention: '",
        name.str(),
        "' is not a convention jlm models."));
  }
  return *decoded;
}

}
