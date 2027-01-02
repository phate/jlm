/*
 * Copyright 2020 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_IR_ATTRIBUTE_HPP
#define JLM_LLVM_IR_ATTRIBUTE_HPP

#include <jlm/rvsdg/type.hpp>
#include <jlm/util/common.hpp>
#include <jlm/util/HashSet.hpp>

#include <llvm/IR/Attributes.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace jlm::llvm
{

/** \brief Attribute
 */
class Attribute
{
public:
  enum class kind
  {
    None, ///< No attributes have been set

    AllocAlign,
    AllocatedPointer,
    AlwaysInline,
    Builtin,
    Cold,
    Convergent,
    CoroDestroyOnlyWhenComplete,
    DeadOnUnwind,
    DisableSanitizerInstrumentation,
    FnRetThunkExtern,
    Hot,
    ImmArg,
    InReg,
    InlineHint,
    JumpTable,
    Memory,
    MinSize,
    MustProgress,
    Naked,
    Nest,
    NoAlias,
    NoBuiltin,
    NoCallback,
    NoCapture,
    NoCfCheck,
    NoDuplicate,
    NoFree,
    NoImplicitFloat,
    NoInline,
    NoMerge,
    NoProfile,
    NoRecurse,
    NoRedZone,
    NoReturn,
    NoSanitizeBounds,
    NoSanitizeCoverage,
    NoSync,
    NoUndef,
    NoUnwind,
    NonLazyBind,
    NonNull,
    NullPointerIsValid,
    OptForFuzzing,
    OptimizeForDebugging,
    OptimizeForSize,
    OptimizeNone,
    PresplitCoroutine,
    ReadNone,
    ReadOnly,
    Returned,
    ReturnsTwice,
    SExt,
    SafeStack,
    SanitizeAddress,
    SanitizeHWAddress,
    SanitizeMemTag,
    SanitizeMemory,
    SanitizeThread,
    ShadowCallStack,
    SkipProfile,
    Speculatable,
    SpeculativeLoadHardening,
    StackProtect,
    StackProtectReq,
    StackProtectStrong,
    StrictFP,
    SwiftAsync,
    SwiftError,
    SwiftSelf,
    WillReturn,
    Writable,
    WriteOnly,
    ZExt,

    ByRef,
    ByVal,
    ElementType,
    InAlloca,
    Preallocated,
    StructRet,

    Alignment,
    AllocKind,
    AllocSize,
    Dereferenceable,
    DereferenceableOrNull,
    NoFPClass,
    StackAlignment,
    UWTable,
    VScaleRange,

    EndAttrKinds ///< Sentinel value useful for loops
  };

  virtual ~Attribute() noexcept;

  virtual bool
  operator==(const Attribute &) const = 0;

  virtual bool
  operator!=(const Attribute & other) const
  {
    return !operator==(other);
  }
};

/** \brief String attribute
 */
class StringAttribute final : public Attribute
{
public:
  ~StringAttribute() noexcept override;

  StringAttribute(const std::string & kind, const std::string & value)
      : kind_(kind),
        value_(value)
  {}

  [[nodiscard]] const std::string &
  kind() const noexcept
  {
    return kind_;
  }

  [[nodiscard]] const std::string &
  value() const noexcept
  {
    return value_;
  }

  bool
  operator==(const Attribute &) const override;

private:
  std::string kind_;
  std::string value_;
};

/** \brief Enum attribute
 */
class EnumAttribute final : public Attribute
{
public:
  ~EnumAttribute() noexcept override;

  explicit EnumAttribute(Attribute::kind kind);

  [[nodiscard]] const Attribute::kind &
  kind() const noexcept
  {
    return kind_;
  }

  bool
  operator==(const Attribute &) const override;

private:
  Attribute::kind kind_;
};

/** \brief Integer attribute
 */
class IntAttribute final : public Attribute
{
public:
  ~IntAttribute() noexcept override;

  IntAttribute(Attribute::kind kind, uint64_t value);

  [[nodiscard]] const Attribute::kind &
  kind() const noexcept
  {
    return kind_;
  }

  [[nodiscard]] uint64_t
  value() const noexcept
  {
    return value_;
  }

  bool
  operator==(const Attribute &) const override;

private:
  Attribute::kind kind_;
  uint64_t value_;
};

/** \brief Type attribute
 */
class TypeAttribute final : public Attribute
{
public:
  ~TypeAttribute() noexcept override;

  TypeAttribute(Attribute::kind kind, std::shared_ptr<const jlm::rvsdg::Type> type);

  [[nodiscard]] const Attribute::kind &
  kind() const noexcept
  {
    return kind_;
  }

  [[nodiscard]] const jlm::rvsdg::Type &
  type() const noexcept
  {
    return *type_;
  }

  bool
  operator==(const Attribute &) const override;

private:
  Attribute::kind kind_;
  std::shared_ptr<const jlm::rvsdg::Type> type_;
};

/**
 * Convert from a Attribute::kind value to LLVM's own AttrKind
 */
[[nodiscard]] ::llvm::Attribute::AttrKind
convertAttributeKindToLlvm(Attribute::kind kind);

/**
 * Convert a value of LLVM's own AttrKind to Attribute::kind
 */
[[nodiscard]] Attribute::kind
convertAttributeKindFromLlvm(::llvm::Attribute::AttrKind kind);

/**
 * Returns the LLVM spelling of the given attribute kind ("align", "zeroext", ...).
 * @param kind the attribute kind
 * @pre the kind must be a valid enum value, and not the "None" or "EndAttrKinds" sentinels
 *
 * @return the LLVM name of the attribute kind
 */
[[nodiscard]] std::string_view
getAttributeKindName(Attribute::kind kind);

/**
 * Maps the exact LLVM spelling of an attribute kind back to the kind.
 *
 * @return the attribute kind for the given spelling, or nullopt if unknown
 */
[[nodiscard]] std::optional<Attribute::kind>
getAttributeKindFromName(std::string_view spelling);

/**
 * Each attribute kind has a class, indicating if the attribute has extra data associated with it.
 */
enum class AttributeClass
{
  Enumeration,
  Integer,
  Type
};

/**
 * Get the AttributeClass of the given attribute kind
 * @param kind the attribute kind in question
 * @pre the kind must be a valid enum value, and not the "None" or "EndAttrKinds" sentinels
 *
 * @return the class of the attribute kind
 */
[[nodiscard]] AttributeClass
getAttributeClass(Attribute::kind kind);

}

namespace jlm::util
{

template<>
struct Hash<jlm::llvm::EnumAttribute>
{
  std::size_t
  operator()(const jlm::llvm::EnumAttribute & attribute) const noexcept
  {
    return std::hash<jlm::llvm::Attribute::kind>()(attribute.kind());
  }
};

template<>
struct Hash<jlm::llvm::IntAttribute>
{
  std::size_t
  operator()(const jlm::llvm::IntAttribute & attribute) const noexcept
  {
    auto kindHash = std::hash<jlm::llvm::Attribute::kind>()(attribute.kind());
    auto valueHash = std::hash<uint64_t>()(attribute.value());
    return util::CombineHashes(kindHash, valueHash);
  }
};

template<>
struct Hash<jlm::llvm::StringAttribute>
{
  std::size_t
  operator()(const jlm::llvm::StringAttribute & attribute) const noexcept
  {
    auto kindHash = std::hash<std::string>()(attribute.kind());
    auto valueHash = std::hash<std::string>()(attribute.value());
    return util::CombineHashes(kindHash, valueHash);
  }
};

template<>
struct Hash<jlm::llvm::TypeAttribute>
{
  std::size_t
  operator()(const jlm::llvm::TypeAttribute & attribute) const noexcept
  {
    auto kindHash = std::hash<jlm::llvm::Attribute::kind>()(attribute.kind());
    auto typeHash = attribute.type().ComputeHash();
    return util::CombineHashes(kindHash, typeHash);
  }
};

}

namespace jlm::llvm
{

/** \brief Attribute set
 */
class AttributeSet final
{
  using EnumAttributeHashSet = util::HashSet<EnumAttribute>;
  using IntAttributeHashSet = util::HashSet<IntAttribute>;
  using TypeAttributeHashSet = util::HashSet<TypeAttribute>;
  using StringAttributeHashSet = util::HashSet<StringAttribute>;

  using EnumAttributeRange = util::IteratorRange<EnumAttributeHashSet::ItemConstIterator>;
  using IntAttributeRange = util::IteratorRange<IntAttributeHashSet::ItemConstIterator>;
  using TypeAttributeRange = util::IteratorRange<TypeAttributeHashSet::ItemConstIterator>;
  using StringAttributeRange = util::IteratorRange<StringAttributeHashSet::ItemConstIterator>;

public:
  [[nodiscard]] EnumAttributeRange
  EnumAttributes() const;

  [[nodiscard]] IntAttributeRange
  IntAttributes() const;

  [[nodiscard]] TypeAttributeRange
  TypeAttributes() const;

  [[nodiscard]] StringAttributeRange
  StringAttributes() const;

  void
  InsertEnumAttribute(const EnumAttribute & attribute)
  {
    EnumAttributes_.insert(attribute);
  }

  void
  InsertIntAttribute(const IntAttribute & attribute)
  {
    IntAttributes_.insert(attribute);
  }

  void
  InsertTypeAttribute(const TypeAttribute & attribute)
  {
    TypeAttributes_.insert(attribute);
  }

  void
  InsertStringAttribute(const StringAttribute & attribute)
  {
    StringAttributes_.insert(attribute);
  }

  bool
  operator==(const AttributeSet & other) const noexcept
  {
    return IntAttributes_ == other.IntAttributes_ && EnumAttributes_ == other.EnumAttributes_
        && TypeAttributes_ == other.TypeAttributes_ && StringAttributes_ == other.StringAttributes_;
  }

  bool
  operator!=(const AttributeSet & other) const noexcept
  {
    return !(*this == other);
  }

  [[nodiscard]] size_t
  numAttributes() const noexcept
  {
    return EnumAttributes_.Size() + TypeAttributes_.Size() + StringAttributes_.Size()
         + IntAttributes_.Size();
  }

private:
  EnumAttributeHashSet EnumAttributes_{};
  IntAttributeHashSet IntAttributes_{};
  TypeAttributeHashSet TypeAttributes_{};
  StringAttributeHashSet StringAttributes_{};
};

/**
 * Collection of attributes on a function, its return value, and its parameters.
 * Corresponds to <code>llvm::AttributeList</code>.
 *
 * Trailing empty parameter attribute sets are trimmed, as they cannot be represented
 * distinctly. A non-empty list keeps at least one set, preserving the difference between
 * an empty list and a list with one empty set.
 */
class AttributeList final
{
public:
  AttributeList(
      AttributeSet functionAttributes,
      AttributeSet returnAttributes,
      std::vector<AttributeSet> parameterAttributes)
      : returnAttributes_(std::move(returnAttributes)),
        functionAttributes_(std::move(functionAttributes)),
        parameterAttributes_(std::move(parameterAttributes))
  {
    NormalizeParameterAttributes(parameterAttributes_);
  }

  [[nodiscard]] AttributeSet &
  getFunctionAttributes() noexcept
  {
    return functionAttributes_;
  }

  [[nodiscard]] const AttributeSet &
  getFunctionAttributes() const noexcept
  {
    return functionAttributes_;
  }

  void
  setFunctionAttributes(AttributeSet functionAttributes)
  {
    functionAttributes_ = std::move(functionAttributes);
  }

  [[nodiscard]] AttributeSet &
  getReturnAttributes() noexcept
  {
    return returnAttributes_;
  }

  [[nodiscard]] const AttributeSet &
  getReturnAttributes() const noexcept
  {
    return returnAttributes_;
  }

  void
  setReturnAttributes(AttributeSet returnAttributes)
  {
    returnAttributes_ = std::move(returnAttributes);
  }

  /**
   * @return the number of AttributeSets defined for function parameters.
   * A list with N parameter sets correspond to the first N parameters of the function.
   * The list is canonical: trailing empty sets are trimmed, except that a non-empty list
   * keeps at least one set.
   */
  size_t
  numParametersWithSets() const noexcept
  {
    return parameterAttributes_.size();
  }

  /**
   * Resizes the parameter attribute list and restores its canonical form.
   * If the number is higher than before, empty attribute sets are added.
   * If it is lower, the last attribute sets are erased.
   * Trailing empty sets are trimmed afterwards, so the resulting size can be smaller
   * than numParameters.
   * @param numParameters the new number of parameters to have attribute sets for
   */
  void
  setNumParametersWithSets(size_t numParameters)
  {
    parameterAttributes_.resize(numParameters);
    NormalizeParameterAttributes(parameterAttributes_);
  }

  [[nodiscard]] AttributeSet &
  getParameterAttributes(size_t parameter) noexcept
  {
    JLM_ASSERT(parameter <= parameterAttributes_.size());
    return parameterAttributes_[parameter];
  }

  [[nodiscard]] const AttributeSet &
  getParameterAttributes(size_t parameter) const noexcept
  {
    JLM_ASSERT(parameter <= parameterAttributes_.size());
    return parameterAttributes_[parameter];
  }

  void
  setParameterAttributes(size_t parameter, AttributeSet attributes)
  {
    JLM_ASSERT(parameter <= parameterAttributes_.size());
    parameterAttributes_[parameter] = std::move(attributes);
    NormalizeParameterAttributes(parameterAttributes_);
  }

  bool
  operator==(const AttributeList & other) const noexcept
  {
    return returnAttributes_ == other.returnAttributes_
        && functionAttributes_ == other.functionAttributes_
        && parameterAttributes_ == other.parameterAttributes_;
  }

  bool
  operator!=(const AttributeList & other) const noexcept
  {
    return !(*this == other);
  }

  static AttributeList
  createEmptyList()
  {
    return AttributeList(AttributeSet(), AttributeSet(), std::vector<AttributeSet>());
  }

private:
  static void
  NormalizeParameterAttributes(std::vector<AttributeSet> & parameterAttributes) noexcept
  {
    while (parameterAttributes.size() > 1 && parameterAttributes.back().numAttributes() == 0)
      parameterAttributes.pop_back();
  }

  AttributeSet returnAttributes_{};
  AttributeSet functionAttributes_{};
  std::vector<AttributeSet> parameterAttributes_{};
};

}

#endif
