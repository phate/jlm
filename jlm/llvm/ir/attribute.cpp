/*
 * Copyright 2020 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/util/BijectiveMap.hpp>
#include <jlm/util/common.hpp>

namespace jlm::llvm
{

static const util::BijectiveMap<Attribute::kind, ::llvm::Attribute::AttrKind> &
getAttributeKindMap()
{
  using ak = ::llvm::Attribute::AttrKind;

  static const util::BijectiveMap<Attribute::kind, ::llvm::Attribute::AttrKind> map({
      { Attribute::kind::None, ak::None },
      { Attribute::kind::AllocAlign, ak::AllocAlign },
      { Attribute::kind::AllocatedPointer, ak::AllocatedPointer },
      { Attribute::kind::AlwaysInline, ak::AlwaysInline },
      { Attribute::kind::Builtin, ak::Builtin },
      { Attribute::kind::Cold, ak::Cold },
      { Attribute::kind::Convergent, ak::Convergent },
      { Attribute::kind::CoroDestroyOnlyWhenComplete, ak::CoroDestroyOnlyWhenComplete },
      { Attribute::kind::DeadOnUnwind, ak::DeadOnUnwind },
      { Attribute::kind::DisableSanitizerInstrumentation, ak::DisableSanitizerInstrumentation },
      { Attribute::kind::FnRetThunkExtern, ak::FnRetThunkExtern },
      { Attribute::kind::Hot, ak::Hot },
      { Attribute::kind::ImmArg, ak::ImmArg },
      { Attribute::kind::InReg, ak::InReg },
      { Attribute::kind::InlineHint, ak::InlineHint },
      { Attribute::kind::JumpTable, ak::JumpTable },
      { Attribute::kind::Memory, ak::Memory },
      { Attribute::kind::MinSize, ak::MinSize },
      { Attribute::kind::MustProgress, ak::MustProgress },
      { Attribute::kind::Naked, ak::Naked },
      { Attribute::kind::Nest, ak::Nest },
      { Attribute::kind::NoAlias, ak::NoAlias },
      { Attribute::kind::NoBuiltin, ak::NoBuiltin },
      { Attribute::kind::NoCallback, ak::NoCallback },
      { Attribute::kind::NoCapture, ak::NoCapture },
      { Attribute::kind::NoCfCheck, ak::NoCfCheck },
      { Attribute::kind::NoDuplicate, ak::NoDuplicate },
      { Attribute::kind::NoFree, ak::NoFree },
      { Attribute::kind::NoImplicitFloat, ak::NoImplicitFloat },
      { Attribute::kind::NoInline, ak::NoInline },
      { Attribute::kind::NoMerge, ak::NoMerge },
      { Attribute::kind::NoProfile, ak::NoProfile },
      { Attribute::kind::NoRecurse, ak::NoRecurse },
      { Attribute::kind::NoRedZone, ak::NoRedZone },
      { Attribute::kind::NoReturn, ak::NoReturn },
      { Attribute::kind::NoSanitizeBounds, ak::NoSanitizeBounds },
      { Attribute::kind::NoSanitizeCoverage, ak::NoSanitizeCoverage },
      { Attribute::kind::NoSync, ak::NoSync },
      { Attribute::kind::NoUndef, ak::NoUndef },
      { Attribute::kind::NoUnwind, ak::NoUnwind },
      { Attribute::kind::NonLazyBind, ak::NonLazyBind },
      { Attribute::kind::NonNull, ak::NonNull },
      { Attribute::kind::NullPointerIsValid, ak::NullPointerIsValid },
      { Attribute::kind::OptForFuzzing, ak::OptForFuzzing },
      { Attribute::kind::OptimizeForDebugging, ak::OptimizeForDebugging },
      { Attribute::kind::OptimizeForSize, ak::OptimizeForSize },
      { Attribute::kind::OptimizeNone, ak::OptimizeNone },
      { Attribute::kind::PresplitCoroutine, ak::PresplitCoroutine },
      { Attribute::kind::ReadNone, ak::ReadNone },
      { Attribute::kind::ReadOnly, ak::ReadOnly },
      { Attribute::kind::Returned, ak::Returned },
      { Attribute::kind::ReturnsTwice, ak::ReturnsTwice },
      { Attribute::kind::SExt, ak::SExt },
      { Attribute::kind::SafeStack, ak::SafeStack },
      { Attribute::kind::SanitizeAddress, ak::SanitizeAddress },
      { Attribute::kind::SanitizeHWAddress, ak::SanitizeHWAddress },
      { Attribute::kind::SanitizeMemTag, ak::SanitizeMemTag },
      { Attribute::kind::SanitizeMemory, ak::SanitizeMemory },
      { Attribute::kind::SanitizeThread, ak::SanitizeThread },
      { Attribute::kind::ShadowCallStack, ak::ShadowCallStack },
      { Attribute::kind::SkipProfile, ak::SkipProfile },
      { Attribute::kind::Speculatable, ak::Speculatable },
      { Attribute::kind::SpeculativeLoadHardening, ak::SpeculativeLoadHardening },
      { Attribute::kind::StackProtect, ak::StackProtect },
      { Attribute::kind::StackProtectReq, ak::StackProtectReq },
      { Attribute::kind::StackProtectStrong, ak::StackProtectStrong },
      { Attribute::kind::StrictFP, ak::StrictFP },
      { Attribute::kind::SwiftAsync, ak::SwiftAsync },
      { Attribute::kind::SwiftError, ak::SwiftError },
      { Attribute::kind::SwiftSelf, ak::SwiftSelf },
      { Attribute::kind::WillReturn, ak::WillReturn },
      { Attribute::kind::Writable, ak::Writable },
      { Attribute::kind::WriteOnly, ak::WriteOnly },
      { Attribute::kind::ZExt, ak::ZExt },
      { Attribute::kind::ByRef, ak::ByRef },
      { Attribute::kind::ByVal, ak::ByVal },
      { Attribute::kind::ElementType, ak::ElementType },
      { Attribute::kind::InAlloca, ak::InAlloca },
      { Attribute::kind::Preallocated, ak::Preallocated },
      { Attribute::kind::StructRet, ak::StructRet },
      { Attribute::kind::Alignment, ak::Alignment },
      { Attribute::kind::AllocKind, ak::AllocKind },
      { Attribute::kind::AllocSize, ak::AllocSize },
      { Attribute::kind::Dereferenceable, ak::Dereferenceable },
      { Attribute::kind::DereferenceableOrNull, ak::DereferenceableOrNull },
      { Attribute::kind::NoFPClass, ak::NoFPClass },
      { Attribute::kind::StackAlignment, ak::StackAlignment },
      { Attribute::kind::UWTable, ak::UWTable },
      { Attribute::kind::VScaleRange, ak::VScaleRange },
      { Attribute::kind::EndAttrKinds, ak::EndAttrKinds },
  });
  return map;
}

::llvm::Attribute::AttrKind
convertAttributeKindToLlvm(Attribute::kind kind)
{
  return getAttributeKindMap().LookupKey(kind);
}

Attribute::kind
convertAttributeKindFromLlvm(::llvm::Attribute::AttrKind kind)
{
  return getAttributeKindMap().LookupValue(kind);
}

std::string_view
getAttributeKindName(Attribute::kind kind)
{
  // The sentinel enum values are not real attributes
  JLM_ASSERT(kind != Attribute::kind::None);
  JLM_ASSERT(kind != Attribute::kind::EndAttrKinds);

  auto name = ::llvm::Attribute::getNameFromAttrKind(convertAttributeKindToLlvm(kind));
  return std::string_view(name.data(), name.size());
}

std::optional<Attribute::kind>
getAttributeKindFromName(std::string_view name)
{
  auto llvmKind = ::llvm::Attribute::getAttrKindFromName(name);
  if (llvmKind == ::llvm::Attribute::AttrKind::None)
  {
    return std::nullopt;
  }

  return convertAttributeKindFromLlvm(llvmKind);
}

AttributeClass
getAttributeClass(Attribute::kind kind)
{
  auto llvmKind = convertAttributeKindToLlvm(kind);
  if (::llvm::Attribute::isEnumAttrKind(llvmKind))
  {
    return AttributeClass::Enumeration;
  }
  else if (::llvm::Attribute::isIntAttrKind(llvmKind))
  {
    return AttributeClass::Integer;
  }
  else if (::llvm::Attribute::isTypeAttrKind(llvmKind))
  {
    return AttributeClass::Type;
  }

  JLM_UNREACHABLE("Attribute with unknown class");
}

Attribute::~Attribute() noexcept = default;

StringAttribute::~StringAttribute() noexcept = default;

bool
StringAttribute::operator==(const Attribute & other) const
{
  auto sa = dynamic_cast<const StringAttribute *>(&other);
  return sa && sa->kind() == kind() && sa->value() == value();
}

EnumAttribute::~EnumAttribute() noexcept = default;

EnumAttribute::EnumAttribute(Attribute::kind kind)
    : kind_(kind)
{
  JLM_ASSERT(getAttributeClass(kind) == AttributeClass::Enumeration);
}

bool
EnumAttribute::operator==(const Attribute & other) const
{
  auto ea = dynamic_cast<const EnumAttribute *>(&other);
  return ea && ea->kind() == kind();
}

IntAttribute::~IntAttribute() noexcept = default;

IntAttribute::IntAttribute(Attribute::kind kind, uint64_t value)
    : kind_(kind),
      value_(value)
{
  JLM_ASSERT(getAttributeClass(kind) == AttributeClass::Integer);
}

bool
IntAttribute::operator==(const Attribute & other) const
{
  auto ia = dynamic_cast<const IntAttribute *>(&other);
  return ia && ia->kind() == kind() && ia->value() == value();
}

TypeAttribute::~TypeAttribute() noexcept = default;

TypeAttribute::TypeAttribute(Attribute::kind kind, std::shared_ptr<const jlm::rvsdg::Type> type)
    : kind_(kind),
      type_(std::move(type))
{
  JLM_ASSERT(getAttributeClass(kind) == AttributeClass::Type);
}

bool
TypeAttribute::operator==(const Attribute & other) const
{
  auto ta = dynamic_cast<const TypeAttribute *>(&other);
  return ta && ta->kind() == kind() && ta->type() == type();
}

AttributeSet::EnumAttributeRange
AttributeSet::EnumAttributes() const
{
  return EnumAttributes_.Items();
}

AttributeSet::IntAttributeRange
AttributeSet::IntAttributes() const
{
  return IntAttributes_.Items();
}

AttributeSet::TypeAttributeRange
AttributeSet::TypeAttributes() const
{
  return TypeAttributes_.Items();
}

AttributeSet::StringAttributeRange
AttributeSet::StringAttributes() const
{
  return StringAttributes_.Items();
}

}
