/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/GeneralIntrinsicOperations.hpp>

namespace jlm::llvm
{

IsConstantOperation::~IsConstantOperation() noexcept = default;

bool
IsConstantOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const IsConstantOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
IsConstantOperation::debug_string() const
{
  return util::strfmt("IsConstant[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
IsConstantOperation::copy() const
{
  return std::make_unique<IsConstantOperation>(*this);
}

PtrMaskOperation::~PtrMaskOperation() noexcept = default;

bool
PtrMaskOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const PtrMaskOperation *>(&other);
  return operation && *operation->getPtrOperandType() == *getPtrOperandType()
      && *operation->getMaskOperandType() == *getMaskOperandType();
}

std::string
PtrMaskOperation::debug_string() const
{
  return util::strfmt("PtrMask[", getMaskOperandType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
PtrMaskOperation::copy() const
{
  return std::make_unique<PtrMaskOperation>(*this);
}

void
PtrMaskOperation::checkOperandTypes(
    const std::shared_ptr<const rvsdg::Type> & ptrType,
    const std::shared_ptr<const rvsdg::Type> & maskType)
{
  if (is<PointerType>(ptrType))
  {
    if (is<IntegerType>(maskType))
      return;

    throw std::runtime_error(
        "PtrMaskOperation::checkOperandTypes: Expected scalar integer mask type.");
  }

  const auto ptrVectorType = std::dynamic_pointer_cast<const VectorType>(ptrType);
  const auto maskVectorType = std::dynamic_pointer_cast<const VectorType>(maskType);
  if (ptrVectorType)
  {
    const bool matchingVectorKind =
        (is<FixedVectorType>(*ptrType) && is<FixedVectorType>(*maskType))
        || (is<ScalableVectorType>(*ptrType) && is<ScalableVectorType>(*maskType));
    if (is<PointerType>(ptrVectorType->type()) && maskVectorType && matchingVectorKind
        && ptrVectorType->size() == maskVectorType->size()
        && is<IntegerType>(maskVectorType->type()))
      return;

    throw std::runtime_error(util::strfmt(
        "PtrMaskOperation::checkOperandTypes: Expected a matching vector of pointers and "
        "integers, with ",
        ptrVectorType->size(),
        " lanes."));
  }

  throw std::runtime_error(
      "PtrMaskOperation::checkOperandTypes: Expected pointer or vector of pointer types.");
}

}
