/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/ArithmeticWithOverflowIntrinsicOperations.hpp>

namespace jlm::llvm
{

namespace
{

std::shared_ptr<const rvsdg::Type>
createOverflowFlagType(const std::shared_ptr<const rvsdg::Type> & operandType)
{
  if (const auto vectorType = dynamic_cast<const VectorType *>(operandType.get()))
  {
    auto flagElementType = IntegerType::create(1);
    if (dynamic_cast<const FixedVectorType *>(vectorType))
      return FixedVectorType::Create(std::move(flagElementType), vectorType->size());

    return ScalableVectorType::Create(std::move(flagElementType), vectorType->size());
  }

  return IntegerType::create(1);
}

}

SAddWithOverflowOperation::SAddWithOverflowOperation(
    const std::shared_ptr<const rvsdg::Type> & type)
    : rvsdg::SimpleOperation(
          { type, type },
          { StructType::CreateLiteral({ type, createOverflowFlagType(type) }, false) })
{
  checkOperandType(type);
}

SAddWithOverflowOperation::~SAddWithOverflowOperation() noexcept = default;

bool
SAddWithOverflowOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const SAddWithOverflowOperation *>(&other);
  return operation && *operation->getOperandType() == *getOperandType();
}

std::string
SAddWithOverflowOperation::debug_string() const
{
  return util::strfmt("SAddWithOverflow[", getOperandType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
SAddWithOverflowOperation::copy() const
{
  return std::make_unique<SAddWithOverflowOperation>(*this);
}

void
SAddWithOverflowOperation::checkOperandType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("SAddWithOverflowOperation::checkType: Expected integer type.");
  }
}

UAddWithOverflowOperation::UAddWithOverflowOperation(
    const std::shared_ptr<const rvsdg::Type> & type)
    : rvsdg::SimpleOperation(
          { type, type },
          { StructType::CreateLiteral({ type, createOverflowFlagType(type) }, false) })
{
  checkOperandType(type);
}

UAddWithOverflowOperation::~UAddWithOverflowOperation() noexcept = default;

bool
UAddWithOverflowOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const UAddWithOverflowOperation *>(&other);
  return operation && *operation->getOperandType() == *getOperandType();
}

std::string
UAddWithOverflowOperation::debug_string() const
{
  return util::strfmt("UAddWithOverflow[", getOperandType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
UAddWithOverflowOperation::copy() const
{
  return std::make_unique<UAddWithOverflowOperation>(*this);
}

void
UAddWithOverflowOperation::checkOperandType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("UAddWithOverflowOperation::checkType: Expected integer type.");
  }
}

SSubWithOverflowOperation::SSubWithOverflowOperation(
    const std::shared_ptr<const rvsdg::Type> & type)
    : rvsdg::SimpleOperation(
          { type, type },
          { StructType::CreateLiteral({ type, createOverflowFlagType(type) }, false) })
{
  checkOperandType(type);
}

SSubWithOverflowOperation::~SSubWithOverflowOperation() noexcept = default;

bool
SSubWithOverflowOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const SSubWithOverflowOperation *>(&other);
  return operation && *operation->getOperandType() == *getOperandType();
}

std::string
SSubWithOverflowOperation::debug_string() const
{
  return util::strfmt("SSubWithOverflow[", getOperandType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
SSubWithOverflowOperation::copy() const
{
  return std::make_unique<SSubWithOverflowOperation>(*this);
}

void
SSubWithOverflowOperation::checkOperandType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("SSubWithOverflowOperation::checkType: Expected integer type.");
  }
}

SMulWithOverflowOperation::SMulWithOverflowOperation(
    const std::shared_ptr<const rvsdg::Type> & type)
    : rvsdg::SimpleOperation(
          { type, type },
          { StructType::CreateLiteral({ type, createOverflowFlagType(type) }, false) })
{
  checkOperandType(type);
}

SMulWithOverflowOperation::~SMulWithOverflowOperation() noexcept = default;

bool
SMulWithOverflowOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const SMulWithOverflowOperation *>(&other);
  return operation && *operation->getOperandType() == *getOperandType();
}

std::string
SMulWithOverflowOperation::debug_string() const
{
  return util::strfmt("SMulWithOverflow[", getOperandType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
SMulWithOverflowOperation::copy() const
{
  return std::make_unique<SMulWithOverflowOperation>(*this);
}

void
SMulWithOverflowOperation::checkOperandType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("SMulWithOverflowOperation::checkType: Expected integer type.");
  }
}

UMulWithOverflowOperation::UMulWithOverflowOperation(
    const std::shared_ptr<const rvsdg::Type> & type)
    : rvsdg::SimpleOperation(
          { type, type },
          { StructType::CreateLiteral({ type, createOverflowFlagType(type) }, false) })
{
  checkOperandType(type);
}

UMulWithOverflowOperation::~UMulWithOverflowOperation() noexcept = default;

bool
UMulWithOverflowOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const UMulWithOverflowOperation *>(&other);
  return operation && *operation->getOperandType() == *getOperandType();
}

std::string
UMulWithOverflowOperation::debug_string() const
{
  return util::strfmt("UMulWithOverflow[", getOperandType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
UMulWithOverflowOperation::copy() const
{
  return std::make_unique<UMulWithOverflowOperation>(*this);
}

void
UMulWithOverflowOperation::checkOperandType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("UMulWithOverflowOperation::checkType: Expected integer type.");
  }
}

}
