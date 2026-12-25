/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/BitManipulationIntrinsicOperations.hpp>

namespace jlm::llvm
{

namespace
{

const IntegerType &
GetIntegerType(const std::shared_ptr<const rvsdg::Type> & type, const char * operationName)
{
  if (const auto integerType = dynamic_cast<const IntegerType *>(type.get()))
    return *integerType;
  if (const auto vectorType = dynamic_cast<const VectorType *>(type.get()))
  {
    if (const auto integerType = dynamic_cast<const IntegerType *>(vectorType->Type().get()))
      return *integerType;
  }
  throw std::runtime_error(util::strfmt(operationName, "::checkType: Expected integer type."));
}

}

FShlOperation::~FShlOperation() noexcept = default;

bool
FShlOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const FShlOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
FShlOperation::debug_string() const
{
  return util::strfmt("FShl[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
FShlOperation::copy() const
{
  return std::make_unique<FShlOperation>(*this);
}

void
FShlOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  static_cast<void>(GetIntegerType(type, "FShlOperation"));
}

BSwapOperation::~BSwapOperation() noexcept = default;

bool
BSwapOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const BSwapOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
BSwapOperation::debug_string() const
{
  return util::strfmt("BSwap[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
BSwapOperation::copy() const
{
  return std::make_unique<BSwapOperation>(*this);
}

void
BSwapOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (GetIntegerType(type, "BSwapOperation").numBits() % 16 != 0)
  {
    throw std::runtime_error(
        "BSwapOperation::checkType: Expected integer type with a multiple of 16 bits.");
  }
}

BitReverseOperation::~BitReverseOperation() noexcept = default;

bool
BitReverseOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const BitReverseOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
BitReverseOperation::debug_string() const
{
  return util::strfmt("BitReverse[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
BitReverseOperation::copy() const
{
  return std::make_unique<BitReverseOperation>(*this);
}

void
BitReverseOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  static_cast<void>(GetIntegerType(type, "BitReverseOperation"));
}

CtlzOperation::~CtlzOperation() noexcept = default;

bool
CtlzOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const CtlzOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
CtlzOperation::debug_string() const
{
  return util::strfmt("Ctlz[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
CtlzOperation::copy() const
{
  return std::make_unique<CtlzOperation>(*this);
}

void
CtlzOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  static_cast<void>(GetIntegerType(type, "CtlzOperation"));
}

CttzOperation::~CttzOperation() noexcept = default;

bool
CttzOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const CttzOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
CttzOperation::debug_string() const
{
  return util::strfmt("Cttz[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
CttzOperation::copy() const
{
  return std::make_unique<CttzOperation>(*this);
}

void
CttzOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  static_cast<void>(GetIntegerType(type, "CttzOperation"));
}

CtpopOperation::~CtpopOperation() noexcept = default;

bool
CtpopOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const CtpopOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
CtpopOperation::debug_string() const
{
  return util::strfmt("Ctpop[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
CtpopOperation::copy() const
{
  return std::make_unique<CtpopOperation>(*this);
}

void
CtpopOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  static_cast<void>(GetIntegerType(type, "CtpopOperation"));
}

}
