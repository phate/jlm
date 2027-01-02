/*
 * Copyright 2024 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/StdLibIntrinsicOperations.hpp>

namespace jlm::llvm
{

MemCpyNonVolatileOperation::~MemCpyNonVolatileOperation() = default;

bool
MemCpyNonVolatileOperation::operator==(const Operation & other) const noexcept
{
  auto operation = dynamic_cast<const MemCpyNonVolatileOperation *>(&other);
  return operation && operation->LengthType() == LengthType()
      && operation->NumMemoryStates() == NumMemoryStates();
}

std::string
MemCpyNonVolatileOperation::debug_string() const
{
  return "MemCpy";
}

std::unique_ptr<rvsdg::Operation>
MemCpyNonVolatileOperation::copy() const
{
  return std::make_unique<MemCpyNonVolatileOperation>(*this);
}

size_t
MemCpyNonVolatileOperation::NumMemoryStates() const noexcept
{
  return nresults();
}

MemCpyVolatileOperation::~MemCpyVolatileOperation() noexcept = default;

bool
MemCpyVolatileOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const MemCpyVolatileOperation *>(&other);
  return operation && operation->LengthType() == LengthType()
      && operation->NumMemoryStates() == NumMemoryStates();
}

std::string
MemCpyVolatileOperation::debug_string() const
{
  return "MemCpyVolatile";
}

std::unique_ptr<rvsdg::Operation>
MemCpyVolatileOperation::copy() const
{
  return std::make_unique<MemCpyVolatileOperation>(*this);
}

size_t
MemCpyVolatileOperation::NumMemoryStates() const noexcept
{
  // Subtracting I/O state
  return nresults() - 1;
}

MemSetNonVolatileOperation::~MemSetNonVolatileOperation() noexcept = default;

bool
MemSetNonVolatileOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const MemSetNonVolatileOperation *>(&other);
  return operation && operation->lengthType() == lengthType()
      && operation->numMemoryStates() == numMemoryStates();
}

std::string
MemSetNonVolatileOperation::debug_string() const
{
  return "MemSet";
}

std::unique_ptr<rvsdg::Operation>
MemSetNonVolatileOperation::copy() const
{
  return std::make_unique<MemSetNonVolatileOperation>(*this);
}

size_t
MemSetNonVolatileOperation::numMemoryStates() const noexcept
{
  return nresults();
}

MemSetVolatileOperation::~MemSetVolatileOperation() noexcept = default;

bool
MemSetVolatileOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const MemSetVolatileOperation *>(&other);
  return operation && operation->lengthType() == lengthType()
      && operation->numMemoryStates() == numMemoryStates();
}

std::string
MemSetVolatileOperation::debug_string() const
{
  return "MemSetVolatile";
}

std::unique_ptr<rvsdg::Operation>
MemSetVolatileOperation::copy() const
{
  return std::make_unique<MemSetVolatileOperation>(*this);
}

size_t
MemSetVolatileOperation::numMemoryStates() const noexcept
{
  // Subtracting I/O state
  return nresults() - 1;
}

MemMoveNonVolatileOperation::~MemMoveNonVolatileOperation() noexcept = default;

bool
MemMoveNonVolatileOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const MemMoveNonVolatileOperation *>(&other);
  return operation && operation->lengthType() == lengthType()
      && operation->numMemoryStates() == numMemoryStates();
}

std::string
MemMoveNonVolatileOperation::debug_string() const
{
  return "MemMove";
}

std::unique_ptr<rvsdg::Operation>
MemMoveNonVolatileOperation::copy() const
{
  return std::make_unique<MemMoveNonVolatileOperation>(*this);
}

size_t
MemMoveNonVolatileOperation::numMemoryStates() const noexcept
{
  return nresults();
}

MemMoveVolatileOperation::~MemMoveVolatileOperation() noexcept = default;

bool
MemMoveVolatileOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const MemMoveVolatileOperation *>(&other);
  return operation && operation->lengthType() == lengthType()
      && operation->numMemoryStates() == numMemoryStates();
}

std::string
MemMoveVolatileOperation::debug_string() const
{
  return "MemMoveVolatile";
}

std::unique_ptr<rvsdg::Operation>
MemMoveVolatileOperation::copy() const
{
  return std::make_unique<MemMoveVolatileOperation>(*this);
}

size_t
MemMoveVolatileOperation::numMemoryStates() const noexcept
{
  // Subtracting I/O state
  return nresults() - 1;
}

UMaxOperation::~UMaxOperation() noexcept = default;

bool
UMaxOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const UMaxOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
UMaxOperation::debug_string() const
{
  return util::strfmt("UMax[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
UMaxOperation::copy() const
{
  return std::make_unique<UMaxOperation>(*this);
}

void
UMaxOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("UMaxOperation::checkType: Expected integer type.");
  }
}

SMinOperation::~SMinOperation() noexcept = default;

bool
SMinOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const SMinOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
SMinOperation::debug_string() const
{
  return util::strfmt("SMin[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
SMinOperation::copy() const
{
  return std::make_unique<SMinOperation>(*this);
}

void
SMinOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("SMinOperation::checkType: Expected integer type.");
  }
}

UMinOperation::~UMinOperation() noexcept = default;

bool
UMinOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const UMinOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
UMinOperation::debug_string() const
{
  return util::strfmt("UMin[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
UMinOperation::copy() const
{
  return std::make_unique<UMinOperation>(*this);
}

void
UMinOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("UMinOperation::checkType: Expected integer type.");
  }
}

FAbsOperation::~FAbsOperation() noexcept = default;

bool
FAbsOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const FAbsOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
FAbsOperation::debug_string() const
{
  return util::strfmt("FAbs[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
FAbsOperation::copy() const
{
  return std::make_unique<FAbsOperation>(*this);
}

void
FAbsOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const FloatingPointType>(type) && !isVectorOf<const FloatingPointType>(*type))
  {
    throw std::runtime_error("FAbsOperation::checkType: Expected floating point type.");
  }
}

AbsOperation::~AbsOperation() noexcept = default;

bool
AbsOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const AbsOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
AbsOperation::debug_string() const
{
  return util::strfmt("Abs[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
AbsOperation::copy() const
{
  return std::make_unique<AbsOperation>(*this);
}

void
AbsOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("AbsOperation::checkType: Expected integer type.");
  }
}

SMaxOperation::~SMaxOperation() noexcept = default;

bool
SMaxOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const SMaxOperation *>(&other);
  return operation && *operation->getType() == *getType();
}

std::string
SMaxOperation::debug_string() const
{
  return util::strfmt("SMax[", getType()->debug_string(), "]");
}

std::unique_ptr<rvsdg::Operation>
SMaxOperation::copy() const
{
  return std::make_unique<SMaxOperation>(*this);
}

void
SMaxOperation::checkType(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (!is<const IntegerType>(type) && !isVectorOf<const IntegerType>(*type))
  {
    throw std::runtime_error("SMaxOperation::checkType: Expected integer type.");
  }
}

}
