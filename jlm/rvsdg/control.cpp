/*
 * Copyright 2010 2011 2012 2014 Helge Bahmann <hcb@chaoticmind.net>
 * Copyright 2013 2014 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/rvsdg/bitstring/constant.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/Trace.hpp>
#include <jlm/util/Hash.hpp>

namespace jlm::rvsdg
{

ControlType::~ControlType() noexcept = default;

ControlType::ControlType(size_t nalternatives)
    : Type(),
      nalternatives_(nalternatives)
{}

std::string
ControlType::debug_string() const
{
  return jlm::util::strfmt("ctl(", nalternatives_, ")");
}

bool
ControlType::operator==(const Type & other) const noexcept
{
  auto type = dynamic_cast<const ControlType *>(&other);
  return type && type->nalternatives_ == nalternatives_;
}

std::size_t
ControlType::ComputeHash() const noexcept
{
  auto typeHash = typeid(ControlType).hash_code();
  auto numAlternativesHash = std::hash<size_t>()(nalternatives_);
  return util::CombineHashes(typeHash, numAlternativesHash);
}

TypeKind
ControlType::Kind() const noexcept
{
  return TypeKind::Value;
}

std::shared_ptr<const ControlType>
ControlType::Create(std::size_t nalternatives)
{
  static const ControlType static_instances[4] = {
    // ControlType(0) is not valid, but put it in here so
    // the static array indexing works correctly
    ControlType(0),
    ControlType(1),
    ControlType(2),
    ControlType(3)
  };

  if (nalternatives < 4)
  {
    if (nalternatives == 0)
    {
      throw util::Error("Alternatives of a control type must be non-zero.");
    }
    return std::shared_ptr<const ControlType>(
        std::shared_ptr<void>(),
        &static_instances[nalternatives]);
  }
  else
  {
    return std::make_shared<ControlType>(nalternatives);
  }
}

ControlValueRepresentation::ControlValueRepresentation(size_t alternative, size_t nalternatives)
    : alternative_(alternative),
      nalternatives_(nalternatives)
{
  if (alternative >= nalternatives)
    throw util::Error("Alternative is bigger than the number of possible alternatives.");
}

ControlConstantOperation::~ControlConstantOperation() noexcept = default;

ControlConstantOperation::ControlConstantOperation(ControlValueRepresentation value)
    : NullaryOperation(ControlType::Create(value.nalternatives())),
      value_(std::move(value))
{}

bool
ControlConstantOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const ControlConstantOperation *>(&other);
  return operation && operation->value_ == value_;
}

std::string
ControlConstantOperation::debug_string() const
{
  return jlm::util::strfmt("CTL(", value_.alternative(), ")");
}

std::unique_ptr<Operation>
ControlConstantOperation::copy() const
{
  return std::make_unique<ControlConstantOperation>(value_);
}

UndefControlConstantOperation::~UndefControlConstantOperation() noexcept = default;

bool
UndefControlConstantOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const UndefControlConstantOperation *>(&other);
  return operation && operation->numAlternatives() == numAlternatives();
}

std::string
UndefControlConstantOperation::debug_string() const
{
  return util::strfmt("UndefCtlConstant[", numAlternatives(), "]");
}

std::unique_ptr<Operation>
UndefControlConstantOperation::copy() const
{
  return std::make_unique<UndefControlConstantOperation>(numAlternatives());
}

}
