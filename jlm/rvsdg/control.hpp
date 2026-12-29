/*
 * Copyright 2010 2011 2012 2014 Helge Bahmann <hcb@chaoticmind.net>
 * Copyright 2014 2015 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_RVSDG_CONTROL_HPP
#define JLM_RVSDG_CONTROL_HPP

#include <jlm/rvsdg/bitstring/type.hpp>
#include <jlm/rvsdg/node.hpp>
#include <jlm/rvsdg/nullary.hpp>
#include <jlm/rvsdg/unary.hpp>
#include <jlm/util/strfmt.hpp>

#include <cstdint>
#include <unordered_map>

namespace jlm::rvsdg
{

class ControlType final : public Type
{
public:
  ~ControlType() noexcept override;

  explicit ControlType(size_t nalternatives);

  [[nodiscard]] std::string
  debug_string() const override;

  bool
  operator==(const jlm::rvsdg::Type & other) const noexcept override;

  std::size_t
  ComputeHash() const noexcept override;

  TypeKind
  Kind() const noexcept override;

  inline size_t
  nalternatives() const noexcept
  {
    return nalternatives_;
  }

  /**
   * \brief Instantiates control type
   *
   * \param nalternatives Number of alternatives
   *
   * \returns Control type instance
   *
   * Creates an instance of a control type capable of representing
   * the specified number of alternatives. The returned instance
   * will usually be a static singleton for the type.
   */
  static std::shared_ptr<const ControlType>
  Create(std::size_t nalternatives);

private:
  size_t nalternatives_;
};

class ControlValueRepresentation
{
public:
  ControlValueRepresentation(size_t alternative, size_t nalternatives);

  inline bool
  operator==(const ControlValueRepresentation & other) const noexcept
  {
    return alternative_ == other.alternative_ && nalternatives_ == other.nalternatives_;
  }

  inline bool
  operator!=(const ControlValueRepresentation & other) const noexcept
  {
    return !(*this == other);
  }

  inline size_t
  alternative() const noexcept
  {
    return alternative_;
  }

  inline size_t
  nalternatives() const noexcept
  {
    return nalternatives_;
  }

private:
  size_t alternative_;
  size_t nalternatives_;
};

class ControlConstantOperation final : public NullaryOperation
{
public:
  ~ControlConstantOperation() noexcept override;

  explicit ControlConstantOperation(ControlValueRepresentation value);

  bool
  operator==(const Operation & other) const noexcept override;

  std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  [[nodiscard]] const ControlValueRepresentation &
  value() const noexcept
  {
    return value_;
  }

  static Output &
  create(Region & region, ControlValueRepresentation value)
  {
    return *CreateOpNode<ControlConstantOperation>(region, std::move(value)).output(0);
  }

  static Output &
  create(Region & region, size_t numAlternatives, size_t alternative)
  {
    return create(region, { alternative, numAlternatives });
  }

  static Output &
  createFalse(Region & region)
  {
    return create(region, 2, 0);
  }

  static Output &
  createTrue(Region & region)
  {
    return create(region, 2, 1);
  }

private:
  ControlValueRepresentation value_;
};

/**
 * Represents a control constant with undefined value.
 *
 * This operation is useful for predicate region tracing where the compiler statically knows
 * that a given region can never be executed in order to reach a given value. It uses then
 * this operation to indicate to the tracer that it can ignore the region under examination,
 * potentially leading to more precise tracing results.
 *
 * \see AlternativeRegionPredicateTracer
 */
class UndefControlConstantOperation final : public NullaryOperation
{
public:
  ~UndefControlConstantOperation() noexcept override;

  explicit UndefControlConstantOperation(const size_t numAlternatives)
      : NullaryOperation(ControlType::Create(numAlternatives))
  {}

  explicit UndefControlConstantOperation(std::shared_ptr<const ControlType> resultType)
      : NullaryOperation(std::move(resultType))
  {}

  bool
  operator==(const Operation & other) const noexcept override;

  std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  [[nodiscard]] size_t
  numAlternatives() const noexcept
  {
    JLM_ASSERT(std::dynamic_pointer_cast<const ControlType>(result(0)));
    return std::static_pointer_cast<const ControlType>(result(0))->nalternatives();
  }

  static Node &
  createNode(Region & region, const size_t numAlternatives)
  {
    return CreateOpNode<UndefControlConstantOperation>(region, numAlternatives);
  }
};

}

#endif
