/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_IR_OPERATORS_MATCHOPERATION_HPP
#define JLM_LLVM_IR_OPERATORS_MATCHOPERATION_HPP

#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/util/common.hpp>

#include <cstdint>
#include <unordered_map>

namespace jlm::llvm
{

class MatchOperation final : public rvsdg::UnaryOperation
{
  using const_iterator = std::unordered_map<uint64_t, uint64_t>::const_iterator;

public:
  ~MatchOperation() noexcept override;

  MatchOperation(
      std::shared_ptr<const IntegerType> integerType,
      const std::unordered_map<uint64_t, uint64_t> & mapping,
      uint64_t defaultAlternative,
      size_t numAlternatives);

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(
      const Variable * predicate,
      std::shared_ptr<const IntegerType> integerType,
      const std::unordered_map<uint64_t, uint64_t> & mapping,
      uint64_t defaultAlternative,
      size_t numAlternatives)
  {
    auto op = std::make_unique<MatchOperation>(
        std::move(integerType),
        mapping,
        defaultAlternative,
        numAlternatives);
    return ThreeAddressCode::create(std::move(op), { predicate });
  }

  [[nodiscard]] std::shared_ptr<const IntegerType>
  integerType() const
  {
    const auto type = std::dynamic_pointer_cast<const IntegerType>(argument(0));
    JLM_ASSERT(type);
    return type;
  }

  size_t
  nbits() const noexcept
  {
    return integerType()->numBits();
  }

  uint64_t
  nalternatives() const noexcept
  {
    return std::static_pointer_cast<const rvsdg::ControlType>(result(0))->nalternatives();
  }

  uint64_t
  alternative(uint64_t value) const noexcept
  {
    auto it = mapping_.find(value);
    return it != mapping_.end() ? it->second : default_alternative_;
  }

  uint64_t
  default_alternative() const noexcept
  {
    return default_alternative_;
  }

  const_iterator
  begin() const
  {
    return mapping_.begin();
  }

  const_iterator
  end() const
  {
    return mapping_.end();
  }

  static rvsdg::Node &
  CreateNode(
      rvsdg::Output & predicate,
      const std::unordered_map<uint64_t, uint64_t> & mapping,
      uint64_t defaultAlternative,
      size_t numAlternatives)
  {
    auto integerType = std::dynamic_pointer_cast<const IntegerType>(predicate.Type());
    auto * integerPredicate = &predicate;
    if (!integerType)
    {
      const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(predicate.Type());
      if (!bitType)
        throw util::Error("expected integer type.");

      integerType = IntegerType::create(bitType->nbits());
      integerPredicate = BitToIntegerTypeOperation::createNode(predicate, integerType).output(0);
    }

    return rvsdg::CreateOpNode<MatchOperation>(
        { integerPredicate },
        std::move(integerType),
        mapping,
        defaultAlternative,
        numAlternatives);
  }

  static rvsdg::Output *
  Create(
      rvsdg::Output & predicate,
      const std::unordered_map<uint64_t, uint64_t> & mapping,
      uint64_t defaultAlternative,
      size_t numAlternatives)
  {
    return CreateNode(predicate, mapping, defaultAlternative, numAlternatives).output(0);
  }

  static std::optional<std::vector<rvsdg::Output *>>
  foldConstant(
      const MatchOperation & matchOperation,
      const std::vector<rvsdg::Output *> & operands);

private:
  uint64_t default_alternative_;
  std::unordered_map<uint64_t, uint64_t> mapping_;
};

}

#endif
