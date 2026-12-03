/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/MatchOperation.hpp>
#include <jlm/llvm/ir/Trace.hpp>

#include <sstream>

namespace jlm::llvm
{

MatchOperation::~MatchOperation() noexcept = default;

MatchOperation::MatchOperation(
    std::shared_ptr<const IntegerType> integerType,
    const std::unordered_map<uint64_t, uint64_t> & mapping,
    const uint64_t defaultAlternative,
    const size_t numAlternatives)
    : UnaryOperation(std::move(integerType), rvsdg::ControlType::Create(numAlternatives)),
      default_alternative_(defaultAlternative),
      mapping_(mapping)
{}

bool
MatchOperation::operator==(const Operation & other) const noexcept
{
  const auto operation = dynamic_cast<const MatchOperation *>(&other);
  return operation && operation->default_alternative_ == default_alternative_
      && operation->mapping_ == mapping_ && operation->nbits() == nbits()
      && operation->nalternatives() == nalternatives();
}

std::string
MatchOperation::debug_string() const
{
  size_t n = 0;
  std::ostringstream stream;
  constexpr size_t maxAlternatives = 3;
  for (const auto [input, alternative] : mapping_)
  {
    if (n < maxAlternatives)
    {
      stream << input << " -> " << alternative << ", ";
      n++;
    }
    else
    {
      stream << "..., ";
      break;
    }
  }
  stream << default_alternative_;

  return "MATCH[" + stream.str() + "]";
}

std::unique_ptr<rvsdg::Operation>
MatchOperation::copy() const
{
  return std::make_unique<MatchOperation>(*this);
}

std::optional<std::vector<rvsdg::Output *>>
MatchOperation::foldConstant(
    const MatchOperation & matchOperation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  auto * tracedOperand = &llvm::traceOutput(operand, true);
  if (const auto [conversionNode, conversionOperation] =
          rvsdg::TryGetSimpleNodeAndOptionalOp<BitToIntegerTypeOperation>(*tracedOperand);
      conversionOperation)
  {
    tracedOperand = &llvm::traceOutput(*conversionNode->input(0)->origin(), true);
  }

  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  const auto controlAlternative =
      matchOperation.alternative(constantOperation->Representation().to_uint());

  auto & controlConstantResult = rvsdg::ControlConstantOperation::create(
      *operand.region(),
      matchOperation.nalternatives(),
      controlAlternative);

  return std::vector({ &controlConstantResult });
}

}
