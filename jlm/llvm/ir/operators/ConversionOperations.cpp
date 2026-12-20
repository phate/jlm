/*
 * Copyright 2017 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/Trace.hpp>
#include <jlm/util/common.hpp>

namespace jlm::llvm
{

namespace
{

std::shared_ptr<const rvsdg::Type>
convertBitTypesToIntegerTypes(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(type))
    return IntegerType::create(bitType->nbits());

  if (const auto arrayType = std::dynamic_pointer_cast<const ArrayType>(type))
    return ArrayType::Create(
        convertBitTypesToIntegerTypes(arrayType->GetElementType()),
        arrayType->nelements());

  if (const auto structType = std::dynamic_pointer_cast<const StructType>(type))
  {
    std::vector<std::shared_ptr<const rvsdg::Type>> elementTypes;
    for (const auto & elementType : structType->elementTypes())
      elementTypes.push_back(convertBitTypesToIntegerTypes(elementType));

    if (structType->IsLiteral())
      return StructType::CreateLiteral(std::move(elementTypes), structType->IsPacked());

    return StructType::CreateIdentified(
        structType->GetName(),
        std::move(elementTypes),
        structType->IsPacked());
  }

  if (const auto vectorType = dynamic_cast<const VectorType *>(type.get()))
  {
    auto elementType = convertBitTypesToIntegerTypes(vectorType->Type());
    if (dynamic_cast<const FixedVectorType *>(vectorType))
      return FixedVectorType::Create(std::move(elementType), vectorType->size());

    return ScalableVectorType::Create(std::move(elementType), vectorType->size());
  }

  return type;
}

std::shared_ptr<const rvsdg::Type>
convertIntegerTypesToBitTypes(const std::shared_ptr<const rvsdg::Type> & type)
{
  if (const auto integerType = std::dynamic_pointer_cast<const IntegerType>(type))
    return rvsdg::BitType::Create(integerType->numBits());

  if (const auto arrayType = std::dynamic_pointer_cast<const ArrayType>(type))
    return ArrayType::Create(
        convertIntegerTypesToBitTypes(arrayType->GetElementType()),
        arrayType->nelements());

  if (const auto structType = std::dynamic_pointer_cast<const StructType>(type))
  {
    std::vector<std::shared_ptr<const rvsdg::Type>> elementTypes;
    for (const auto & elementType : structType->elementTypes())
      elementTypes.push_back(convertIntegerTypesToBitTypes(elementType));

    if (structType->IsLiteral())
      return StructType::CreateLiteral(std::move(elementTypes), structType->IsPacked());

    return StructType::CreateIdentified(
        structType->GetName(),
        std::move(elementTypes),
        structType->IsPacked());
  }

  if (const auto vectorType = dynamic_cast<const VectorType *>(type.get()))
  {
    auto elementType = convertIntegerTypesToBitTypes(vectorType->Type());
    if (dynamic_cast<const FixedVectorType *>(vectorType))
      return FixedVectorType::Create(std::move(elementType), vectorType->size());

    return ScalableVectorType::Create(std::move(elementType), vectorType->size());
  }

  return type;
}

}

BitToIntegerTypeOperation::BitToIntegerTypeOperation(std::shared_ptr<const rvsdg::Type> operandType)
    : UnaryOperation(operandType, convertBitTypesToIntegerTypes(operandType))
{}

BitToIntegerTypeOperation::BitToIntegerTypeOperation(
    const std::shared_ptr<const rvsdg::Type> & operandType,
    const std::shared_ptr<const rvsdg::Type> & resultType)
    : UnaryOperation(operandType, resultType)
{
  if (*convertBitTypesToIntegerTypes(argument(0)) != *this->result(0))
    throw std::runtime_error("bitstring and integer types must have the same structure.");
}

BitCastOperation::~BitCastOperation() noexcept = default;

bool
BitCastOperation::operator==(const Operation & other) const noexcept
{
  auto op = dynamic_cast<const BitCastOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
BitCastOperation::debug_string() const
{
  return util::strfmt(
      "BitCast[",
      argument(0)->debug_string(),
      " -> ",
      result(0)->debug_string(),
      "]");
}

std::unique_ptr<rvsdg::Operation>
BitCastOperation::copy() const
{
  return std::make_unique<BitCastOperation>(*this);
}

SExtOperation::~SExtOperation() noexcept = default;

rvsdg::SimpleNode &
SExtOperation::createNode(const size_t numResultBits, rvsdg::Output & operand)
{
  const auto integerType = std::dynamic_pointer_cast<const IntegerType>(operand.Type());
  const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(operand.Type());
  std::shared_ptr<const rvsdg::Type> sourceType = operand.Type();
  if (bitType)
    sourceType = IntegerType::create(bitType->nbits());
  else if (!integerType)
  {
    BitToIntegerTypeOperation conversion(operand.Type());
    sourceType = conversion.result(0);
  }
  auto * integerOperand = &operand;
  if (!integerType)
    integerOperand = BitToIntegerTypeOperation::createNode(operand, sourceType).output(0);

  const auto sourceIntegerType = std::dynamic_pointer_cast<const IntegerType>(sourceType);
  if (!sourceIntegerType)
    throw util::Error("expected scalar integer type.");

  auto resultType = IntegerType::create(numResultBits);
  auto & operation =
      rvsdg::CreateOpNode<SExtOperation>({ integerOperand }, sourceIntegerType, resultType);
  return IntegerToBitTypeOperation::createNode(
      *operation.output(0),
      convertIntegerTypesToBitTypes(resultType));
}

rvsdg::Output &
SExtOperation::create(size_t ndstbits, rvsdg::Output & operand)
{
  return *createNode(ndstbits, operand).output(0);
}

bool
SExtOperation::operator==(const Operation & other) const noexcept
{
  auto op = dynamic_cast<const SExtOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
SExtOperation::debug_string() const
{
  return util::strfmt("SExt[", nsrcbits(), " -> ", ndstbits(), "]");
}

std::unique_ptr<rvsdg::Operation>
SExtOperation::copy() const
{
  return std::make_unique<SExtOperation>(*this);
}

std::optional<std::vector<rvsdg::Output *>>
SExtOperation::foldConstant(
    const SExtOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  const auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  const auto & resultRepresentation =
      constantOperation->Representation().sext(operation.ndstbits() - operation.nsrcbits());

  auto & resultNode = IntegerConstantOperation::Create(*operand.region(), resultRepresentation);
  auto & result = BitToIntegerTypeOperation::createNode(
      *resultNode.output(0),
      IntegerType::create(operation.ndstbits()));

  return std::vector<rvsdg::Output *>({ result.output(0) });
}

ZExtOperation::~ZExtOperation() noexcept = default;

rvsdg::SimpleNode &
ZExtOperation::createNode(const size_t numResultBits, rvsdg::Output & operand)
{
  const auto integerType = std::dynamic_pointer_cast<const IntegerType>(operand.Type());
  const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(operand.Type());
  std::shared_ptr<const rvsdg::Type> sourceType = operand.Type();
  if (bitType)
    sourceType = IntegerType::create(bitType->nbits());
  else if (!integerType)
  {
    BitToIntegerTypeOperation conversion(operand.Type());
    sourceType = conversion.result(0);
  }

  auto * integerOperand = &operand;
  if (!integerType)
    integerOperand = BitToIntegerTypeOperation::createNode(operand, sourceType).output(0);

  const auto sourceIntegerType = std::dynamic_pointer_cast<const IntegerType>(sourceType);
  if (!sourceIntegerType)
    throw util::Error("expected scalar integer type.");

  auto resultType = IntegerType::create(numResultBits);
  auto & operation =
      rvsdg::CreateOpNode<ZExtOperation>({ integerOperand }, sourceIntegerType, resultType);
  return IntegerToBitTypeOperation::createNode(
      *operation.output(0),
      rvsdg::BitType::Create(numResultBits));
}

bool
ZExtOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const ZExtOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
ZExtOperation::debug_string() const
{
  return util::strfmt("ZExt[", nsrcbits(), " -> ", ndstbits(), "]");
}

std::unique_ptr<rvsdg::Operation>
ZExtOperation::copy() const
{
  return std::make_unique<ZExtOperation>(*this);
}

std::optional<std::vector<rvsdg::Output *>>
ZExtOperation::foldConstant(
    const ZExtOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  const auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  const auto & resultRepresentation =
      constantOperation->Representation().zext(operation.ndstbits() - operation.nsrcbits());

  auto & resultNode = IntegerConstantOperation::Create(*operand.region(), resultRepresentation);
  auto & result = BitToIntegerTypeOperation::createNode(
      *resultNode.output(0),
      IntegerType::create(operation.ndstbits()));

  return std::vector<rvsdg::Output *>({ result.output(0) });
}

TruncOperation::~TruncOperation() noexcept = default;

rvsdg::SimpleNode &
TruncOperation::createNode(rvsdg::Output & operand, std::shared_ptr<const rvsdg::Type> resultType)
{
  const auto integerType = std::dynamic_pointer_cast<const IntegerType>(operand.Type());
  const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(operand.Type());
  std::shared_ptr<const rvsdg::Type> sourceType = operand.Type();
  if (bitType)
    sourceType = IntegerType::create(bitType->nbits());
  else if (!integerType)
  {
    BitToIntegerTypeOperation conversion(operand.Type());
    sourceType = conversion.result(0);
  }

  auto * integerOperand = &operand;
  if (!integerType)
    integerOperand = BitToIntegerTypeOperation::createNode(operand, sourceType).output(0);

  const auto sourceIntegerType = std::dynamic_pointer_cast<const IntegerType>(sourceType);
  if (!sourceIntegerType)
    throw util::Error("expected scalar integer type.");

  const auto requestedBitType = std::dynamic_pointer_cast<const rvsdg::BitType>(resultType);
  const auto requestedIntegerType = std::dynamic_pointer_cast<const IntegerType>(resultType);
  if (!requestedBitType && !requestedIntegerType)
    throw util::Error("expected scalar integer or bits type.");

  const auto resultBits =
      requestedBitType ? requestedBitType->nbits() : requestedIntegerType->numBits();
  auto resultIntegerType = IntegerType::create(resultBits);
  auto & operation =
      rvsdg::CreateOpNode<TruncOperation>({ integerOperand }, sourceIntegerType, resultIntegerType);
  if (requestedIntegerType)
    return operation;

  return IntegerToBitTypeOperation::createNode(*operation.output(0), requestedBitType);
}

bool
TruncOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const TruncOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
TruncOperation::debug_string() const
{
  return util::strfmt("Trunc[", nsrcbits(), " -> ", ndstbits(), "]");
}

std::unique_ptr<rvsdg::Operation>
TruncOperation::copy() const
{
  return std::make_unique<TruncOperation>(*this);
}

std::optional<std::vector<rvsdg::Output *>>
TruncOperation::foldConstant(
    const TruncOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  const auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  const auto & resultRepresentation =
      constantOperation->Representation().trunc(operation.ndstbits());

  auto & resultNode = IntegerConstantOperation::Create(*operand.region(), resultRepresentation);
  auto & result = BitToIntegerTypeOperation::createNode(
      *resultNode.output(0),
      IntegerType::create(operation.ndstbits()));

  return std::vector<rvsdg::Output *>({ result.output(0) });
}

BitToIntegerTypeOperation::~BitToIntegerTypeOperation() noexcept = default;

bool
BitToIntegerTypeOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const BitToIntegerTypeOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
BitToIntegerTypeOperation::debug_string() const
{
  return util::strfmt(
      "BitToInt[",
      argument(0)->debug_string(),
      " -> ",
      result(0)->debug_string(),
      "]");
}

std::unique_ptr<rvsdg::Operation>
BitToIntegerTypeOperation::copy() const
{
  return std::make_unique<BitToIntegerTypeOperation>(*this);
}

std::optional<std::vector<rvsdg::Output *>>
BitToIntegerTypeOperation::normalizeInverse(
    const BitToIntegerTypeOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);

  auto [node, conversionOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerToBitTypeOperation>(*operands[0]);
  if (!conversionOperation)
    return std::nullopt;

  auto * replacement = node->input(0)->origin();
  if (*replacement->Type() != *operation.result(0))
    return std::nullopt;

  return std::vector({ replacement });
}

IntegerToBitTypeOperation::~IntegerToBitTypeOperation() noexcept = default;

IntegerToBitTypeOperation::IntegerToBitTypeOperation(std::shared_ptr<const rvsdg::Type> operandType)
    : UnaryOperation(operandType, convertIntegerTypesToBitTypes(operandType))
{}

IntegerToBitTypeOperation::IntegerToBitTypeOperation(
    const std::shared_ptr<const rvsdg::Type> & operandType,
    const std::shared_ptr<const rvsdg::Type> & resultType)
    : UnaryOperation(operandType, resultType)
{
  if (*convertIntegerTypesToBitTypes(argument(0)) != *this->result(0))
    throw std::runtime_error("integer and bitstring types must have the same structure.");
}

bool
IntegerToBitTypeOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const IntegerToBitTypeOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
IntegerToBitTypeOperation::debug_string() const
{
  return util::strfmt(
      "IntToBit[",
      argument(0)->debug_string(),
      " -> ",
      result(0)->debug_string(),
      "]");
}

std::unique_ptr<rvsdg::Operation>
IntegerToBitTypeOperation::copy() const
{
  return std::make_unique<IntegerToBitTypeOperation>(*this);
}

std::optional<std::vector<rvsdg::Output *>>
IntegerToBitTypeOperation::normalizeInverse(
    const IntegerToBitTypeOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);

  auto [node, conversionOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<BitToIntegerTypeOperation>(*operands[0]);
  if (!conversionOperation)
    return std::nullopt;

  auto * replacement = node->input(0)->origin();
  if (*replacement->Type() != *operation.result(0))
    return std::nullopt;

  return std::vector({ replacement });
}

PtrToIntOperation::~PtrToIntOperation() noexcept = default;

bool
PtrToIntOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const PtrToIntOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
PtrToIntOperation::debug_string() const
{
  return "PtrToInt";
}

std::unique_ptr<rvsdg::Operation>
PtrToIntOperation::copy() const
{
  return std::make_unique<PtrToIntOperation>(*this);
}

FPExtOperation::~FPExtOperation() noexcept = default;

bool
FPExtOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const FPExtOperation *>(&other);
  return op && op->srcsize() == srcsize() && op->dstsize() == dstsize();
}

std::string
FPExtOperation::debug_string() const
{
  return "FPExt";
}

std::unique_ptr<rvsdg::Operation>
FPExtOperation::copy() const
{
  return std::make_unique<FPExtOperation>(*this);
}

static const ::llvm::fltSemantics &
mapToLlvmFltSemantics(const fpsize size)
{
  switch (size)
  {
  case fpsize::half:
    return ::llvm::APFloat::IEEEhalf();
  case fpsize::bfloat:
    return ::llvm::APFloat::BFloat();
  case fpsize::flt:
    return ::llvm::APFloat::IEEEsingle();
  case fpsize::dbl:
    return ::llvm::APFloat::IEEEdouble();
  case fpsize::x86fp80:
    return ::llvm::APFloat::x87DoubleExtended();
  case fpsize::fp128:
    return ::llvm::APFloat::IEEEquad();
  default:
    JLM_UNREACHABLE("Unknown float size");
  }
}

std::optional<std::vector<rvsdg::Output *>>
FPExtOperation::foldConstant(
    const FPExtOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  const auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<ConstantFP>(tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  bool ignored = false;
  ::llvm::APFloat resultRepresentation = constantOperation->constant();
  resultRepresentation.convert(
      mapToLlvmFltSemantics(operation.dstsize()),
      ::llvm::APFloat::rmNearestTiesToEven,
      &ignored);

  auto & resultNode =
      ConstantFP::createNode(*operand.region(), operation.dstsize(), resultRepresentation);

  return std::vector<rvsdg::Output *>({ resultNode.output(0) });
}

FPTruncOperation::~FPTruncOperation() noexcept = default;

bool
FPTruncOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const FPTruncOperation *>(&other);
  return op && op->srcsize() == srcsize() && op->dstsize() == dstsize();
}

std::string
FPTruncOperation::debug_string() const
{
  return "FPTrunc";
}

std::unique_ptr<rvsdg::Operation>
FPTruncOperation::copy() const
{
  return std::make_unique<FPTruncOperation>(*this);
}

std::optional<std::vector<rvsdg::Output *>>
FPTruncOperation::foldConstant(
    const FPTruncOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  const auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<ConstantFP>(tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  bool ignored = false;
  ::llvm::APFloat resultRepresentation = constantOperation->constant();
  resultRepresentation.convert(
      mapToLlvmFltSemantics(operation.dstsize()),
      ::llvm::APFloat::rmNearestTiesToEven,
      &ignored);

  auto & resultNode =
      ConstantFP::createNode(*operand.region(), operation.dstsize(), resultRepresentation);

  return std::vector<rvsdg::Output *>({ resultNode.output(0) });
}

UIToFPOperation::~UIToFPOperation() noexcept = default;

bool
UIToFPOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const UIToFPOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
UIToFPOperation::debug_string() const
{
  return "UIToFP";
}

std::unique_ptr<rvsdg::Operation>
UIToFPOperation::copy() const
{
  return std::make_unique<UIToFPOperation>(*this);
}

SIToFPOperation::~SIToFPOperation() noexcept = default;

bool
SIToFPOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const SIToFPOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
SIToFPOperation::debug_string() const
{
  return "SIToFP";
}

std::unique_ptr<rvsdg::Operation>
SIToFPOperation::copy() const
{
  return std::make_unique<SIToFPOperation>(*this);
}

IntToPtrOperation::~IntToPtrOperation() noexcept = default;

bool
IntToPtrOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const IntToPtrOperation *>(&other);
  return op && op->argument(0) == argument(0);
}

std::string
IntToPtrOperation::debug_string() const
{
  return "IntToPtr";
}

std::unique_ptr<rvsdg::Operation>
IntToPtrOperation::copy() const
{
  return std::make_unique<IntToPtrOperation>(*this);
}

FPToUIOperation::~FPToUIOperation() noexcept = default;

bool
FPToUIOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const FPToUIOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
FPToUIOperation::debug_string() const
{
  return "FpToUInt";
}

std::unique_ptr<rvsdg::Operation>
FPToUIOperation::copy() const
{
  return std::make_unique<FPToUIOperation>(*this);
}

FPToSIOperation::~FPToSIOperation() noexcept = default;

bool
FPToSIOperation::operator==(const Operation & other) const noexcept
{
  const auto op = dynamic_cast<const FPToSIOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
FPToSIOperation::debug_string() const
{
  return "FpToSInt";
}

std::unique_ptr<rvsdg::Operation>
FPToSIOperation::copy() const
{
  return std::make_unique<FPToSIOperation>(*this);
}

ControlToIntOperation::~ControlToIntOperation() noexcept = default;

bool
ControlToIntOperation::operator==(const Operation & other) const noexcept
{
  auto op = dynamic_cast<const ControlToIntOperation *>(&other);
  return op && op->argument(0) == argument(0) && op->result(0) == result(0);
}

std::string
ControlToIntOperation::debug_string() const
{
  return "ControlToInt";
}

std::unique_ptr<rvsdg::Operation>
ControlToIntOperation::copy() const
{
  return std::make_unique<ControlToIntOperation>(*this);
}

FunctionToPointerOperation::~FunctionToPointerOperation() noexcept
{}

FunctionToPointerOperation::FunctionToPointerOperation(
    std::shared_ptr<const rvsdg::FunctionType> fn)
    : UnaryOperation(fn, PointerType::Create()),
      FunctionType_(std::move(fn))
{}

bool
FunctionToPointerOperation::operator==(const Operation & other) const noexcept
{
  if (auto o = dynamic_cast<const FunctionToPointerOperation *>(&other))
  {
    return *FunctionType() == *o->FunctionType();
  }
  else
  {
    return false;
  }
}

[[nodiscard]] std::string
FunctionToPointerOperation::debug_string() const
{
  return "FunPtr(" + FunctionType()->debug_string() + ")";
}

[[nodiscard]] std::unique_ptr<rvsdg::Operation>
FunctionToPointerOperation::copy() const
{
  return Create(FunctionType());
}

std::unique_ptr<FunctionToPointerOperation>
FunctionToPointerOperation::Create(std::shared_ptr<const rvsdg::FunctionType> fn)
{
  return std::make_unique<FunctionToPointerOperation>(std::move(fn));
}

std::optional<std::vector<rvsdg::Output *>>
FunctionToPointerOperation::invertFunctionToPointer(
    const FunctionToPointerOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  const auto & operand = *operands[0];

  if (const auto node = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(operand))
  {
    if (const auto ptrToFnOperation =
            dynamic_cast<const PointerToFunctionOperation *>(&node->GetOperation()))
    {
      if (*ptrToFnOperation->FunctionType() == *operation.FunctionType())
      {
        return std::vector({ node->input(0)->origin() });
      }
    }
  }

  return std::nullopt;
}

PointerToFunctionOperation::~PointerToFunctionOperation() noexcept
{}

PointerToFunctionOperation::PointerToFunctionOperation(
    std::shared_ptr<const rvsdg::FunctionType> fn)
    : UnaryOperation(PointerType::Create(), fn),
      FunctionType_(std::move(fn))
{}

bool
PointerToFunctionOperation::operator==(const Operation & other) const noexcept
{
  if (auto o = dynamic_cast<const PointerToFunctionOperation *>(&other))
  {
    return *FunctionType() == *o->FunctionType();
  }
  else
  {
    return false;
  }
}

[[nodiscard]] std::string
PointerToFunctionOperation::debug_string() const
{
  return "PtrFun(" + FunctionType()->debug_string() + ")";
}

[[nodiscard]] std::unique_ptr<rvsdg::Operation>
PointerToFunctionOperation::copy() const
{
  return Create(FunctionType());
}

std::optional<std::vector<rvsdg::Output *>>
PointerToFunctionOperation::invertPointerToFunction(
    const PointerToFunctionOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  const auto & operand = *operands[0];

  if (const auto node = rvsdg::TryGetOwnerNode<rvsdg::SimpleNode>(operand))
  {
    if (const auto fnToPtrOperation =
            dynamic_cast<const FunctionToPointerOperation *>(&node->GetOperation()))
    {
      if (*fnToPtrOperation->FunctionType() == *operation.FunctionType())
      {
        return std::vector({ node->input(0)->origin() });
      }
    }
  }

  return std::nullopt;
}

std::unique_ptr<PointerToFunctionOperation>
PointerToFunctionOperation::Create(std::shared_ptr<const rvsdg::FunctionType> fn)
{
  return std::make_unique<PointerToFunctionOperation>(std::move(fn));
}

}
