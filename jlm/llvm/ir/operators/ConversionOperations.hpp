/*
 * Copyright 2017 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_IR_OPERATORS_CONVERSIONOPERATIONS_HPP
#define JLM_LLVM_IR_OPERATORS_CONVERSIONOPERATIONS_HPP

#include <jlm/llvm/ir/ThreeAddressCode.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/rvsdg/bitstring.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/unary.hpp>

namespace jlm::llvm
{

class BitCastOperation final : public rvsdg::UnaryOperation
{
public:
  ~BitCastOperation() noexcept override;

  BitCastOperation(
      std::shared_ptr<const jlm::rvsdg::Type> srctype,
      std::shared_ptr<const jlm::rvsdg::Type> dsttype)
      : UnaryOperation(srctype, dsttype)
  {
    check_types(srctype, dsttype);
  }

  BitCastOperation(const BitCastOperation &) = default;

  explicit BitCastOperation(Operation &&) = delete;

  BitCastOperation &
  operator=(const Operation &) = delete;

  BitCastOperation &
  operator=(Operation &&) = delete;

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand, std::shared_ptr<const jlm::rvsdg::Type> type)
  {
    auto pair = check_types(operand->Type(), type);

    auto op = std::make_unique<BitCastOperation>(pair.first, pair.second);
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static jlm::rvsdg::Output *
  create(jlm::rvsdg::Output * operand, std::shared_ptr<const jlm::rvsdg::Type> rtype)
  {
    auto pair = check_types(operand->Type(), rtype);
    return rvsdg::CreateOpNode<BitCastOperation>({ operand }, pair.first, pair.second).output(0);
  }

private:
  static std::pair<std::shared_ptr<const jlm::rvsdg::Type>, std::shared_ptr<const jlm::rvsdg::Type>>
  check_types(
      const std::shared_ptr<const jlm::rvsdg::Type> & otype,
      const std::shared_ptr<const jlm::rvsdg::Type> & rtype)
  {
    if (otype->Kind() != rvsdg::TypeKind::Value)
      throw util::Error("expected value type.");

    if (rtype->Kind() != rvsdg::TypeKind::Value)
      throw util::Error("expected value type.");

    return std::make_pair(otype, rtype);
  }
};

class SExtOperation final : public rvsdg::UnaryOperation
{
public:
  ~SExtOperation() noexcept override;

  SExtOperation(
      std::shared_ptr<const IntegerType> srctype,
      std::shared_ptr<const IntegerType> dsttype)
      : UnaryOperation(srctype, dsttype)
  {}

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  inline size_t
  nsrcbits() const noexcept
  {
    return std::static_pointer_cast<const IntegerType>(argument(0))->numBits();
  }

  inline size_t
  ndstbits() const noexcept
  {
    return std::static_pointer_cast<const IntegerType>(result(0))->numBits();
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & type)
  {
    auto sourceType = std::dynamic_pointer_cast<const IntegerType>(operand->Type());
    auto resultType = std::dynamic_pointer_cast<const IntegerType>(type);
    if (!sourceType || !resultType)
      throw util::Error("expected integer type.");

    auto operation = std::make_unique<SExtOperation>(std::move(sourceType), std::move(resultType));
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static rvsdg::SimpleNode &
  createNode(const size_t numResultBits, rvsdg::Output & operand);

  static rvsdg::Output &
  create(size_t ndstbits, rvsdg::Output & operand);

  /**
   * Performs constant folding by statically evaluating the constant operand and replacing the
   * operations result with the resulting constant.
   *
   * @param operation The \ref SExtOperation on which the transformation is performed.
   * @param operands The operands of the \ref SExtOperation node.
   *
   * @return If the normalization could be applied, then the result of the \ref SExtOperation
   * after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  foldConstant(const SExtOperation & operation, const std::vector<rvsdg::Output *> & operands);
};

class ZExtOperation final : public rvsdg::UnaryOperation
{
public:
  ~ZExtOperation() noexcept override;

  ZExtOperation(
      std::shared_ptr<const IntegerType> srctype,
      std::shared_ptr<const IntegerType> dsttype)
      : UnaryOperation(srctype, dsttype)
  {
    if (dsttype->numBits() < srctype->numBits())
      throw util::Error("# destination bits must be greater than # source bits.");
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  inline size_t
  nsrcbits() const noexcept
  {
    return std::static_pointer_cast<const IntegerType>(argument(0))->numBits();
  }

  inline size_t
  ndstbits() const noexcept
  {
    return std::static_pointer_cast<const IntegerType>(result(0))->numBits();
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand, const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto sourceType = std::dynamic_pointer_cast<const IntegerType>(operand->Type());
    auto resultType = std::dynamic_pointer_cast<const IntegerType>(type);
    if (!sourceType || !resultType)
      throw util::Error("expected integer type.");

    auto operation = std::make_unique<ZExtOperation>(std::move(sourceType), std::move(resultType));
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static rvsdg::SimpleNode &
  createNode(const size_t numResultBits, rvsdg::Output & operand);

  static rvsdg::Output &
  create(size_t ndstbits, rvsdg::Output & operand)
  {
    return *createNode(ndstbits, operand).output(0);
  }

  /**
   * Performs constant folding by statically evaluating the constant operand and replacing the
   * operations result with the resulting constant.
   *
   * @param operation The \ref ZExtOperation on which the transformation is performed.
   * @param operands The operands of the \ref ZExtOperation node.
   *
   * @return If the normalization could be applied, then the result of the \ref ZExtOperation
   * after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  foldConstant(const ZExtOperation & operation, const std::vector<rvsdg::Output *> & operands);
};

class TruncOperation final : public rvsdg::UnaryOperation
{
public:
  ~TruncOperation() noexcept override;

  TruncOperation(
      const std::shared_ptr<const IntegerType> & operandType,
      const std::shared_ptr<const IntegerType> & resultType)
      : UnaryOperation(operandType, resultType)
  {
    if (operandType->numBits() < resultType->numBits())
      throw util::Error("expected operand's #bits to be larger than results' #bits.");
  }

  TruncOperation(
      std::shared_ptr<const rvsdg::Type> operandType,
      std::shared_ptr<const rvsdg::Type> resultType)
      : TruncOperation(
            checkIntegerType(std::move(operandType)),
            checkIntegerType(std::move(resultType)))
  {}

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  inline size_t
  nsrcbits() const noexcept
  {
    return std::static_pointer_cast<const IntegerType>(argument(0))->numBits();
  }

  inline size_t
  ndstbits() const noexcept
  {
    return std::static_pointer_cast<const IntegerType>(result(0))->numBits();
  }

  static std::unique_ptr<ThreeAddressCode>
  createTac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    auto sourceType = checkIntegerType(operand->Type());
    auto destinationType = checkIntegerType(resultType);

    auto truncOperation =
        std::make_unique<TruncOperation>(std::move(sourceType), std::move(destinationType));
    return ThreeAddressCode::create(std::move(truncOperation), { operand });
  }

  static rvsdg::SimpleNode &
  createNode(rvsdg::Output & operand, std::shared_ptr<const rvsdg::Type> resultType);

  static rvsdg::Output &
  create(size_t ndstbits, rvsdg::Output & operand)
  {
    return *createNode(operand, rvsdg::BitType::Create(ndstbits)).output(0);
  }

  /**
   * Performs constant folding by statically evaluating the constant operand and replacing the
   * operations result with the resulting constant.
   *
   * @param operation The \ref TruncOperation on which the transformation is performed.
   * @param operands The operands of the \ref TruncOperation node.
   *
   * @return If the normalization could be applied, then the result of the \ref TruncOperation
   * after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  foldConstant(const TruncOperation & operation, const std::vector<rvsdg::Output *> & operands);

private:
  static std::shared_ptr<const IntegerType>
  checkIntegerType(const std::shared_ptr<const rvsdg::Type> & type)
  {
    if (auto integerType = std::dynamic_pointer_cast<const IntegerType>(type))
    {
      return integerType;
    }

    throw std::logic_error("expected integer type.");
  }
};

// FIXME: Remove again once conversion from BitType to IntegerType is completed.
class BitToIntegerTypeOperation final : public rvsdg::UnaryOperation
{
public:
  ~BitToIntegerTypeOperation() noexcept override;

  explicit BitToIntegerTypeOperation(std::shared_ptr<const rvsdg::BitType> operandType)
      : UnaryOperation(std::move(operandType), IntegerType::create(operandType->nbits()))
  {}

  explicit BitToIntegerTypeOperation(std::shared_ptr<const rvsdg::Type> operandType);

  BitToIntegerTypeOperation(
      const std::shared_ptr<const rvsdg::Type> & operandType,
      const std::shared_ptr<const rvsdg::Type> & resultType);

  [[nodiscard]] std::shared_ptr<const rvsdg::BitType>
  getBitType() const
  {
    return std::dynamic_pointer_cast<const rvsdg::BitType>(argument(0));
  }

  [[nodiscard]] std::shared_ptr<const IntegerType>
  getIntegerType() const
  {
    return std::dynamic_pointer_cast<const IntegerType>(result(0));
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<ThreeAddressCode>
  createTac(const Variable * operand)
  {
    auto operation = std::make_unique<BitToIntegerTypeOperation>(operand->Type());
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static rvsdg::SimpleNode &
  createNode(rvsdg::Output & operand, std::shared_ptr<const rvsdg::Type> resultType)
  {
    return rvsdg::CreateOpNode<BitToIntegerTypeOperation>(
        { &operand },
        operand.Type(),
        std::move(resultType));
  }

  /**
   * Removes a \ref BitToIntegerTypeOperation node whose operand is produced by an
   * \ref IntegerToBitTypeOperation node:
   *
   * integer = BitToIntegerTypeOperation(IntegerToBitTypeOperation(bit))
   * =>
   * integer = bit
   *
   * @param operation The \ref BitToIntegerTypeOperation on which the transformation is performed.
   * @param operands The operands of the \ref BitToIntegerTypeOperation node.
   *
   * @return If the normalization could be applied, then the results of the
   * \ref BitToIntegerTypeOperation after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  normalizeInverse(
      const BitToIntegerTypeOperation & operation,
      const std::vector<rvsdg::Output *> & operands);
};

// FIXME: Remove again once conversion from BitType to IntegerType is completed.
class IntegerToBitTypeOperation final : public rvsdg::UnaryOperation
{
public:
  ~IntegerToBitTypeOperation() noexcept override;

  explicit IntegerToBitTypeOperation(const std::shared_ptr<const IntegerType> & operandType)
      : UnaryOperation(operandType, rvsdg::BitType::Create(operandType->numBits()))
  {}

  explicit IntegerToBitTypeOperation(std::shared_ptr<const rvsdg::Type> operandType);

  IntegerToBitTypeOperation(
      const std::shared_ptr<const rvsdg::Type> & operandType,
      const std::shared_ptr<const rvsdg::Type> & resultType);

  [[nodiscard]] std::shared_ptr<const IntegerType>
  getIntegerType() const
  {
    return std::dynamic_pointer_cast<const IntegerType>(argument(0));
  }

  [[nodiscard]] std::shared_ptr<const rvsdg::BitType>
  getBitType() const
  {
    return std::dynamic_pointer_cast<const rvsdg::BitType>(result(0));
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<ThreeAddressCode>
  createTac(const Variable * operand)
  {
    auto operation = std::make_unique<IntegerToBitTypeOperation>(operand->Type());
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static rvsdg::SimpleNode &
  createNode(rvsdg::Output & operand, std::shared_ptr<const rvsdg::Type> resultType)
  {
    return rvsdg::CreateOpNode<IntegerToBitTypeOperation>(
        { &operand },
        operand.Type(),
        std::move(resultType));
  }

  /**
   * Removes an \ref IntegerToBitTypeOperation node whose operand is produced by a
   * \ref BitToIntegerTypeOperation node:
   *
   * bit = IntegerToBitTypeOperation(BitToIntegerTypeOperation(integer))
   * =>
   * bit = integer
   *
   * @param operation The \ref IntegerToBitTypeOperation on which the transformation is performed.
   * @param operands The operands of the \ref IntegerToBitTypeOperation node.
   *
   * @return If the normalization could be applied, then the results of the
   * \ref IntegerToBitTypeOperation after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  normalizeInverse(
      const IntegerToBitTypeOperation & operation,
      const std::vector<rvsdg::Output *> & operands);
};

class PtrToIntOperation final : public rvsdg::UnaryOperation
{
public:
  ~PtrToIntOperation() noexcept override;

  PtrToIntOperation(
      std::shared_ptr<const PointerType> ptype,
      std::shared_ptr<const IntegerType> itype)
      : UnaryOperation(std::move(ptype), std::move(itype))
  {}

  PtrToIntOperation(
      std::shared_ptr<const jlm::rvsdg::Type> srctype,
      std::shared_ptr<const jlm::rvsdg::Type> dsttype)
      : UnaryOperation(srctype, dsttype)
  {
    auto pt = dynamic_cast<const PointerType *>(srctype.get());
    if (!pt)
      throw util::Error("expected pointer type.");

    auto it = dynamic_cast<const IntegerType *>(dsttype.get());
    if (!it)
      throw util::Error("expected integer type.");
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  inline size_t
  nbits() const noexcept
  {
    return std::static_pointer_cast<const IntegerType>(result(0))->numBits();
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * argument, const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto pt = std::dynamic_pointer_cast<const PointerType>(argument->Type());
    if (!pt)
      throw util::Error("expected pointer type.");

    auto it = std::dynamic_pointer_cast<const IntegerType>(type);
    if (!it)
      throw util::Error("expected integer type.");

    auto op = std::make_unique<PtrToIntOperation>(std::move(pt), std::move(it));
    return ThreeAddressCode::create(std::move(op), { argument });
  }

  static rvsdg::SimpleNode &
  createNode(rvsdg::Output & operand, std::shared_ptr<const rvsdg::Type> resultType)
  {
    auto pointerType = std::dynamic_pointer_cast<const PointerType>(operand.Type());
    if (!pointerType)
      throw util::Error("expected pointer type.");

    const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(resultType);
    const auto integerType = std::dynamic_pointer_cast<const IntegerType>(resultType);
    if (!bitType && !integerType)
      throw util::Error("expected integer or bitstring type.");

    auto internalType = integerType ? integerType : IntegerType::create(bitType->nbits());
    auto & operation = rvsdg::CreateOpNode<PtrToIntOperation>(
        { &operand },
        std::move(pointerType),
        std::move(internalType));
    if (integerType)
      return operation;

    return IntegerToBitTypeOperation::createNode(*operation.output(0), bitType);
  }
};

class FPExtOperation final : public rvsdg::UnaryOperation
{
public:
  ~FPExtOperation() noexcept override;

  FPExtOperation(const fpsize & srcsize, const fpsize & dstsize)
      : UnaryOperation(FloatingPointType::Create(srcsize), FloatingPointType::Create(dstsize))
  {
    if (srcsize == fpsize::flt && dstsize == fpsize::half)
      throw util::Error("destination type size must be bigger than source type size.");
  }

  FPExtOperation(
      const std::shared_ptr<const FloatingPointType> & operandType,
      const std::shared_ptr<const FloatingPointType> & resultType)
      : UnaryOperation(operandType, resultType)
  {
    if (operandType->size() == fpsize::flt && resultType->size() == fpsize::half)
      throw util::Error("destination type size must be bigger than source type size.");
  }

  FPExtOperation(
      const std::shared_ptr<const rvsdg::Type> & operandType,
      const std::shared_ptr<const rvsdg::Type> & resultType)
      : UnaryOperation(operandType, resultType)
  {
    auto & operandFpType = checkAndExtractFloatingPointType(*operandType);
    auto & resultTFpType = checkAndExtractFloatingPointType(*resultType);

    if (operandFpType.size() == fpsize::flt && resultTFpType.size() == fpsize::half)
      throw util::Error("destination type size must be bigger than source type size.");
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  inline const fpsize &
  srcsize() const noexcept
  {
    return std::static_pointer_cast<const FloatingPointType>(argument(0))->size();
  }

  inline const fpsize &
  dstsize() const noexcept
  {
    return std::static_pointer_cast<const FloatingPointType>(result(0))->size();
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    auto op = std::make_unique<FPExtOperation>(operand->Type(), resultType);
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static rvsdg::SimpleNode &
  createNode(rvsdg::Output & operand, const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    return rvsdg::CreateOpNode<FPExtOperation>({ &operand }, operand.Type(), resultType);
  }

  /**
   * Performs constant folding by statically evaluating the constant operand and replacing the
   * operations result with the resulting constant.
   *
   * @param operation The \ref FPExtOperation on which the transformation is performed.
   * @param operands The operands of the \ref FPExtOperation node.
   *
   * @return If the normalization could be applied, then the result of the \ref FPExtOperation
   * after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  foldConstant(const FPExtOperation & operation, const std::vector<rvsdg::Output *> & operands);

private:
  static const FloatingPointType &
  checkAndExtractFloatingPointType(const rvsdg::Type & type)
  {
    if (const auto fpType = dynamic_cast<const FloatingPointType *>(&type))
      return *fpType;

    throw util::Error("Expected floating point type.");
  }
};

class FPTruncOperation final : public rvsdg::UnaryOperation
{
public:
  ~FPTruncOperation() noexcept override;

  FPTruncOperation(const fpsize & srcsize, const fpsize & dstsize)
      : UnaryOperation(FloatingPointType::Create(srcsize), FloatingPointType::Create(dstsize))
  {
    if (srcsize == fpsize::half || (srcsize == fpsize::flt && dstsize != fpsize::half)
        || (srcsize == fpsize::dbl && dstsize == fpsize::dbl))
      throw util::Error("destination tpye size must be smaller than source size type.");
  }

  FPTruncOperation(
      const std::shared_ptr<const FloatingPointType> & srctype,
      const std::shared_ptr<const FloatingPointType> & dsttype)
      : UnaryOperation(srctype, dsttype)
  {
    if (srctype->size() == fpsize::flt && dsttype->size() == fpsize::half)
      throw util::Error("destination type size must be bigger than source type size.");
  }

  FPTruncOperation(
      const std::shared_ptr<const rvsdg::Type> & operandType,
      const std::shared_ptr<const rvsdg::Type> & resultType)
      : UnaryOperation(operandType, resultType)
  {
    auto & operandFpType = checkAndExtractFloatingPointType(*operandType);
    auto & resultTFpType = checkAndExtractFloatingPointType(*resultType);

    if (operandFpType.size() == fpsize::half
        || (operandFpType.size() == fpsize::flt && resultTFpType.size() != fpsize::half)
        || (operandFpType.size() == fpsize::dbl && resultTFpType.size() == fpsize::dbl))
      throw util::Error("destination type size must be smaller than source size type.");
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  inline const fpsize &
  srcsize() const noexcept
  {
    return std::static_pointer_cast<const FloatingPointType>(argument(0))->size();
  }

  inline const fpsize &
  dstsize() const noexcept
  {
    return std::static_pointer_cast<const FloatingPointType>(result(0))->size();
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand, std::shared_ptr<const jlm::rvsdg::Type> resultType)
  {
    auto op = std::make_unique<FPTruncOperation>(operand->Type(), resultType);
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static rvsdg::SimpleNode &
  createNode(rvsdg::Output & operand, const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    return rvsdg::CreateOpNode<FPTruncOperation>({ &operand }, operand.Type(), resultType);
  }

  /**
   * Performs constant folding by statically evaluating the constant operand and replacing the
   * operations result with the resulting constant.
   *
   * @param operation The \ref FPTruncOperation on which the transformation is performed.
   * @param operands The operands of the \ref FPTruncOperation node.
   *
   * @return If the normalization could be applied, then the result of the \ref FPTruncOperation
   * after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  foldConstant(const FPTruncOperation & operation, const std::vector<rvsdg::Output *> & operands);

private:
  static const FloatingPointType &
  checkAndExtractFloatingPointType(const rvsdg::Type & type)
  {
    if (const auto fpType = dynamic_cast<const FloatingPointType *>(&type))
      return *fpType;

    throw util::Error("Expected floating point type.");
  }
};

class UIToFPOperation final : public rvsdg::UnaryOperation
{
public:
  ~UIToFPOperation() noexcept override;

  UIToFPOperation(
      std::shared_ptr<const IntegerType> srctype,
      std::shared_ptr<const FloatingPointType> dsttype)
      : UnaryOperation(std::move(srctype), std::move(dsttype))
  {}

  UIToFPOperation(
      std::shared_ptr<const jlm::rvsdg::Type> optype,
      std::shared_ptr<const jlm::rvsdg::Type> restype)
      : UnaryOperation(optype, restype)
  {
    auto st = dynamic_cast<const IntegerType *>(optype.get());
    if (!st)
      throw util::Error("expected integer type.");

    auto rt = dynamic_cast<const FloatingPointType *>(restype.get());
    if (!rt)
      throw util::Error("expected floating point type.");
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand, const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto st = std::dynamic_pointer_cast<const IntegerType>(operand->Type());
    if (!st)
      throw util::Error("expected integer type.");

    auto rt = std::dynamic_pointer_cast<const FloatingPointType>(type);
    if (!rt)
      throw util::Error("expected floating point type.");

    auto op = std::make_unique<UIToFPOperation>(std::move(st), std::move(rt));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static rvsdg::SimpleNode &
  createNode(rvsdg::Output & operand, std::shared_ptr<const FloatingPointType> resultType)
  {
    const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(operand.Type());
    const auto integerType = std::dynamic_pointer_cast<const IntegerType>(operand.Type());
    if (!bitType && !integerType)
      throw util::Error("expected integer or bitstring type.");

    auto internalType = integerType ? integerType : IntegerType::create(bitType->nbits());
    auto internalOperand = &operand;
    if (bitType)
    {
      auto & conversion = BitToIntegerTypeOperation::createNode(operand, internalType);
      internalOperand = conversion.output(0);
    }

    auto & operation = rvsdg::CreateOpNode<UIToFPOperation>(
        { internalOperand },
        std::move(internalType),
        std::move(resultType));
    return operation;
  }
};

class SIToFPOperation final : public rvsdg::UnaryOperation
{
public:
  ~SIToFPOperation() noexcept override;

  SIToFPOperation(
      std::shared_ptr<const IntegerType> srctype,
      std::shared_ptr<const FloatingPointType> dsttype)
      : UnaryOperation(std::move(srctype), std::move(dsttype))
  {}

  SIToFPOperation(
      std::shared_ptr<const jlm::rvsdg::Type> srctype,
      std::shared_ptr<const jlm::rvsdg::Type> dsttype)
      : UnaryOperation(srctype, dsttype)
  {
    auto st = dynamic_cast<const IntegerType *>(srctype.get());
    if (!st)
      throw util::Error("expected integer type.");

    auto rt = dynamic_cast<const FloatingPointType *>(dsttype.get());
    if (!rt)
      throw util::Error("expected floating point type.");
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand, const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto st = std::dynamic_pointer_cast<const IntegerType>(operand->Type());
    if (!st)
      throw util::Error("expected integer type.");

    auto rt = std::dynamic_pointer_cast<const FloatingPointType>(type);
    if (!rt)
      throw util::Error("expected floating point type.");

    auto op = std::make_unique<SIToFPOperation>(std::move(st), std::move(rt));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static rvsdg::SimpleNode &
  createNode(rvsdg::Output & operand, std::shared_ptr<const FloatingPointType> resultType)
  {
    const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(operand.Type());
    const auto integerType = std::dynamic_pointer_cast<const IntegerType>(operand.Type());
    if (!bitType && !integerType)
      throw util::Error("expected integer or bitstring type.");

    auto internalType = integerType ? integerType : IntegerType::create(bitType->nbits());
    auto * internalOperand = &operand;
    if (bitType)
    {
      auto & conversion = BitToIntegerTypeOperation::createNode(operand, internalType);
      internalOperand = conversion.output(0);
    }

    return rvsdg::CreateOpNode<SIToFPOperation>(
        { internalOperand },
        std::move(internalType),
        std::move(resultType));
  }
};

class IntToPtrOperation final : public rvsdg::UnaryOperation
{
public:
  ~IntToPtrOperation() noexcept override;

  explicit IntToPtrOperation(std::shared_ptr<const IntegerType> operandType)
      : UnaryOperation(std::move(operandType), PointerType::Create())
  {}

  explicit IntToPtrOperation(const std::shared_ptr<const rvsdg::Type> & operandType)
      : UnaryOperation(checkAndExtractOperandType(operandType), PointerType::Create())
  {}

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  size_t
  nbits() const noexcept
  {
    return std::static_pointer_cast<const IntegerType>(argument(0))->numBits();
  }

  static std::unique_ptr<ThreeAddressCode>
  createTac(const Variable * argument)
  {
    const auto operandType = checkAndExtractOperandType(argument->Type());
    auto op = std::make_unique<IntToPtrOperation>(operandType);
    return ThreeAddressCode::create(std::move(op), { argument });
  }

  static rvsdg::Output *
  create(rvsdg::Output * operand)
  {
    const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(operand->Type());
    auto integerType = std::dynamic_pointer_cast<const IntegerType>(operand->Type());
    if (!bitType && !integerType)
      throw util::Error("Expected integer or bits type.");

    if (bitType)
      integerType = IntegerType::create(bitType->nbits());

    auto * integerOperand = operand;
    if (bitType)
      integerOperand = BitToIntegerTypeOperation::createNode(*operand, integerType).output(0);

    return rvsdg::CreateOpNode<IntToPtrOperation>({ integerOperand }, integerType).output(0);
  }

private:
  static std::shared_ptr<const IntegerType>
  checkAndExtractOperandType(const std::shared_ptr<const rvsdg::Type> & operandType)
  {
    if (auto integerType = std::dynamic_pointer_cast<const IntegerType>(operandType))
      return integerType;

    throw std::logic_error("expected integer type.");
  }
};

class FPToUIOperation final : public rvsdg::UnaryOperation
{
public:
  ~FPToUIOperation() noexcept override;

  FPToUIOperation(const fpsize size, std::shared_ptr<const IntegerType> resultType)
      : UnaryOperation(FloatingPointType::Create(size), std::move(resultType))
  {}

  FPToUIOperation(
      std::shared_ptr<const FloatingPointType> operandType,
      std::shared_ptr<const IntegerType> resultType)
      : UnaryOperation(std::move(operandType), std::move(resultType))
  {}

  FPToUIOperation(
      const std::shared_ptr<const rvsdg::Type> & operandType,
      const std::shared_ptr<const rvsdg::Type> & resultType)
      : UnaryOperation(operandType, resultType)
  {
    checkAndExtractOperandType(operandType);
    checkAndExtractResultType(resultType);
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<ThreeAddressCode>
  createTac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & type)
  {
    auto operandType = checkAndExtractOperandType(operand->Type());
    auto integerType = checkAndExtractResultType(type);
    auto operation =
        std::make_unique<FPToUIOperation>(std::move(operandType), std::move(integerType));
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

private:
  static std::shared_ptr<const FloatingPointType>
  checkAndExtractOperandType(const std::shared_ptr<const rvsdg::Type> & operandType)
  {
    if (auto fpType = std::dynamic_pointer_cast<const FloatingPointType>(operandType))
    {
      return fpType;
    }

    throw std::logic_error("Expected floating point type.");
  }

  static std::shared_ptr<const IntegerType>
  checkAndExtractResultType(const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    if (auto integerType = std::dynamic_pointer_cast<const IntegerType>(resultType))
    {
      return integerType;
    }

    throw std::logic_error("Expected integer type.");
  }
};

class FPToSIOperation final : public rvsdg::UnaryOperation
{
public:
  ~FPToSIOperation() noexcept override;

  FPToSIOperation(const fpsize size, std::shared_ptr<const IntegerType> resultType)
      : UnaryOperation(FloatingPointType::Create(size), std::move(resultType))
  {}

  FPToSIOperation(
      std::shared_ptr<const FloatingPointType> operandType,
      std::shared_ptr<const IntegerType> resultType)
      : UnaryOperation(std::move(operandType), std::move(resultType))
  {}

  FPToSIOperation(
      const std::shared_ptr<const rvsdg::Type> & operandType,
      const std::shared_ptr<const rvsdg::Type> & resultType)
      : UnaryOperation(operandType, resultType)
  {
    checkAndExtractOperandType(operandType);
    checkAndExtractResultType(resultType);
  }

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<ThreeAddressCode>
  createTac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & type)
  {
    auto operandType = checkAndExtractOperandType(operand->Type());
    auto integerType = checkAndExtractResultType(type);
    auto op = std::make_unique<FPToSIOperation>(std::move(operandType), std::move(integerType));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

private:
  static std::shared_ptr<const FloatingPointType>
  checkAndExtractOperandType(const std::shared_ptr<const rvsdg::Type> & operandType)
  {
    if (auto fpType = std::dynamic_pointer_cast<const FloatingPointType>(operandType))
    {
      return fpType;
    }

    throw std::logic_error("Expected floating point type.");
  }

  static std::shared_ptr<const IntegerType>
  checkAndExtractResultType(const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    if (auto integerType = std::dynamic_pointer_cast<const IntegerType>(resultType))
    {
      return integerType;
    }

    throw std::logic_error("Expected integer type.");
  }
};

class ControlToIntOperation final : public rvsdg::SimpleOperation
{
public:
  ~ControlToIntOperation() noexcept override;

  ControlToIntOperation(
      std::shared_ptr<const rvsdg::ControlType> operandType,
      std::shared_ptr<const IntegerType> resultType)
      : SimpleOperation({ std::move(operandType) }, { std::move(resultType) })
  {}

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    auto controlType = std::dynamic_pointer_cast<const rvsdg::ControlType>(operand->Type());
    if (!controlType)
      throw util::Error("expected control type.");

    auto integerType = std::dynamic_pointer_cast<const IntegerType>(resultType);
    if (!integerType)
      throw util::Error("expected integer type.");

    auto operation =
        std::make_unique<ControlToIntOperation>(std::move(controlType), std::move(integerType));
    return ThreeAddressCode::create(std::move(operation), { operand });
  }
};

/**
  \brief Get address of compiled function object.
  */
class FunctionToPointerOperation final : public rvsdg::UnaryOperation
{
public:
  ~FunctionToPointerOperation() noexcept override;

  explicit FunctionToPointerOperation(std::shared_ptr<const rvsdg::FunctionType> fn);

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand)
  {
    const auto functionType = std::dynamic_pointer_cast<const rvsdg::FunctionType>(operand->Type());
    if (!functionType)
      throw util::Error("expected function type.");

    auto op = std::make_unique<FunctionToPointerOperation>(functionType);
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<FunctionToPointerOperation>
  Create(std::shared_ptr<const rvsdg::FunctionType> fn);

  const std::shared_ptr<const rvsdg::FunctionType> &
  FunctionType() const noexcept
  {
    return FunctionType_;
  }

  static rvsdg::SimpleNode &
  createNode(rvsdg::Output & operand)
  {
    const auto functionType = std::dynamic_pointer_cast<const rvsdg::FunctionType>(operand.Type());
    if (!functionType)
    {
      throw std::logic_error("Expect function type.");
    }

    return rvsdg::CreateOpNode<FunctionToPointerOperation>({ &operand }, functionType);
  }

  /**
   * Performs the inversion of the \ref FunctionToPointerOperation by detecting that its operand is
   * a \ref PointerToFunctionOperation.
   *
   * f = PointerToFunctionOperation x
   * p = FunctionToPointerOperation f
   * =>
   * p = x
   *
   * @param operation The \ref FunctionToPointerOperation on which the transformation is performed.
   * @param operands The operands of the \ref FunctionToPointerOperation node.
   *
   * @return If the normalization could be applied, then the result of the \ref
   * FunctionToPointerOperation after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  invertFunctionToPointer(
      const FunctionToPointerOperation & operation,
      const std::vector<rvsdg::Output *> & operands);

private:
  std::shared_ptr<const rvsdg::FunctionType> FunctionType_;
};

/**
  \brief Interpret pointer as callable function.
  */
class PointerToFunctionOperation final : public rvsdg::UnaryOperation
{
public:
  ~PointerToFunctionOperation() noexcept override;

  explicit PointerToFunctionOperation(std::shared_ptr<const rvsdg::FunctionType> fn);

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::string
  debug_string() const override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  static std::unique_ptr<llvm::ThreeAddressCode>
  createTac(const Variable * operand, std::shared_ptr<const rvsdg::FunctionType> functionType)
  {
    auto op = std::make_unique<PointerToFunctionOperation>(std::move(functionType));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<PointerToFunctionOperation>
  Create(std::shared_ptr<const rvsdg::FunctionType> fn);

  const std::shared_ptr<const rvsdg::FunctionType> &
  FunctionType() const noexcept
  {
    return FunctionType_;
  }

  /**
   * Performs the inversion of the \ref PointerToFunctionOperation by detecting that its operand is
   * a \ref FunctionToPointerOperation.
   *
   * f = FunctionToPointerOperation x
   * p = PointerToFunctionOperation f
   * =>
   * p = x
   *
   * @param operation The \ref PointerToFunctionOperation on which the transformation is performed.
   * @param operands The operands of the \ref PointerToFunctionOperation node.
   *
   * @return If the normalization could be applied, then the result of the \ref
   * PointerToFunctionOperation after the transformation. Otherwise, std::nullopt.
   */
  static std::optional<std::vector<rvsdg::Output *>>
  invertPointerToFunction(
      const PointerToFunctionOperation & operation,
      const std::vector<rvsdg::Output *> & operands);

private:
  std::shared_ptr<const rvsdg::FunctionType> FunctionType_;
};

}

#endif
