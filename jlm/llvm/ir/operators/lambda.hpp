/*
 * Copyright 2018 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_IR_OPERATORS_LAMBDA_HPP
#define JLM_LLVM_IR_OPERATORS_LAMBDA_HPP

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/CallingConvention.hpp>
#include <jlm/llvm/ir/Linkage.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/rvsdg/lambda.hpp>

#include <utility>

namespace jlm::llvm
{

/** \brief Lambda operation
 *
 * A lambda operation determines a lambda's name and \ref rvsdg::FunctionType "function type".
 */
class LlvmLambdaOperation final : public rvsdg::LambdaOperation
{
public:
  ~LlvmLambdaOperation() override;

  LlvmLambdaOperation(
      std::shared_ptr<const jlm::rvsdg::FunctionType> type,
      std::string name,
      const jlm::llvm::Linkage & linkage,
      jlm::llvm::CallingConvention callingConvention_,
      jlm::llvm::AttributeList attributeList);

  [[nodiscard]] const std::string &
  name() const noexcept
  {
    return name_;
  }

  [[nodiscard]] const jlm::llvm::Linkage &
  linkage() const noexcept
  {
    return linkage_;
  }

  [[nodiscard]] CallingConvention
  callingConvention() const noexcept
  {
    return callingConvention_;
  }

  [[nodiscard]] const jlm::llvm::AttributeList &
  attributeList() const noexcept
  {
    return attributeList_;
  }

  [[nodiscard]] std::string
  debug_string() const override;

  bool
  operator==(const Operation & other) const noexcept override;

  [[nodiscard]] std::unique_ptr<Operation>
  copy() const override;

  /**
   * Extracts the IO state function argument from the given lambda node.
   * @param lambdaNode the lamaba node. Its operation must be a LlvmLambdaOperation
   * @return the IO state argument of the lambda
   */
  [[nodiscard]] static rvsdg::Output &
  getIOStateArgument(const rvsdg::LambdaNode & lambdaNode) noexcept;

  /**
   * Extracts the memory state function argument from the given lambda node.
   * @param lambdaNode the lamaba node. Its operation must be a LlvmLambdaOperation
   * @return the memory state argument of the lambda
   */
  [[nodiscard]] static rvsdg::Output &
  getMemoryStateArgument(const rvsdg::LambdaNode & lambdaNode) noexcept;

  /**
   * Extracts the memory state function result from the given lambda node.
   * @param lambdaNode the lamaba node. Its operation must be a LlvmLambdaOperation
   * @return the memory state result of the lambda
   */
  [[nodiscard]] static rvsdg::Input &
  getMemoryStateResult(const rvsdg::LambdaNode & lambdaNode) noexcept;

  static std::unique_ptr<LlvmLambdaOperation>
  Create(
      std::shared_ptr<const jlm::rvsdg::FunctionType> type,
      std::string name,
      const jlm::llvm::Linkage & linkage,
      jlm::llvm::CallingConvention callingConvention,
      jlm::llvm::AttributeList attributeList)
  {
    return std::make_unique<LlvmLambdaOperation>(
        std::move(type),
        std::move(name),
        linkage,
        callingConvention,
        std::move(attributeList));
  }

  /**
   * Helper for creating an LlvmLambdaOperation with default calling convention
   * and empty attribute sets.
   */
  static std::unique_ptr<LlvmLambdaOperation>
  Create(
      std::shared_ptr<const jlm::rvsdg::FunctionType> type,
      std::string name,
      const jlm::llvm::Linkage & linkage)
  {
    return std::make_unique<LlvmLambdaOperation>(
        std::move(type),
        std::move(name),
        linkage,
        jlm::llvm::CallingConvention::Default,
        AttributeList::createEmptyList());
  }

private:
  /**
   * Ensures that the function type has arguments and results in the way expected by the operation.
   * Function arguments should look like:
   *  <regular value arguments> <IO state argument> <memory state argument>
   *
   * Function results should look like:
   *  <regular value results> <IO state result> <memory state result>
   *
   * @throws if the FunctionType does not fit the pattern expected of an LlvmLambdaOperation
   */
  void
  checkFunctionType();

  std::string name_;
  jlm::llvm::Linkage linkage_;
  jlm::llvm::CallingConvention callingConvention_;
  /**
   * Collection containing function attributes, return type attributes and parameter attributes.
   * The number of parameter attribute sets can be less than the number of function parameters,
   * if the final parameters do not have any attributes.
   */
  jlm::llvm::AttributeList attributeList_;
};

}

#endif
