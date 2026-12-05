/*
 * Copyright 2017 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_IR_RVSDGMODULE_HPP
#define JLM_LLVM_IR_RVSDGMODULE_HPP

#include "jlm/rvsdg/FunctionType.hpp"
#include "jlm/rvsdg/node.hpp"
#include <cstddef>
#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/CallingConvention.hpp>
#include <jlm/llvm/ir/Linkage.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/rvsdg/RvsdgModule.hpp>
#include <jlm/util/file.hpp>
#include <memory>

namespace jlm::llvm
{

/**
 * Abstract class representing an import into the RVSDG of an external entity.
 * It is used to model LLVM module declarations, which are either functions and global variables.
 */
class LlvmGraphImport : public rvsdg::GraphImport
{
protected:
  LlvmGraphImport(
      rvsdg::Graph & graph,
      std::shared_ptr<const rvsdg::Type> importedType,
      std::string name,
      Linkage linkage)
      : GraphImport(graph, importedType, std::move(name)),
        Linkage_(std::move(linkage))
  {}

public:
  /**
   * Symbols are imported as references to an underlying function or global variable.
   * The imported type is the type of this reference, e.g., a pointer or function type.
   * The imported type is the actual type of the RVSDG region argument.
   *
   * @return the type used to reference the imported symbol.
   * @see LlvmFunctionImport::getFunctionType()
   * @see LlvmGlobalVariableImport::getValueType()
   */
  [[nodiscard]] const std::shared_ptr<const rvsdg::Type> &
  getImportedType() const noexcept
  {
    return rvsdg::Output::Type();
  }

  /**
   * @return the linkage of the imported symbol.
   */
  [[nodiscard]] const Linkage &
  linkage() const noexcept
  {
    return Linkage_;
  }

  /**
   * @return true if the imported symbol represents something constant,
   * like a constant global variable or a function. False otherwise.
   */
  [[nodiscard]] virtual bool
  isConstant() const noexcept = 0;

  /**
   * Makes a copy of this LlvmGraphImport in the given region.
   * @param region the region to create the copy in. Must be a root region.
   * @param input must be nullptr
   * @return the created copy
   */
  LlvmGraphImport &
  Copy(rvsdg::Region & region, rvsdg::StructuralInput * input) const override = 0;

private:
  std::shared_ptr<const rvsdg::Type> ValueType_;
  llvm::Linkage Linkage_;
};

/**
 * Class representing the import of a function defined in a different module.
 */
class LlvmFunctionImport : public LlvmGraphImport
{
  LlvmFunctionImport(
      rvsdg::Graph & graph,
      std::shared_ptr<const rvsdg::FunctionType> functionType,
      std::string name,
      Linkage linkage,
      CallingConvention callingConvention,
      AttributeList attributeList)
      : LlvmGraphImport(graph, std::move(functionType), std::move(name), linkage),
        callingConvention_(callingConvention),
        attributeList_(std::move(attributeList))
  {}

public:
  [[nodiscard]] std::shared_ptr<const rvsdg::FunctionType>
  getFunctionType() const noexcept
  {
    // Function imports use the type of the function itself as the reference type
    auto functionType = std::dynamic_pointer_cast<const rvsdg::FunctionType>(getImportedType());
    JLM_ASSERT(functionType);
    return functionType;
  }

  [[nodiscard]] bool
  isConstant() const noexcept override
  {
    // Functions are always constant
    return true;
  }

  [[nodiscard]] CallingConvention
  getCallingConvention() const noexcept
  {
    return callingConvention_;
  }

  [[nodiscard]] const AttributeList &
  getAttributeList() const noexcept
  {
    return attributeList_;
  }

  LlvmFunctionImport &
  Copy(rvsdg::Region & region, rvsdg::StructuralInput * input) const override;

  /**
   * Creates a new graph import representing an imported function.
   * @param graph the graph whose root region will contain the import as an argument
   * @param functionType the type of the function, which is also the type of the argument
   * @param name the name of the function symbol
   * @param linkage the linkage of the function symbol
   * @param callingConvention the calling convention of the function
   * @param attributeList the attribute list of the function, its return value and its parameters
   */
  [[nodiscard]] static LlvmFunctionImport &
  create(
      rvsdg::Graph & graph,
      std::shared_ptr<const rvsdg::FunctionType> functionType,
      std::string name,
      Linkage linkage,
      CallingConvention callingConvention,
      AttributeList attributeList)
  {
    auto imp = new LlvmFunctionImport(
        graph,
        std::move(functionType),
        std::move(name),
        linkage,
        callingConvention,
        std::move(attributeList));
    graph.GetRootRegion().addArgument(std::unique_ptr<LlvmFunctionImport>(imp));
    return *imp;
  }

  /**
   * Helper for creating function imports with default linkage,
   * default calling convention, and no attributes.
   */
  [[nodiscard]] static LlvmFunctionImport &
  create(
      rvsdg::Graph & graph,
      std::shared_ptr<const rvsdg::FunctionType> functionType,
      std::string name)
  {
    return create(
        graph,
        std::move(functionType),
        std::move(name),
        Linkage::externalLinkage,
        CallingConvention::Default,
        AttributeList::createEmptyList());
  }

private:
  CallingConvention callingConvention_;
  AttributeList attributeList_;
};

/**
 * Class representing the import of a global variable defined in a different module.
 */
class LlvmGlobalVariableImport : public LlvmGraphImport
{
  LlvmGlobalVariableImport(
      rvsdg::Graph & graph,
      std::shared_ptr<const rvsdg::Type> valueType,
      std::shared_ptr<const rvsdg::Type> importedType,
      std::string name,
      Linkage linkage,
      bool isConstant,
      size_t alignment)
      : LlvmGraphImport(graph, std::move(importedType), std::move(name), linkage),
        valueType_(std::move(valueType)),
        isConstant_(isConstant),
        alignment_(alignment)
  {}

public:
  /**
   * Gets the type of the variable being imported.
   * Since global variables are accessed by reference,
   * the RVSDG argument is only a reference type, accessed with \ref getImportedType().
   * This function gives the underlying value type of the variable.
   */
  [[nodiscard]] const std::shared_ptr<const jlm::rvsdg::Type> &
  getValueType() const noexcept
  {
    return valueType_;
  }

  [[nodiscard]] bool
  isConstant() const noexcept override
  {
    return isConstant_;
  }

  [[nodiscard]] size_t
  getAlignment() const noexcept
  {
    return alignment_;
  }

  LlvmGlobalVariableImport &
  Copy(rvsdg::Region & region, rvsdg::StructuralInput * input) const override;

  /**
   * Creates a new graph import representing a global variable.
   * @param graph the graph whose root region will contain the import as an argument
   * @param valueType the underlying type of the global variable
   * @param importedType the reference type used to access the global variable (e.g. PointerType)
   * @param name the name of the global variable symbol
   * @param linkage the linkage of the global variable symbol
   * @param isConstant true if the global variable is constant memory
   * @param alignment the alignment of the global variable
   */
  [[nodiscard]] static LlvmGlobalVariableImport &
  create(
      rvsdg::Graph & graph,
      std::shared_ptr<const rvsdg::Type> valueType,
      std::shared_ptr<const rvsdg::Type> importedType,
      std::string name,
      Linkage linkage,
      const bool isConstant,
      const size_t alignment)
  {
    auto imp = new LlvmGlobalVariableImport(
        graph,
        std::move(valueType),
        std::move(importedType),
        std::move(name),
        linkage,
        isConstant,
        alignment);
    graph.GetRootRegion().addArgument(std::unique_ptr<LlvmGlobalVariableImport>(imp));
    return *imp;
  }

private:
  std::shared_ptr<const rvsdg::Type> valueType_;
  bool isConstant_;
  size_t alignment_;
};

/**
 * An LLVM module utilizing the RVSDG representation.
 */
class LlvmRvsdgModule final : public rvsdg::RvsdgModule
{
public:
  ~LlvmRvsdgModule() noexcept override = default;

  LlvmRvsdgModule(util::FilePath sourceFileName, std::string targetTriple, std::string dataLayout)
      : RvsdgModule(std::move(sourceFileName)),
        DataLayout_(std::move(dataLayout)),
        TargetTriple_(std::move(targetTriple))
  {}

  LlvmRvsdgModule(
      util::FilePath sourceFileName,
      std::string targetTriple,
      std::string dataLayout,
      std::unique_ptr<rvsdg::Graph> rvsdg)
      : RvsdgModule(std::move(sourceFileName), std::move(rvsdg)),
        DataLayout_(std::move(dataLayout)),
        TargetTriple_(std::move(targetTriple))
  {}

  LlvmRvsdgModule(const LlvmRvsdgModule &) = delete;

  LlvmRvsdgModule(LlvmRvsdgModule &&) = delete;

  LlvmRvsdgModule &
  operator=(const LlvmRvsdgModule &) = delete;

  LlvmRvsdgModule &
  operator=(LlvmRvsdgModule &&) = delete;

  std::unique_ptr<RvsdgModule>
  copy() const override;

  [[nodiscard]] const util::FilePath &
  SourceFileName() const noexcept
  {
    return SourceFilePath().value();
  }

  [[nodiscard]] const std::string &
  TargetTriple() const noexcept
  {
    return TargetTriple_;
  }

  [[nodiscard]] const std::string &
  DataLayout() const noexcept
  {
    return DataLayout_;
  }

  static std::unique_ptr<LlvmRvsdgModule>
  Create(
      const util::FilePath & sourceFileName,
      const std::string & targetTriple,
      const std::string & dataLayout)
  {
    return std::make_unique<LlvmRvsdgModule>(sourceFileName, targetTriple, dataLayout);
  }

private:
  std::string DataLayout_;
  std::string TargetTriple_;
};

}

#endif
