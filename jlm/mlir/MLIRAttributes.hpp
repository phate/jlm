/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_MLIR_MLIRATTRIBUTES_HPP
#define JLM_MLIR_MLIRATTRIBUTES_HPP

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/CallingConvention.hpp>
#include <jlm/rvsdg/type.hpp>

#include <mlir/IR/Attributes.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Operation.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace jlm::mlir
{

/**
 * Hook converting a jlm type to an MLIR type.
 */
using JlmToMlirTypeConverter = std::function<::mlir::Type(const jlm::rvsdg::Type &)>;

/** \see JlmToMlirTypeConverter
 */
using MlirToJlmTypeConverter =
    std::function<std::shared_ptr<const jlm::rvsdg::Type>(const ::mlir::Type &)>;

/**
 * Encodes an attribute set as a dictionary with enum, integer and type
 * attributes keyed by their LLVM spelling under the "llvm." prefix.
 *
 * @throws jlm::util::Error if a kind cannot be spelled, a string attribute's name collides with the
 * LLVM prefix, or a carried type cannot be converted.
 */
::mlir::DictionaryAttr
SerializeAttributeSet(
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & attributeSet,
    const JlmToMlirTypeConverter & convertType);

/**
 * Decodes a dictionary created by SerializeAttributeSet.
 *
 * @throws jlm::util::Error if a key is spelled like an attribute jlm does not model, a recognised
 * key carries a value of the wrong shape, or a carried type cannot be converted.
 */
jlm::llvm::AttributeSet
DeserializeAttributeSet(
    ::mlir::DictionaryAttr attributes,
    const MlirToJlmTypeConverter & convertType);

/**
 * Encodes a callable's function attributes and sets them on the operation.
 *
 * @throws jlm::util::Error if the operation declares a field of the same name.
 */
void
SetFunctionAttributes(
    ::mlir::Operation & operation,
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & attributeSet,
    const JlmToMlirTypeConverter & convertType);

/**
 * Reads the function attributes out of an operation's attribute dictionary.
 *
 * @throws jlm::util::Error if an attribute jlm recognises carries a value of the wrong shape.
 */
jlm::llvm::AttributeSet
DeserializeFunctionAttributes(
    ::mlir::Operation & operation,
    const MlirToJlmTypeConverter & convertType);

/**
 * Encodes per-argument attributes as an array of dictionaries, one per attribute set, padded with
 * empty dictionaries to numSlots. An empty list is recorded by absence; a non-empty list is still
 * recorded even when every set is empty.
 *
 * @throws jlm::util::Error if more sets are handed in than numSlots.
 */
::mlir::ArrayAttr
SerializeArgumentAttributes(
    ::mlir::OpBuilder & builder,
    const std::vector<jlm::llvm::AttributeSet> & argumentAttributes,
    size_t numSlots,
    const JlmToMlirTypeConverter & convertType);

/**
 * Reads an array created by SerializeArgumentAttributes back into attribute sets, one per
 * dictionary.
 */
std::vector<jlm::llvm::AttributeSet>
DeserializeArgumentAttributes(
    ::mlir::ArrayAttr attributes,
    const MlirToJlmTypeConverter & convertType);

/**
 * Encodes the attributes of a callable's return value onto its result array: LLVM keeps them as a
 * single set, so the set rides on the first result and the remaining slots stay empty.
 *
 * @throws jlm::util::Error if a non-empty set is handed in for a callable without results.
 */
::mlir::ArrayAttr
SerializeResultAttributes(
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & returnAttributes,
    size_t numResults,
    const JlmToMlirTypeConverter & convertType);

/**
 * Reads the return attributes out of a result array, from the first dictionary.
 *
 * @throws jlm::util::Error if an entry is not a dictionary or a later entry is not empty.
 */
jlm::llvm::AttributeSet
DeserializeReturnAttributes(
    ::mlir::ArrayAttr attributes,
    const MlirToJlmTypeConverter & convertType);

/**
 * Encodes a calling convention as LLVM spells it ("fast", "cold", "tail"). The default convention,
 * C, is recorded by absence and returns a null attribute.
 *
 * @throws jlm::util::Error if the convention is not one jlm models.
 */
::mlir::StringAttr
SerializeCallingConventionString(
    ::mlir::OpBuilder & builder,
    jlm::llvm::CallingConvention callingConvention);

/**
 * Decodes a calling convention spelled as LLVM spells it ("c", "fast", "cold", "tail"). Absence
 * means the module recorded nothing, which is the default convention.
 *
 * @throws jlm::util::Error if the word is not one jlm models.
 */
jlm::llvm::CallingConvention
DeserializeCallingConventionString(::mlir::StringAttr callingConvention);

}

#endif // JLM_MLIR_MLIRATTRIBUTES_HPP
