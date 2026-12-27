/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_MLIR_MLIRATTRIBUTES_HPP
#define JLM_MLIR_MLIRATTRIBUTES_HPP

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/CallingConvention.hpp>
#include <jlm/rvsdg/type.hpp>

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Operation.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <utility>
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
 * attributes keyed by their LLVM spelling under the "llvm." prefix. String
 * attributes keep their unprefixed names.
 *
 * The "llvm." prefix is reserved for modeled LLVM attribute kinds, and unprefixed values must be
 * strings; both are part of the decoded schema rather than foreign annotations to skip.
 *
 * @throws jlm::util::Error if a kind cannot be spelled, a string attribute's name collides with the
 * LLVM prefix, a duplicate key is produced, or a carried type cannot be converted.
 */
::mlir::DictionaryAttr
SerializeAttributeSet(
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & attributeSet,
    const JlmToMlirTypeConverter & convertType);

/**
 * Decodes a dictionary created by SerializeAttributeSet.
 *
 * @throws jlm::util::Error if a key is spelled like an attribute jlm does not model, an unprefixed
 * key does not carry a string, a recognised key carries a value of the wrong shape, or a carried
 * type cannot be converted.
 */
jlm::llvm::AttributeSet
DeserializeAttributeSet(
    ::mlir::DictionaryAttr attributes,
    const MlirToJlmTypeConverter & convertType);

/**
 * Encodes a callable's function attributes as discardable attributes on the operation.
 *
 * @param operation the operation to annotate
 * @param builder builder used to create the encoded attributes
 * @param attributeSet the function attributes to encode
 * @param convertType converts types carried by type attributes to MLIR types
 * @param reservedNames additional attribute names the function attributes must not use; used when
 * the operation has no declared fields for generated control attributes.
 * @throws jlm::util::Error if the operation declares or reserves a field of the same name.
 */
void
SetFunctionAttributes(
    ::mlir::Operation & operation,
    ::mlir::OpBuilder & builder,
    const jlm::llvm::AttributeSet & attributeSet,
    const JlmToMlirTypeConverter & convertType,
    ::llvm::ArrayRef<::llvm::StringRef> reservedNames = {});

/**
 * Reads the function attributes out of an operation's discardable attribute dictionary.
 *
 * @param operation the operation to read
 * @param convertType converts types carried by type attributes from MLIR types
 * @param ignoredNames exact keys to skip; used for control attributes stored alongside a callable's
 * function attributes.
 * @throws jlm::util::Error if an attribute jlm recognises carries a value of the wrong shape.
 */
jlm::llvm::AttributeSet
DeserializeFunctionAttributes(
    ::mlir::Operation & operation,
    const MlirToJlmTypeConverter & convertType,
    ::llvm::ArrayRef<::llvm::StringRef> ignoredNames = {});

/**
 * Encodes per-argument attributes as an array of dictionaries, one per attribute set, padded with
 * empty dictionaries to numSlots. An empty list is recorded by absence; a non-empty list is still
 * recorded even when every set is empty.
 *
 * The index space is caller-defined: lambda argument attributes index every region argument (with
 * empty sets for state edges and context values), while call argument attributes follow LLVM
 * parameters, including expanded variadic arguments, rather than JLM operands.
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
 * Encodes the calling convention and attribute list of an imported function on an operation that
 * has no declared callable fields (rvsdg.omegaArgument). The values are stored as discardable
 * attributes named "cconv", "arg_attrs", and "res_attrs", with the function attributes alongside
 * them.
 *
 * @param operation the operation to annotate
 * @param builder builder used to create the encoded attributes
 * @param callingConvention the import's calling convention
 * @param attributeList the import's function, parameter, and return attributes
 * @param numResults number of results in the imported function type
 * @param convertType converts types carried by type attributes to MLIR types
 * @throws jlm::util::Error if a function attribute uses one of the reserved names, collides with a
 * declared field of the operation, or cannot be encoded.
 */
void
SetImportAttributes(
    ::mlir::Operation & operation,
    ::mlir::OpBuilder & builder,
    jlm::llvm::CallingConvention callingConvention,
    const jlm::llvm::AttributeList & attributeList,
    size_t numResults,
    const JlmToMlirTypeConverter & convertType);

/**
 * Reads the calling convention and attribute list written by SetImportAttributes.
 *
 * @param operation the operation to read
 * @param numParameters number of fixed parameters the import can carry attributes for
 * @param numResults number of results in the imported function type
 * @param convertType converts types carried by type attributes from MLIR types
 * @return the decoded calling convention and attribute list
 * @throws jlm::util::Error if the stored attributes have the wrong shape or count.
 */
std::pair<jlm::llvm::CallingConvention, jlm::llvm::AttributeList>
DeserializeImportAttributes(
    ::mlir::Operation & operation,
    size_t numParameters,
    size_t numResults,
    const MlirToJlmTypeConverter & convertType);

/**
 * Encodes a calling convention as a validated string in LLVM's standard spelling ("ccc", "fastcc",
 * "coldcc", "tailcc"). The RVSDG dialect deliberately keeps `cconv` as a plain string to avoid a
 * dependency on the LLVM dialect; an explicit rvsdg-to-llvm conversion can map it to
 * LLVM::CConvAttr. The default convention, C, is recorded by absence and returns a null attribute.
 *
 * @throws jlm::util::Error if the convention is not one jlm models.
 */
::mlir::StringAttr
SerializeCallingConventionString(
    ::mlir::OpBuilder & builder,
    jlm::llvm::CallingConvention callingConvention);

/**
 * Decodes a validated LLVM calling convention spelling ("ccc", "fastcc", "coldcc", "tailcc").
 * Absence means the module recorded nothing, which is the default convention.
 *
 * @throws jlm::util::Error if the word is not one jlm models.
 */
jlm::llvm::CallingConvention
DeserializeCallingConventionString(::mlir::StringAttr callingConvention);

}

#endif // JLM_MLIR_MLIRATTRIBUTES_HPP
