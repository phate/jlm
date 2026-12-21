/*
 * Copyright 2014 2015 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/frontend/LlvmModuleConversion.hpp>
#include <jlm/llvm/ir/CallingConvention.hpp>
#include <jlm/llvm/ir/operators/AggregateOperations.hpp>
#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/ArithmeticWithOverflowIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/BitManipulationIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/FloatingPointMinMaxIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/FloatingPointTestIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/GeneralIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/IOBarrier.hpp>
#include <jlm/llvm/ir/operators/Load.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/operators/SpecializedArithmeticIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/StdLibIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/Store.hpp>
#include <jlm/llvm/ir/TypeConverter.hpp>

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>

#include <optional>

namespace jlm::llvm
{

using BasicBlockMap = util::BijectiveMap<const ::llvm::BasicBlock *, BasicBlock *>;

class Context final
{
public:
  explicit Context(InterProceduralGraphModule & im)
      : module_(im),
        node_(nullptr),
        iostate_(nullptr),
        memory_state_(nullptr)
  {}

  const llvm::Variable *
  result() const noexcept
  {
    return result_;
  }

  inline void
  set_result(const llvm::Variable * result)
  {
    result_ = result;
  }

  llvm::Variable *
  iostate() const noexcept
  {
    return iostate_;
  }

  void
  set_iostate(llvm::Variable * state)
  {
    iostate_ = state;
  }

  inline llvm::Variable *
  memory_state() const noexcept
  {
    return memory_state_;
  }

  inline void
  set_memory_state(llvm::Variable * state)
  {
    memory_state_ = state;
  }

  inline bool
  has(const ::llvm::BasicBlock * bb) const noexcept
  {
    return bbmap_.HasKey(bb);
  }

  inline bool
  has(BasicBlock * bb) const noexcept
  {
    return bbmap_.HasValue(bb);
  }

  inline BasicBlock *
  get(const ::llvm::BasicBlock * bb) const noexcept
  {
    return bbmap_.LookupKey(bb);
  }

  inline const ::llvm::BasicBlock *
  get(BasicBlock * bb) const noexcept
  {
    return bbmap_.LookupValue(bb);
  }

  inline void
  set_basic_block_map(BasicBlockMap bbmap)
  {
    bbmap_ = std::move(bbmap);
  }

  inline bool
  has_value(const ::llvm::Value * value) const noexcept
  {
    return vmap_.find(value) != vmap_.end();
  }

  inline const llvm::Variable *
  lookup_value(const ::llvm::Value * value) const noexcept
  {
    JLM_ASSERT(has_value(value));
    return vmap_.find(value)->second;
  }

  inline void
  insert_value(const ::llvm::Value * value, const llvm::Variable * variable)
  {
    JLM_ASSERT(!has_value(value));
    vmap_[value] = variable;
  }

  [[nodiscard]] InterProceduralGraphModule &
  module() const noexcept
  {
    return module_;
  }

  inline void
  set_node(InterProceduralGraphNode * node) noexcept
  {
    node_ = node;
  }

  inline InterProceduralGraphNode *
  node() const noexcept
  {
    return node_;
  }

  TypeConverter &
  GetTypeConverter() noexcept
  {
    return TypeConverter_;
  }

private:
  InterProceduralGraphModule & module_;
  BasicBlockMap bbmap_;
  InterProceduralGraphNode * node_;
  const llvm::Variable * result_{};
  llvm::Variable * iostate_;
  llvm::Variable * memory_state_;
  std::unordered_map<const ::llvm::Value *, const llvm::Variable *> vmap_;
  TypeConverter TypeConverter_;
};

static const Variable *
ConvertConstant(
    ::llvm::Constant *,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> &,
    Context &);

static const Variable *
convertInstruction(
    ::llvm::Instruction * instruction,
    std::vector<std::unique_ptr<ThreeAddressCode>> & threeAddressCodes,
    Context & context);

static const Variable *
convertTypeRepresentation(
    const Variable & value,
    const std::shared_ptr<const rvsdg::Type> & expectedType,
    tacsvector_t & tacs)
{
  if (*value.Type() == *expectedType)
    return &value;

  BitToIntegerTypeOperation bitToInteger(value.Type());
  if (*bitToInteger.result(0) == *expectedType)
  {
    tacs.push_back(BitToIntegerTypeOperation::createTac(&value));
    return tacs.back()->result(0);
  }

  IntegerToBitTypeOperation integerToBit(value.Type());
  if (*integerToBit.result(0) == *expectedType)
  {
    tacs.push_back(IntegerToBitTypeOperation::createTac(&value));
    return tacs.back()->result(0);
  }

  throw std::logic_error("LLVM value does not match its converted JLM type.");
}

// Converts a value into a variable either representing the llvm
// value or representing a function object.
// The distinction stems from the fact that llvm treats functions simply
// as pointers to the function code while we distinguish between the two.
// This function can return either and caller needs to check / adapt.
const Variable *
ConvertValueOrFunction(::llvm::Value * v, tacsvector_t & tacs, Context & ctx)
{
  auto node = ctx.node();
  if (node && ctx.has_value(v))
  {
    if (auto callee = dynamic_cast<const FunctionVariable *>(ctx.lookup_value(v)))
      node->add_dependency(callee->function());

    if (auto data = dynamic_cast<const GlobalValue *>(ctx.lookup_value(v)))
      node->add_dependency(data->node());
  }

  if (ctx.has_value(v))
    return ctx.lookup_value(v);

  if (auto c = ::llvm::dyn_cast<::llvm::Constant>(v))
    return ConvertConstant(c, tacs, ctx);

  JLM_UNREACHABLE("This should not have happened!");
}

// Converts a value into a variable representing the llvm value.
const Variable *
ConvertValue(::llvm::Value * v, tacsvector_t & tacs, Context & ctx)
{
  const Variable * var = ConvertValueOrFunction(v, tacs, ctx);
  if (std::dynamic_pointer_cast<const rvsdg::FunctionType>(var->Type()))
  {
    std::unique_ptr<ThreeAddressCode> ptr_cast = FunctionToPointerOperation::createTac(var);
    var = ptr_cast->result(0);
    tacs.push_back(std::move(ptr_cast));
  }

  if (!v->getType()->isFunctionTy())
  {
    const auto expectedType = ctx.GetTypeConverter().ConvertLlvmType(*v->getType());
    var = convertTypeRepresentation(*var, expectedType, tacs);
  }

  return var;
}

static IntegerValueRepresentation
convert_apint(const ::llvm::APInt & value)
{
  auto str = toString(value, 2, false);
  std::reverse(str.begin(), str.end());

  IntegerValueRepresentation vr(str.c_str());
  if (value.isNegative())
    vr = vr.sext(value.getBitWidth() - str.size());
  else
    vr = vr.zext(value.getBitWidth() - str.size());

  return vr;
}

static EnumAttribute
ConvertEnumAttribute(const ::llvm::Attribute & attribute)
{
  JLM_ASSERT(attribute.isEnumAttribute());
  auto kind = convertAttributeKindFromLlvm(attribute.getKindAsEnum());
  return EnumAttribute(kind);
}

static IntAttribute
ConvertIntAttribute(const ::llvm::Attribute & attribute)
{
  JLM_ASSERT(attribute.isIntAttribute());
  auto kind = convertAttributeKindFromLlvm(attribute.getKindAsEnum());
  return { kind, attribute.getValueAsInt() };
}

static TypeAttribute
ConvertTypeAttribute(const ::llvm::Attribute & attribute, TypeConverter & typeConverter)
{
  JLM_ASSERT(attribute.isTypeAttribute());

  if (attribute.getKindAsEnum() == ::llvm::Attribute::AttrKind::ByVal)
  {
    auto type = typeConverter.ConvertLlvmType(*attribute.getValueAsType());
    return { Attribute::kind::ByVal, std::move(type) };
  }

  if (attribute.getKindAsEnum() == ::llvm::Attribute::AttrKind::StructRet)
  {
    auto type = typeConverter.ConvertLlvmType(*attribute.getValueAsType());
    return { Attribute::kind::StructRet, std::move(type) };
  }

  JLM_UNREACHABLE("Unhandled attribute");
}

static StringAttribute
ConvertStringAttribute(const ::llvm::Attribute & attribute)
{
  JLM_ASSERT(attribute.isStringAttribute());
  return { attribute.getKindAsString().str(), attribute.getValueAsString().str() };
}

static AttributeSet
convert_attributes(const ::llvm::AttributeSet & as, TypeConverter & typeConverter)
{
  AttributeSet attributeSet;
  for (auto & attribute : as)
  {
    if (attribute.isEnumAttribute())
    {
      attributeSet.InsertEnumAttribute(ConvertEnumAttribute(attribute));
    }
    else if (attribute.isIntAttribute())
    {
      attributeSet.InsertIntAttribute(ConvertIntAttribute(attribute));
    }
    else if (attribute.isTypeAttribute())
    {
      attributeSet.InsertTypeAttribute(ConvertTypeAttribute(attribute, typeConverter));
    }
    else if (attribute.isStringAttribute())
    {
      attributeSet.InsertStringAttribute(ConvertStringAttribute(attribute));
    }
    else
    {
      JLM_UNREACHABLE("Unhandled attribute");
    }
  }

  return attributeSet;
}

AttributeList
convertAttributeList(
    const ::llvm::AttributeList & attributeList,
    const size_t numParameters,
    TypeConverter & typeConverter)
{
  auto returnAttributes = convert_attributes(attributeList.getRetAttrs(), typeConverter);
  auto functionAttributes = convert_attributes(attributeList.getFnAttrs(), typeConverter);

  std::vector<AttributeSet> parameterAttributes;
  for (size_t n = 0; n < numParameters; n++)
  {
    parameterAttributes.emplace_back(
        convert_attributes(attributeList.getParamAttrs(n), typeConverter));
  }

  return AttributeList(
      std::move(functionAttributes),
      std::move(returnAttributes),
      std::move(parameterAttributes));
}

static const Variable *
convert_int_constant(
    ::llvm::Constant * c,
    std::vector<std::unique_ptr<ThreeAddressCode>> & tacs,
    Context &)
{
  JLM_ASSERT(c->getValueID() == ::llvm::Value::ConstantIntVal);
  const auto constant = ::llvm::cast<const ::llvm::ConstantInt>(c);

  const auto v = convert_apint(constant->getValue());
  tacs.push_back(IntegerConstantOperation::createTac(std::move(v)));

  return tacs.back()->result(0);
}

static inline const Variable *
convert_undefvalue(
    ::llvm::Constant * c,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(c->getValueID() == ::llvm::Value::UndefValueVal);

  auto t = ctx.GetTypeConverter().ConvertLlvmType(*c->getType());
  tacs.push_back(UndefValueOperation::createTac(t));

  return tacs.back()->result(0);
}

static const Variable *
convert_constantExpr(
    ::llvm::Constant * constant,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(constant->getValueID() == ::llvm::Value::ConstantExprVal);
  auto c = ::llvm::cast<::llvm::ConstantExpr>(constant);

  /*
    FIXME: ConvertInstruction currently assumes that a instruction's result variable
           is already added to the context. This is not the case for constants and we
           therefore need to do some poilerplate checking in ConvertInstruction to
           see whether a variable was already declared or we need to create a new
           variable.
  */

  /* FIXME: getAsInstruction is none const, forcing all llvm parameters to be none const */
  ::llvm::unique_value instruction{ c->getAsInstruction() };
  auto * llvmInstruction = ::llvm::cast<::llvm::Instruction>(instruction.get());
  auto v = convertInstruction(llvmInstruction, tacs, ctx);
  llvmInstruction->dropAllReferences();

  const auto expectedType = ctx.GetTypeConverter().ConvertLlvmType(*constant->getType());
  return convertTypeRepresentation(*v, expectedType, tacs);
}

static const Variable *
convert_constantFP(
    ::llvm::Constant * constant,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(constant->getValueID() == ::llvm::Value::ConstantFPVal);
  auto c = ::llvm::cast<::llvm::ConstantFP>(constant);

  auto type = ctx.GetTypeConverter().ConvertLlvmType(*c->getType());
  tacs.push_back(ConstantFP::createTac(c->getValueAPF(), type));

  return tacs.back()->result(0);
}

static const Variable *
convert_globalVariable(
    ::llvm::Constant * c,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(c->getValueID() == ::llvm::Value::GlobalVariableVal);
  return ConvertValue(c, tacs, ctx);
}

static const Variable *
convert_constantPointerNull(
    ::llvm::Constant * constant,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(::llvm::dyn_cast<const ::llvm::ConstantPointerNull>(constant));
  auto & c = *::llvm::cast<const ::llvm::ConstantPointerNull>(constant);

  auto t = ctx.GetTypeConverter().ConvertPointerType(*c.getType());
  tacs.push_back(ConstantPointerNullOperation::createTac());

  return tacs.back()->result(0);
}

static const Variable *
convert_blockAddress(
    ::llvm::Constant * constant,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> &,
    Context &)
{
  JLM_ASSERT(constant->getValueID() == ::llvm::Value::BlockAddressVal);

  JLM_UNREACHABLE("Blockaddress constants are not supported.");
}

static const Variable *
convert_constantAggregateZero(
    ::llvm::Constant * c,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(c->getValueID() == ::llvm::Value::ConstantAggregateZeroVal);

  auto type = ctx.GetTypeConverter().ConvertLlvmType(*c->getType());
  tacs.push_back(ConstantAggregateZeroOperation::createTac(type));

  return tacs.back()->result(0);
}

static const Variable *
convert_constantArray(
    ::llvm::Constant * c,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(c->getValueID() == ::llvm::Value::ConstantArrayVal);

  std::vector<const Variable *> elements;
  for (size_t n = 0; n < c->getNumOperands(); n++)
  {
    auto operand = c->getOperand(n);
    JLM_ASSERT(::llvm::dyn_cast<const ::llvm::Constant>(operand));
    auto constant = ::llvm::cast<::llvm::Constant>(operand);
    elements.push_back(ConvertConstant(constant, tacs, ctx));
  }

  tacs.push_back(ConstantArrayOperation::createTac(elements));

  return tacs.back()->result(0);
}

static const Variable *
convert_constantDataArray(
    ::llvm::Constant * constant,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(constant->getValueID() == ::llvm::Value::ConstantDataArrayVal);
  const auto & c = *::llvm::cast<const ::llvm::ConstantDataArray>(constant);

  const auto rawData = c.getRawDataValues();
  auto elementType = ctx.GetTypeConverter().ConvertLlvmType(*c.getElementType());
  tacs.push_back(ConstantDataArrayOperation::createTac(
      std::move(elementType),
      c.getNumElements(),
      std::vector(rawData.bytes_begin(), rawData.bytes_end())));

  const auto resultType = ctx.GetTypeConverter().ConvertLlvmType(*c.getType());
  if (*tacs.back()->result(0)->Type() != *resultType)
    return convertTypeRepresentation(*tacs.back()->result(0), resultType, tacs);

  return tacs.back()->result(0);
}

static const Variable *
convert_constantDataVector(
    ::llvm::Constant * constant,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(constant->getValueID() == ::llvm::Value::ConstantDataVectorVal);
  auto c = ::llvm::cast<const ::llvm::ConstantDataVector>(constant);

  std::vector<const Variable *> elements;
  for (size_t n = 0; n < c->getNumElements(); n++)
    elements.push_back(ConvertConstant(c->getElementAsConstant(n), tacs, ctx));

  tacs.push_back(ConstantDataVectorOperation::createTac(elements));

  return tacs.back()->result(0);
}

static const Variable *
ConvertConstantStruct(
    ::llvm::Constant * c,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(c->getValueID() == ::llvm::Value::ConstantStructVal);

  std::vector<const Variable *> elements;
  for (size_t n = 0; n < c->getNumOperands(); n++)
    elements.push_back(ConvertConstant(c->getAggregateElement(n), tacs, ctx));

  auto type = ctx.GetTypeConverter().ConvertLlvmType(*c->getType());
  tacs.push_back(ConstantStructOperation::createTac(elements, type));

  return tacs.back()->result(0);
}

static const Variable *
convert_constantVector(
    ::llvm::Constant * c,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  JLM_ASSERT(c->getValueID() == ::llvm::Value::ConstantVectorVal);

  std::vector<const Variable *> elements;
  for (size_t n = 0; n < c->getNumOperands(); n++)
    elements.push_back(ConvertConstant(c->getAggregateElement(n), tacs, ctx));

  auto type = ctx.GetTypeConverter().ConvertLlvmType(*c->getType());
  tacs.push_back(ConstantVectorOperation::createTac(elements, type));

  return tacs.back()->result(0);
}

static inline const Variable *
convert_globalAlias(
    ::llvm::Constant * constant,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> &,
    Context &)
{
  JLM_ASSERT(constant->getValueID() == ::llvm::Value::GlobalAliasVal);

  JLM_UNREACHABLE("GlobalAlias constants are not supported.");
}

static inline const Variable *
convert_function(::llvm::Constant * c, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(c->getValueID() == ::llvm::Value::FunctionVal);
  return ConvertValue(c, tacs, ctx);
}

static const Variable *
ConvertConstant(
    ::llvm::PoisonValue * poisonValue,
    tacsvector_t & threeAddressCodeVector,
    Context & context)
{
  auto type = context.GetTypeConverter().ConvertLlvmType(*poisonValue->getType());
  threeAddressCodeVector.push_back(PoisonValueOperation::createTac(type));

  return threeAddressCodeVector.back()->result(0);
}

template<class T>
static const Variable *
ConvertConstant(
    ::llvm::Constant * constant,
    tacsvector_t & threeAddressCodeVector,
    Context & context)
{
  JLM_ASSERT(::llvm::dyn_cast<T>(constant));
  return ConvertConstant(::llvm::cast<T>(constant), threeAddressCodeVector, context);
}

static const Variable *
ConvertConstant(
    ::llvm::Constant * c,
    std::vector<std::unique_ptr<llvm::ThreeAddressCode>> & tacs,
    Context & ctx)
{
  static std::unordered_map<
      unsigned,
      const Variable * (*)(::llvm::Constant *,
                           std::vector<std::unique_ptr<llvm::ThreeAddressCode>> &,
                           Context & ctx)>
      constantMap({ { ::llvm::Value::BlockAddressVal, convert_blockAddress },
                    { ::llvm::Value::ConstantAggregateZeroVal, convert_constantAggregateZero },
                    { ::llvm::Value::ConstantArrayVal, convert_constantArray },
                    { ::llvm::Value::ConstantDataArrayVal, convert_constantDataArray },
                    { ::llvm::Value::ConstantDataVectorVal, convert_constantDataVector },
                    { ::llvm::Value::ConstantExprVal, convert_constantExpr },
                    { ::llvm::Value::ConstantFPVal, convert_constantFP },
                    { ::llvm::Value::ConstantIntVal, convert_int_constant },
                    { ::llvm::Value::ConstantPointerNullVal, convert_constantPointerNull },
                    { ::llvm::Value::ConstantStructVal, ConvertConstantStruct },
                    { ::llvm::Value::ConstantVectorVal, convert_constantVector },
                    { ::llvm::Value::FunctionVal, convert_function },
                    { ::llvm::Value::GlobalAliasVal, convert_globalAlias },
                    { ::llvm::Value::GlobalVariableVal, convert_globalVariable },
                    { ::llvm::Value::PoisonValueVal, ConvertConstant<::llvm::PoisonValue> },
                    { ::llvm::Value::UndefValueVal, convert_undefvalue } });

  if (constantMap.find(c->getValueID()) != constantMap.end())
    return constantMap[c->getValueID()](c, tacs, ctx);

  JLM_UNREACHABLE("Unsupported LLVM Constant.");
}

static std::vector<std::unique_ptr<llvm::ThreeAddressCode>>
ConvertConstant(::llvm::Constant * c, Context & ctx)
{
  std::vector<std::unique_ptr<llvm::ThreeAddressCode>> tacs;
  ConvertConstant(c, tacs, ctx);
  return tacs;
}

static inline const Variable *
convert_return_instruction(::llvm::Instruction * instruction, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(instruction->getOpcode() == ::llvm::Instruction::Ret);
  auto i = ::llvm::cast<::llvm::ReturnInst>(instruction);

  auto bb = ctx.get(i->getParent());
  bb->add_outedge(bb->cfg().exit());
  if (!i->getReturnValue())
    return {};

  auto value = ConvertValue(i->getReturnValue(), tacs, ctx);
  tacs.push_back(AssignmentOperation::createTac(value, ctx.result()));

  return ctx.result();
}

static const Variable *
ConvertBranchInstruction(::llvm::Instruction * instruction, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(instruction->getOpcode() == ::llvm::Instruction::Br);
  auto i = ::llvm::cast<::llvm::BranchInst>(instruction);
  auto bb = ctx.get(i->getParent());

  JLM_ASSERT(bb->NumOutEdges() == 0);

  if (i->isUnconditional())
  {
    bb->add_outedge(ctx.get(i->getSuccessor(0)));
    return nullptr;
  }

  bb->add_outedge(ctx.get(i->getSuccessor(1))); // False out-edge
  bb->add_outedge(ctx.get(i->getSuccessor(0))); // True out-edge

  auto c = ConvertValue(i->getCondition(), tacs, ctx);
  auto nbits = i->getCondition()->getType()->getIntegerBitWidth();
  tacs.push_back(BitToIntegerTypeOperation::createTac(c));
  auto integerCondition = tacs.back()->result(0);
  tacs.push_back(MatchOperation::createTac(
      integerCondition,
      IntegerType::create(nbits),
      std::unordered_map<uint64_t, uint64_t>{ { 1, 1 } },
      0,
      2));
  tacs.push_back(BranchOperation::createTac(2, tacs.back()->result(0)));

  return nullptr;
}

static const Variable *
convertSwitchInstruction(::llvm::SwitchInst * switchInstruction, tacsvector_t & tacs, Context & ctx)
{
  auto jlmSwitchBasicBlock = ctx.get(switchInstruction->getParent());

  JLM_ASSERT(jlmSwitchBasicBlock->NumOutEdges() == 0);
  std::unordered_map<uint64_t, uint64_t> matchMapping;
  std::unordered_map<::llvm::BasicBlock *, ControlFlowGraphEdge *> outEdgeMapping;
  for (auto caseIt = switchInstruction->case_begin(); caseIt != switchInstruction->case_end();
       ++caseIt)
  {
    JLM_ASSERT(caseIt != switchInstruction->case_default());
    auto llvmCaseBasicBlock = caseIt->getCaseSuccessor();

    if (auto outEdgeIt = outEdgeMapping.find(llvmCaseBasicBlock); outEdgeIt != outEdgeMapping.end())
    {
      // We have seen this LLVM basic block already and created an outgoing edge for it. Reuse that
      // edge.
      matchMapping[caseIt->getCaseValue()->getZExtValue()] = outEdgeIt->second->index();
    }
    else
    {
      auto jlmCaseBasicBlock = ctx.get(llvmCaseBasicBlock);
      auto edge = jlmSwitchBasicBlock->add_outedge(jlmCaseBasicBlock);
      outEdgeMapping[llvmCaseBasicBlock] = edge;
      matchMapping[caseIt->getCaseValue()->getZExtValue()] = edge->index();
    }
  }

  auto jlmDefaultBasicBlock = ctx.get(switchInstruction->case_default()->getCaseSuccessor());
  auto defaultEdge = jlmSwitchBasicBlock->add_outedge(jlmDefaultBasicBlock);

  auto c = ConvertValue(switchInstruction->getCondition(), tacs, ctx);
  auto numBits = switchInstruction->getCondition()->getType()->getIntegerBitWidth();
  tacs.push_back(BitToIntegerTypeOperation::createTac(c));
  auto integerCondition = tacs.back()->result(0);
  tacs.push_back(MatchOperation::createTac(
      integerCondition,
      IntegerType::create(numBits),
      matchMapping,
      defaultEdge->index(),
      jlmSwitchBasicBlock->NumOutEdges()));
  tacs.push_back(
      BranchOperation::createTac(jlmSwitchBasicBlock->NumOutEdges(), tacs.back()->result(0)));

  return nullptr;
}

static inline const Variable *
convert_unreachable_instruction(::llvm::Instruction * i, tacsvector_t &, Context & ctx)
{
  JLM_ASSERT(i->getOpcode() == ::llvm::Instruction::Unreachable);
  auto bb = ctx.get(i->getParent());
  bb->add_outedge(bb->cfg().exit());
  return nullptr;
}

static std::unique_ptr<rvsdg::BinaryOperation>
ConvertIntegerIcmpPredicate(const ::llvm::CmpInst::Predicate predicate, const std::size_t numBits)
{
  switch (predicate)
  {
  case ::llvm::CmpInst::ICMP_SLT:
    return std::make_unique<IntegerSltOperation>(numBits);
  case ::llvm::CmpInst::ICMP_ULT:
    return std::make_unique<IntegerUltOperation>(numBits);
  case ::llvm::CmpInst::ICMP_SLE:
    return std::make_unique<IntegerSleOperation>(numBits);
  case ::llvm::CmpInst::ICMP_ULE:
    return std::make_unique<IntegerUleOperation>(numBits);
  case ::llvm::CmpInst::ICMP_EQ:
    return std::make_unique<IntegerEqOperation>(numBits);
  case ::llvm::CmpInst::ICMP_NE:
    return std::make_unique<IntegerNeOperation>(numBits);
  case ::llvm::CmpInst::ICMP_SGE:
    return std::make_unique<IntegerSgeOperation>(numBits);
  case ::llvm::CmpInst::ICMP_UGE:
    return std::make_unique<IntegerUgeOperation>(numBits);
  case ::llvm::CmpInst::ICMP_SGT:
    return std::make_unique<IntegerSgtOperation>(numBits);
  case ::llvm::CmpInst::ICMP_UGT:
    return std::make_unique<IntegerUgtOperation>(numBits);
  default:
    JLM_UNREACHABLE("ConvertIntegerIcmpPredicate: Unsupported icmp predicate.");
  }
}

static std::unique_ptr<rvsdg::BinaryOperation>
ConvertPointerIcmpPredicate(const ::llvm::CmpInst::Predicate predicate)
{
  const auto pred = convertICmpPredicateToJlm(predicate);
  return std::make_unique<PtrCmpOperation>(PointerType::Create(), pred);
}

static const Variable *
convert(const ::llvm::ICmpInst * instruction, tacsvector_t & tacs, Context & ctx)
{
  const auto predicate = instruction->getPredicate();
  const auto operandType = instruction->getOperand(0)->getType();
  auto op1 = ConvertValue(instruction->getOperand(0), tacs, ctx);
  auto op2 = ConvertValue(instruction->getOperand(1), tacs, ctx);

  std::unique_ptr<rvsdg::BinaryOperation> operation;
  if (operandType->isVectorTy() && operandType->getScalarType()->isIntegerTy())
  {
    operation =
        ConvertIntegerIcmpPredicate(predicate, operandType->getScalarType()->getIntegerBitWidth());
  }
  else if (operandType->isVectorTy() && operandType->getScalarType()->isPointerTy())
  {
    operation = ConvertPointerIcmpPredicate(predicate);
  }
  else if (operandType->isIntegerTy())
  {
    operation = ConvertIntegerIcmpPredicate(predicate, operandType->getIntegerBitWidth());
  }
  else if (operandType->isPointerTy())
  {
    operation = ConvertPointerIcmpPredicate(predicate);
  }
  else
  {
    JLM_UNREACHABLE("convert: Unhandled icmp type.");
  }

  if (operandType->isVectorTy())
  {
    if (operandType->getScalarType()->isIntegerTy() || operandType->getScalarType()->isPointerTy())
    {
      if (operandType->getScalarType()->isIntegerTy())
      {
        tacs.push_back(BitToIntegerTypeOperation::createTac(op1));
        op1 = tacs.back()->result(0);
        tacs.push_back(BitToIntegerTypeOperation::createTac(op2));
        op2 = tacs.back()->result(0);
      }
      const auto integerVectorType = std::dynamic_pointer_cast<const VectorType>(op1->Type());
      const auto comparisonResultType =
          std::dynamic_pointer_cast<const IntegerType>(operation->result(0));
      std::shared_ptr<const VectorType> integerResultVectorType;
      if (dynamic_cast<const FixedVectorType *>(integerVectorType.get()))
        integerResultVectorType =
            FixedVectorType::Create(comparisonResultType, integerVectorType->size());
      else
        integerResultVectorType =
            ScalableVectorType::Create(comparisonResultType, integerVectorType->size());
      tacs.push_back(
          VectorBinaryOperation::createTac(*operation, op1, op2, integerResultVectorType));
      tacs.push_back(IntegerToBitTypeOperation::createTac(tacs.back()->result(0)));
    }
  }
  else
  {
    if (operandType->isIntegerTy())
    {
      const auto numBits = operandType->getIntegerBitWidth();
      const auto integerType = IntegerType::create(numBits);
      tacs.push_back(BitToIntegerTypeOperation::createTac(op1));
      op1 = tacs.back()->result(0);
      tacs.push_back(BitToIntegerTypeOperation::createTac(op2));
      op2 = tacs.back()->result(0);
      tacs.push_back(ThreeAddressCode::create(std::move(operation), { op1, op2 }));
      tacs.push_back(IntegerToBitTypeOperation::createTac(tacs.back()->result(0)));
    }
    else
    {
      tacs.push_back(ThreeAddressCode::create(std::move(operation), { op1, op2 }));
      tacs.push_back(IntegerToBitTypeOperation::createTac(tacs.back()->result(0)));
    }
  }

  return tacs.back()->result(0);
}

static const Variable *
convert_fcmp_instruction(::llvm::Instruction * instruction, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(instruction->getOpcode() == ::llvm::Instruction::FCmp);
  auto & typeConverter = ctx.GetTypeConverter();
  auto i = ::llvm::cast<const ::llvm::FCmpInst>(instruction);
  auto t = i->getOperand(0)->getType();

  static std::unordered_map<::llvm::CmpInst::Predicate, llvm::fpcmp> map(
      { { ::llvm::CmpInst::FCMP_TRUE, fpcmp::TRUE },
        { ::llvm::CmpInst::FCMP_FALSE, fpcmp::FALSE },
        { ::llvm::CmpInst::FCMP_OEQ, fpcmp::oeq },
        { ::llvm::CmpInst::FCMP_OGT, fpcmp::ogt },
        { ::llvm::CmpInst::FCMP_OGE, fpcmp::oge },
        { ::llvm::CmpInst::FCMP_OLT, fpcmp::olt },
        { ::llvm::CmpInst::FCMP_OLE, fpcmp::ole },
        { ::llvm::CmpInst::FCMP_ONE, fpcmp::one },
        { ::llvm::CmpInst::FCMP_ORD, fpcmp::ord },
        { ::llvm::CmpInst::FCMP_UNO, fpcmp::uno },
        { ::llvm::CmpInst::FCMP_UEQ, fpcmp::ueq },
        { ::llvm::CmpInst::FCMP_UGT, fpcmp::ugt },
        { ::llvm::CmpInst::FCMP_UGE, fpcmp::uge },
        { ::llvm::CmpInst::FCMP_ULT, fpcmp::ult },
        { ::llvm::CmpInst::FCMP_ULE, fpcmp::ule },
        { ::llvm::CmpInst::FCMP_UNE, fpcmp::une } });

  auto type = typeConverter.ConvertLlvmType(*i->getType());

  auto op1 = ConvertValue(i->getOperand(0), tacs, ctx);
  auto op2 = ConvertValue(i->getOperand(1), tacs, ctx);

  JLM_ASSERT(map.find(i->getPredicate()) != map.end());
  auto fptype = t->isVectorTy() ? t->getScalarType() : t;
  auto operation = std::make_unique<FCmpOperation>(
      map[i->getPredicate()],
      typeConverter.ExtractFloatingPointSize(*fptype));

  if (t->isVectorTy())
  {
    auto integerResultType = std::dynamic_pointer_cast<const VectorType>(type);
    JLM_ASSERT(integerResultType != nullptr);
    if (dynamic_cast<const FixedVectorType *>(integerResultType.get()))
      integerResultType =
          FixedVectorType::Create(IntegerType::create(1), integerResultType->size());
    else
      integerResultType =
          ScalableVectorType::Create(IntegerType::create(1), integerResultType->size());
    tacs.push_back(VectorBinaryOperation::createTac(*operation, op1, op2, integerResultType));
    tacs.push_back(IntegerToBitTypeOperation::createTac(tacs.back()->result(0)));
  }
  else
  {
    tacs.push_back(ThreeAddressCode::create(std::move(operation), { op1, op2 }));
    tacs.push_back(IntegerToBitTypeOperation::createTac(tacs.back()->result(0)));
  }

  return tacs.back()->result(0);
}

static const Variable *
AddIOBarrier(tacsvector_t & tacs, const Variable * operand, const Context & ctx)
{
  tacs.push_back(IOBarrierOperation::createTac(operand, ctx.iostate()));
  return tacs.back()->result(0);
}

static const Variable *
addMemoryHoistBarrier(tacsvector_t & tacs, const Variable * address, const Context & ctx)
{
  tacs.push_back(MemoryHoistBarrierOperation::createTac(address, ctx.iostate(), 0));
  return tacs.back()->result(0);
}

static inline const Variable *
convert_load_instruction(::llvm::Instruction * i, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(i->getOpcode() == ::llvm::Instruction::Load);
  auto instruction = static_cast<::llvm::LoadInst *>(i);

  auto alignment = instruction->getAlign().value();
  auto address = ConvertValue(instruction->getPointerOperand(), tacs, ctx);
  auto loadedType = ctx.GetTypeConverter().ConvertLlvmType(*instruction->getType());

  // We currently do not not support atomic load instructions
  JLM_ASSERT(!instruction->isAtomic());

  const ThreeAddressCodeVariable * loadedValue = nullptr;
  const ThreeAddressCodeVariable * memoryState = nullptr;
  const ThreeAddressCodeVariable * ioState = nullptr;
  if (instruction->isVolatile())
  {
    auto loadVolatileTac = LoadVolatileOperation::createTac(
        address,
        ctx.iostate(),
        ctx.memory_state(),
        loadedType,
        alignment);
    tacs.push_back(std::move(loadVolatileTac));

    loadedValue = tacs.back()->result(0);
    ioState = tacs.back()->result(1);
    memoryState = tacs.back()->result(2);
  }
  else
  {
    address = addMemoryHoistBarrier(tacs, address, ctx);
    auto loadTac =
        LoadNonVolatileOperation::createTac(address, ctx.memory_state(), loadedType, alignment);
    tacs.push_back(std::move(loadTac));
    loadedValue = tacs.back()->result(0);
    memoryState = tacs.back()->result(1);
  }

  if (ioState)
  {
    tacs.push_back(AssignmentOperation::createTac(ioState, ctx.iostate()));
  }
  tacs.push_back(AssignmentOperation::createTac(memoryState, ctx.memory_state()));

  return loadedValue;
}

static inline const Variable *
convert_store_instruction(::llvm::Instruction * i, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(i->getOpcode() == ::llvm::Instruction::Store);
  auto instruction = static_cast<::llvm::StoreInst *>(i);

  auto alignment = instruction->getAlign().value();
  auto address = ConvertValue(instruction->getPointerOperand(), tacs, ctx);
  auto value = ConvertValue(instruction->getValueOperand(), tacs, ctx);

  // We currently do not not support atomic store instructions
  JLM_ASSERT(!instruction->isAtomic());

  const ThreeAddressCodeVariable * memoryState = nullptr;
  const ThreeAddressCodeVariable * ioState = nullptr;
  if (instruction->isVolatile())
  {
    auto storeVolatileTac = StoreVolatileOperation::createTac(
        address,
        value,
        ctx.iostate(),
        ctx.memory_state(),
        alignment);
    tacs.push_back(std::move(storeVolatileTac));
    ioState = tacs.back()->result(0);
    memoryState = tacs.back()->result(1);
  }
  else
  {
    address = addMemoryHoistBarrier(tacs, address, ctx);
    auto storeTac =
        StoreNonVolatileOperation::createTac(address, value, ctx.memory_state(), alignment);
    tacs.push_back(std::move(storeTac));
    memoryState = tacs.back()->result(0);
  }

  if (ioState)
  {
    tacs.push_back(AssignmentOperation::createTac(ioState, ctx.iostate()));
  }
  tacs.push_back(AssignmentOperation::createTac(memoryState, ctx.memory_state()));

  return nullptr;
}

static const Variable *
ConvertPhiInstruction(::llvm::Instruction * i, tacsvector_t & tacs, Context & ctx)
{
  // Some of the blocks reaching this phi instruction might not be converted yet,
  // so some of the phi's operands may reference instructions that have not yet been converted.
  // For now, a SsaPhiOperation with no operands is created.
  // Once all basic blocks are converted, all SsaPhiOperations are revisited and given operands.
  auto type = ctx.GetTypeConverter().ConvertLlvmType(*i->getType());
  tacs.push_back(SsaPhiOperation::createTac({}, std::move(type)));
  return tacs.back()->result(0);
}

static const Variable *
convert_getelementptr_instruction(::llvm::Instruction * inst, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(::llvm::dyn_cast<const ::llvm::GetElementPtrInst>(inst));
  auto & typeConverter = ctx.GetTypeConverter();
  auto i = ::llvm::cast<::llvm::GetElementPtrInst>(inst);

  std::vector<const Variable *> indices;
  auto base = ConvertValue(i->getPointerOperand(), tacs, ctx);
  for (auto it = i->idx_begin(); it != i->idx_end(); it++)
  {
    auto index = ConvertValue(*it, tacs, ctx);
    if (is<rvsdg::BitType>(index->Type()) || isVectorOf<rvsdg::BitType>(*index->Type()))
    {
      tacs.push_back(BitToIntegerTypeOperation::createTac(index));
      index = tacs.back()->result(0);
    }
    indices.push_back(index);
  }

  auto pointeeType = typeConverter.ConvertLlvmType(*i->getSourceElementType());

  tacs.push_back(GetElementPtrOperation::createTac(base, indices, pointeeType));

  return tacs.back()->result(0);
}

static const Variable *
convertMallocCall(
    const ::llvm::CallInst & instruction,
    tacsvector_t & threeAddressCodes,
    Context & context)
{
  auto globalMemoryState = context.memory_state();
  const auto globalIOState = context.iostate();

  const auto size = ConvertValue(instruction.getArgOperand(0), threeAddressCodes, context);

  auto mallocSize = size;
  if (!is<IntegerType>(mallocSize->Type()))
  {
    threeAddressCodes.push_back(BitToIntegerTypeOperation::createTac(mallocSize));
    mallocSize = threeAddressCodes.back()->result(0);
  }

  threeAddressCodes.push_back(MallocOperation::createTac(mallocSize, globalIOState));
  const auto mallocAddress = threeAddressCodes.back()->result(0);
  const auto mallocIOState = threeAddressCodes.back()->result(1);
  auto mallocMemoryState = threeAddressCodes.back()->result(2);

  threeAddressCodes.push_back(AssignmentOperation::createTac(mallocIOState, globalIOState));

  threeAddressCodes.push_back(
      MemoryStateMergeOperation::createTac({ mallocMemoryState, globalMemoryState }));
  threeAddressCodes.push_back(
      AssignmentOperation::createTac(threeAddressCodes.back()->result(0), globalMemoryState));

  return mallocAddress;
}

static const Variable *
convertFreeCall(
    const ::llvm::CallInst & instruction,
    tacsvector_t & threeAddressCodes,
    Context & context)
{
  const auto ioState = context.iostate();
  auto memstate = context.memory_state();

  const auto pointer = ConvertValue(instruction.getArgOperand(0), threeAddressCodes, context);

  threeAddressCodes.push_back(FreeOperation::createTac(pointer, ioState, { memstate }));
  const auto & freeThreeAddressCode = *threeAddressCodes.back().get();

  threeAddressCodes.push_back(
      AssignmentOperation::createTac(freeThreeAddressCode.result(1), memstate));
  threeAddressCodes.push_back(
      AssignmentOperation::createTac(freeThreeAddressCode.result(0), ioState));

  return nullptr;
}

/**
 * In LLVM, the memcpy/memset intrinsic is modeled as a call instruction. It expects four arguments,
 * with the fourth argument being a ConstantInt of bit width 1 to encode the volatile flag for the
 * memcpy/memset instruction. This function takes this argument and converts it to a boolean flag.
 *
 * @param value The volatile argument of the memcpy/memset intrinsic.
 * @return Boolean flag indicating whether the memcpy/memset is volatile.
 */
static bool
IsVolatile(const ::llvm::Value & value)
{
  const auto constant = ::llvm::dyn_cast<const ::llvm::ConstantInt>(&value);
  JLM_ASSERT(constant != nullptr && constant->getType()->getIntegerBitWidth() == 1);

  const auto apInt = constant->getValue();
  JLM_ASSERT(apInt.isZero() || apInt.isOne());

  return apInt.isOne();
}

static const Variable *
ConvertToIntegerType(const Variable & value, tacsvector_t & threeAddressCodes)
{
  const auto vectorType = dynamic_cast<const VectorType *>(value.Type().get());
  if (dynamic_cast<const IntegerType *>(value.Type().get())
      || (vectorType && is<IntegerType>(vectorType->Type())))
  {
    return &value;
  }

  threeAddressCodes.push_back(BitToIntegerTypeOperation::createTac(&value));
  return threeAddressCodes.back()->result(0);
}

static const Variable *
ConvertIntegerResultToBitType(const Variable & value, tacsvector_t & threeAddressCodes)
{
  threeAddressCodes.push_back(IntegerToBitTypeOperation::createTac(&value));
  return threeAddressCodes.back()->result(0);
}

static const Variable *
convertMemCpyCall(
    const ::llvm::IntrinsicInst * instruction,
    tacsvector_t & threeAddressCodes,
    Context & context)
{
  JLM_ASSERT(
      instruction->getIntrinsicID() == ::llvm::Intrinsic::memcpy
      || instruction->getIntrinsicID() == ::llvm::Intrinsic::memcpy_inline
      || instruction->getIntrinsicID() == ::llvm::Intrinsic::memcpy_element_unordered_atomic);

  if (instruction->getIntrinsicID() == ::llvm::Intrinsic::memcpy_inline)
    throw std::logic_error("Unhandled memcpy_inline intrinsic.");
  if (instruction->getIntrinsicID() == ::llvm::Intrinsic::memcpy_element_unordered_atomic)
    throw std::logic_error("Unhandled memcpy_element_unordered_atomic intrinsic.");

  const auto ioState = context.iostate();
  auto memoryState = context.memory_state();

  const auto destination = ConvertValue(instruction->getArgOperand(0), threeAddressCodes, context);
  const auto source = ConvertValue(instruction->getArgOperand(1), threeAddressCodes, context);
  const auto length = ConvertToIntegerType(
      *ConvertValue(instruction->getArgOperand(2), threeAddressCodes, context),
      threeAddressCodes);

  if (IsVolatile(*instruction->getArgOperand(3)))
  {
    threeAddressCodes.push_back(MemCpyVolatileOperation::createTac(
        *destination,
        *source,
        *length,
        *ioState,
        { memoryState }));
    const auto & memCpyVolatileTac = *threeAddressCodes.back();
    threeAddressCodes.push_back(
        AssignmentOperation::createTac(memCpyVolatileTac.result(0), ioState));
    threeAddressCodes.push_back(
        AssignmentOperation::createTac(memCpyVolatileTac.result(1), memoryState));
  }
  else
  {
    threeAddressCodes.push_back(
        MemCpyNonVolatileOperation::createTac(destination, source, length, { memoryState }));
    threeAddressCodes.push_back(
        AssignmentOperation::createTac(threeAddressCodes.back()->result(0), memoryState));
  }

  return nullptr;
}

static const Variable *
convertMemSetCall(
    const ::llvm::IntrinsicInst & instruction,
    tacsvector_t & threeAddressCodes,
    Context & context)
{
  JLM_ASSERT(
      instruction.getIntrinsicID() == ::llvm::Intrinsic::memset
      || instruction.getIntrinsicID() == ::llvm::Intrinsic::memset_inline
      || instruction.getIntrinsicID() == ::llvm::Intrinsic::memset_element_unordered_atomic);

  if (instruction.getIntrinsicID() == ::llvm::Intrinsic::memset_inline)
    throw std::logic_error("Unhandled memset_inline intrinsic.");
  if (instruction.getIntrinsicID() == ::llvm::Intrinsic::memset_element_unordered_atomic)
    throw std::logic_error("Unhandled memset_element_unordered_atomic intrinsic.");

  const auto ioState = context.iostate();
  auto memoryState = context.memory_state();

  const auto destination = ConvertValue(instruction.getArgOperand(0), threeAddressCodes, context);
  const auto value = ConvertToIntegerType(
      *ConvertValue(instruction.getArgOperand(1), threeAddressCodes, context),
      threeAddressCodes);
  const auto length = ConvertToIntegerType(
      *ConvertValue(instruction.getArgOperand(2), threeAddressCodes, context),
      threeAddressCodes);

  if (IsVolatile(*instruction.getArgOperand(3)))
  {
    threeAddressCodes.push_back(MemSetVolatileOperation::createTac(
        *destination,
        *value,
        *length,
        *ioState,
        { memoryState }));
    const auto & memSetVolatileTac = *threeAddressCodes.back();
    threeAddressCodes.push_back(
        AssignmentOperation::createTac(memSetVolatileTac.result(0), ioState));
    threeAddressCodes.push_back(
        AssignmentOperation::createTac(memSetVolatileTac.result(1), memoryState));
  }
  else
  {
    threeAddressCodes.push_back(
        MemSetNonVolatileOperation::createTac(*destination, *value, *length, { memoryState }));
    threeAddressCodes.push_back(
        AssignmentOperation::createTac(threeAddressCodes.back()->result(0), memoryState));
  }

  return nullptr;
}

static const Variable *
convertMemMoveCall(
    const ::llvm::IntrinsicInst & instruction,
    tacsvector_t & threeAddressCodes,
    Context & context)
{
  JLM_ASSERT(
      instruction.getIntrinsicID() == ::llvm::Intrinsic::memmove
      || instruction.getIntrinsicID() == ::llvm::Intrinsic::memmove_element_unordered_atomic);

  if (instruction.getIntrinsicID() == ::llvm::Intrinsic::memmove_element_unordered_atomic)
    throw std::logic_error("Unhandled memmove_element_unordered_atomic intrinsic.");

  auto memoryState = context.memory_state();

  const auto destOperand = ConvertValue(instruction.getArgOperand(0), threeAddressCodes, context);
  const auto srcOperand = ConvertValue(instruction.getArgOperand(1), threeAddressCodes, context);
  const auto lengthOperand = ConvertToIntegerType(
      *ConvertValue(instruction.getArgOperand(2), threeAddressCodes, context),
      threeAddressCodes);

  if (IsVolatile(*instruction.getArgOperand(3)))
  {
    throw std::logic_error("Unhandled volatile memmove intrinsic.");
  }

  threeAddressCodes.push_back(MemMoveNonVolatileOperation::createTac(
      *destOperand,
      *srcOperand,
      *lengthOperand,
      { memoryState }));
  threeAddressCodes.push_back(
      AssignmentOperation::createTac(threeAddressCodes.back()->result(0), memoryState));

  return nullptr;
}

static bool
isMallocCall(const ::llvm::CallInst & callInstruction)
{
  const auto function = callInstruction.getCalledFunction();
  return function && function->getName() == "malloc";
}

static bool
isFreeCall(const ::llvm::CallInst & callInstruction)
{
  const auto function = callInstruction.getCalledFunction();
  return function && function->getName() == "free";
}

static const Variable *
convertFMulAddIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & ctx)
{
  const auto multiplier = ConvertValue(instruction.getArgOperand(0), tacs, ctx);
  const auto multiplicand = ConvertValue(instruction.getArgOperand(1), tacs, ctx);
  const auto summand = ConvertValue(instruction.getArgOperand(2), tacs, ctx);
  tacs.push_back(FMulAddIntrinsicOperation::createTac(*multiplier, *multiplicand, *summand));

  return tacs.back()->result(0);
}

static const Variable *
convertCeilIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand = ConvertValue(instruction.getArgOperand(0), tacs, context);
  tacs.push_back(CeilOperation::createTac(*operand));

  return tacs.back()->result(0);
}

static const Variable *
convertRIntIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand = ConvertValue(instruction.getArgOperand(0), tacs, context);
  tacs.push_back(RIntOperation::createTac(*operand));

  return tacs.back()->result(0);
}

static const Variable *
convertTruncIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand = ConvertValue(instruction.getArgOperand(0), tacs, context);
  tacs.push_back(TruncIntrinsicOperation::createTac(*operand));

  return tacs.back()->result(0);
}

static const Variable *
convertFloorIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand = ConvertValue(instruction.getArgOperand(0), tacs, context);
  tacs.push_back(FloorOperation::createTac(*operand));

  return tacs.back()->result(0);
}

static const Variable *
convertRoundIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand = ConvertValue(instruction.getArgOperand(0), tacs, context);
  tacs.push_back(RoundOperation::createTac(*operand));

  return tacs.back()->result(0);
}

static const Variable *
convertBitManipulationOperand(const Variable * operand, tacsvector_t & tacs)
{
  if (is<IntegerType>(operand->Type()) || isVectorOf<IntegerType>(*operand->Type()))
    return operand;

  tacs.push_back(BitToIntegerTypeOperation::createTac(operand));
  return tacs.back()->result(0);
}

static const Variable *
convertBitManipulationResult(const Variable * result, tacsvector_t & tacs)
{
  tacs.push_back(IntegerToBitTypeOperation::createTac(result));
  return tacs.back()->result(0);
}

static const Variable *
convertFShlIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand1 = convertBitManipulationOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  const auto operand2 = convertBitManipulationOperand(
      ConvertValue(instruction.getArgOperand(1), tacs, context),
      tacs);
  const auto operand3 = convertBitManipulationOperand(
      ConvertValue(instruction.getArgOperand(2), tacs, context),
      tacs);
  tacs.push_back(FShlOperation::createTac(*operand1, *operand2, *operand3));

  return convertBitManipulationResult(tacs.back()->result(0), tacs);
}

static const Variable *
convertSMaxIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand1 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(0), tacs, context), tacs);
  const auto operand2 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(1), tacs, context), tacs);
  tacs.push_back(SMaxOperation::createTac(*operand1, *operand2));

  return ConvertIntegerResultToBitType(*tacs.back()->result(0), tacs);
}

static const Variable *
convertUMaxIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand1 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(0), tacs, context), tacs);
  const auto operand2 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(1), tacs, context), tacs);
  tacs.push_back(UMaxOperation::createTac(*operand1, *operand2));

  return ConvertIntegerResultToBitType(*tacs.back()->result(0), tacs);
}

static const Variable *
convertSMinIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand1 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(0), tacs, context), tacs);
  const auto operand2 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(1), tacs, context), tacs);
  tacs.push_back(SMinOperation::createTac(*operand1, *operand2));

  return ConvertIntegerResultToBitType(*tacs.back()->result(0), tacs);
}

static const Variable *
convertUMinIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand1 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(0), tacs, context), tacs);
  const auto operand2 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(1), tacs, context), tacs);
  tacs.push_back(UMinOperation::createTac(*operand1, *operand2));

  return ConvertIntegerResultToBitType(*tacs.back()->result(0), tacs);
}

static const Variable *
convertCopysignIntrinsic(
    const ::llvm::CallInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto operand1 = ConvertValue(instruction.getArgOperand(0), tacs, context);
  const auto operand2 = ConvertValue(instruction.getArgOperand(1), tacs, context);
  tacs.push_back(CopysignOperation::createTac(*operand1, *operand2));

  return tacs.back()->result(0);
}

static const Variable *
convertPtrMaskIntrinsic(
    const ::llvm::CallInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto ptrOperand = ConvertValue(instruction.getArgOperand(0), tacs, context);
  const auto maskOperand = ConvertValue(instruction.getArgOperand(1), tacs, context);
  tacs.push_back(PtrMaskOperation::createTac(*ptrOperand, *maskOperand));

  return tacs.back()->result(0);
}

static const Variable *
convertFAbsIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand = ConvertValue(instruction.getArgOperand(0), tacs, context);
  tacs.push_back(FAbsOperation::createTac(*operand));

  return tacs.back()->result(0);
}

static const Variable *
convertAbsIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand1 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(0), tacs, context), tacs);
  const auto operand2 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(1), tacs, context), tacs);
  tacs.push_back(AbsOperation::createTac(*operand1, *operand2));

  return ConvertIntegerResultToBitType(*tacs.back()->result(0), tacs);
}

static const Variable *
convertBSwapIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand = convertBitManipulationOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  tacs.push_back(BSwapOperation::createTac(*operand));

  return convertBitManipulationResult(tacs.back()->result(0), tacs);
}

static const Variable *
convertCtlzIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand1 = convertBitManipulationOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  const auto operand2 = convertBitManipulationOperand(
      ConvertValue(instruction.getArgOperand(1), tacs, context),
      tacs);
  tacs.push_back(CtlzOperation::createTac(*operand1, *operand2));

  return convertBitManipulationResult(tacs.back()->result(0), tacs);
}

static const Variable *
convertCttzIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand1 = convertBitManipulationOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  const auto operand2 = convertBitManipulationOperand(
      ConvertValue(instruction.getArgOperand(1), tacs, context),
      tacs);
  tacs.push_back(CttzOperation::createTac(*operand1, *operand2));

  return convertBitManipulationResult(tacs.back()->result(0), tacs);
}

static const Variable *
convertCtpopIntrinsic(const ::llvm::CallInst & instruction, tacsvector_t & tacs, Context & context)
{
  const auto operand = convertBitManipulationOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  tacs.push_back(CtpopOperation::createTac(*operand));

  return convertBitManipulationResult(tacs.back()->result(0), tacs);
}

static const Variable *
convertIsConstantIntrinsic(
    const ::llvm::CallInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto operand = ConvertValue(instruction.getArgOperand(0), tacs, context);
  tacs.push_back(IsConstantOperation::createTac(*operand));

  return ConvertIntegerResultToBitType(*tacs.back()->result(0), tacs);
}

static const Variable *
convertIsFPClassIntrinsic(
    const ::llvm::CallInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto operand1 = ConvertValue(instruction.getArgOperand(0), tacs, context);
  const auto operand2 =
      ConvertToIntegerType(*ConvertValue(instruction.getArgOperand(1), tacs, context), tacs);
  tacs.push_back(IsFPClassOperation::createTac(*operand1, *operand2));

  return ConvertIntegerResultToBitType(*tacs.back()->result(0), tacs);
}

static const Variable *
convertOverflowIntrinsicOperand(const Variable * operand, tacsvector_t & tacs)
{
  if (std::dynamic_pointer_cast<const IntegerType>(operand->Type()) != nullptr
      || isVectorOf<const IntegerType>(*operand->Type()))
    return operand;

  tacs.push_back(BitToIntegerTypeOperation::createTac(operand));
  return tacs.back()->result(0);
}

static const Variable *
convertOverflowIntrinsicResult(const Variable * result, tacsvector_t & tacs)
{
  tacs.push_back(IntegerToBitTypeOperation::createTac(result));
  return tacs.back()->result(0);
}

static const Variable *
convertSAddWithOverflowIntrinsic(
    const ::llvm::CallInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto operand1 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  const auto operand2 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(1), tacs, context),
      tacs);
  tacs.push_back(SAddWithOverflowOperation::createTac(*operand1, *operand2));

  return convertOverflowIntrinsicResult(tacs.back()->result(0), tacs);
}

static const Variable *
convertUAddWithOverflowIntrinsic(
    const ::llvm::CallInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto operand1 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  const auto operand2 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(1), tacs, context),
      tacs);
  tacs.push_back(UAddWithOverflowOperation::createTac(*operand1, *operand2));

  return convertOverflowIntrinsicResult(tacs.back()->result(0), tacs);
}

static const Variable *
convertSSubWithOverflowIntrinsic(
    const ::llvm::CallInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto operand1 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  const auto operand2 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(1), tacs, context),
      tacs);
  tacs.push_back(SSubWithOverflowOperation::createTac(*operand1, *operand2));

  return convertOverflowIntrinsicResult(tacs.back()->result(0), tacs);
}

static const Variable *
convertSMulWithOverflowIntrinsic(
    const ::llvm::CallInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto operand1 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  const auto operand2 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(1), tacs, context),
      tacs);
  tacs.push_back(SMulWithOverflowOperation::createTac(*operand1, *operand2));

  return convertOverflowIntrinsicResult(tacs.back()->result(0), tacs);
}

static const Variable *
convertUMulWithOverflowIntrinsic(
    const ::llvm::CallInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto operand1 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(0), tacs, context),
      tacs);
  const auto operand2 = convertOverflowIntrinsicOperand(
      ConvertValue(instruction.getArgOperand(1), tacs, context),
      tacs);
  tacs.push_back(UMulWithOverflowOperation::createTac(*operand1, *operand2));

  return convertOverflowIntrinsicResult(tacs.back()->result(0), tacs);
}

std::vector<const Variable *>
convertCallArguments(
    const ::llvm::CallInst & callInstruction,
    tacsvector_t & threeAddressCodes,
    Context & context)
{
  const auto functionType = callInstruction.getFunctionType();

  std::vector<const Variable *> arguments;
  for (size_t n = 0; n < functionType->getNumParams(); n++)
    arguments.push_back(ConvertValue(callInstruction.getArgOperand(n), threeAddressCodes, context));

  if (functionType->isVarArg())
  {
    std::vector<const Variable *> variableArguments;
    for (size_t n = functionType->getNumParams(); n < callInstruction.getNumOperands() - 1; n++)
      variableArguments.push_back(
          ConvertValue(callInstruction.getArgOperand(n), threeAddressCodes, context));

    threeAddressCodes.push_back(VariadicArgumentListOperation::createTac(variableArguments));
    arguments.push_back(threeAddressCodes.back()->result(0));
  }

  arguments.push_back(context.iostate());
  arguments.push_back(context.memory_state());

  return arguments;
}

static const Variable *
createCall(
    const ::llvm::CallInst & callInstruction,
    tacsvector_t & threeAddressCodes,
    Context & context)
{
  const auto functionType = callInstruction.getFunctionType();

  auto convertedFunctionType = context.GetTypeConverter().ConvertFunctionType(*functionType);
  const auto arguments = convertCallArguments(callInstruction, threeAddressCodes, context);
  const auto callingConvention = convertCallingConventionToJlm(callInstruction.getCallingConv());
  auto attributes = convertAttributeList(
      callInstruction.getAttributes(),
      callInstruction.arg_size(),
      context.GetTypeConverter());

  const Variable * callee =
      ConvertValueOrFunction(callInstruction.getCalledOperand(), threeAddressCodes, context);
  // Llvm does not distinguish between "function objects" and
  // "pointers to functions" while we need to be precise in modeling.
  // If the called object is a function object, then we can just
  // feed it to the call operator directly, otherwise we have
  // to cast it into a function object.
  if (is<PointerType>(*callee->Type()))
  {
    std::unique_ptr<ThreeAddressCode> callee_cast =
        PointerToFunctionOperation::createTac(callee, convertedFunctionType);
    callee = callee_cast->result(0);
    threeAddressCodes.push_back(std::move(callee_cast));
  }
  else if (auto fntype = std::dynamic_pointer_cast<const rvsdg::FunctionType>(callee->Type()))
  {
    // Llvm also allows argument type mismatches if the function
    // features varargs. The code here could be made more precise by
    // validating and accepting only vararg-related mismatches.
    if (*convertedFunctionType != *fntype)
    {
      // Since vararg passing is not modeled explicitly, simply hide the
      // argument mismatch via pointer casts.
      std::unique_ptr<ThreeAddressCode> ptrCast = FunctionToPointerOperation::createTac(callee);
      std::unique_ptr<ThreeAddressCode> fnCast =
          PointerToFunctionOperation::createTac(ptrCast->result(0), convertedFunctionType);
      callee = fnCast->result(0);
      threeAddressCodes.push_back(std::move(ptrCast));
      threeAddressCodes.push_back(std::move(fnCast));
    }
  }
  else
  {
    throw std::runtime_error("Unexpected callee type: " + callee->Type()->debug_string());
  }

  auto call = CallOperation::createTac(
      callee,
      convertedFunctionType,
      callingConvention,
      std::move(attributes),
      arguments);

  const auto result = call->result(0);
  const auto ioState = call->result(call->nresults() - 2);
  const auto memoryState = call->result(call->nresults() - 1);

  threeAddressCodes.push_back(std::move(call));
  threeAddressCodes.push_back(AssignmentOperation::createTac(ioState, context.iostate()));
  threeAddressCodes.push_back(AssignmentOperation::createTac(memoryState, context.memory_state()));

  return result;
}

/**
 * Checks if the intrinsic with the given ID should be ignored in the frontend.
 * Calls to ignored intrinsics become no-ops, and declarations of ignored intrisincs are skipped.
 * @param intrinsicId the id of the llvm intrinsic
 * @return true if the intrinsic should be ignored, false otherwise
 */
static bool
shouldIgnoreIntrinsic(::llvm::Intrinsic::ID intrinsicId)
{
  switch (intrinsicId)
  {
  // These intrinsics are ignored because jlm is currently unable to handle them. They only keep
  // their arguments live as well as are otherwise converted to an ordinary call
  // to an external function, serving as transformation bottleneck in the code.
  case ::llvm::Intrinsic::assume:
  case ::llvm::Intrinsic::expect:
  case ::llvm::Intrinsic::prefetch:

  // These intrinsics are ignored because they take pointers to local variables,
  // reducing the precision of alias analysis unless specifically handled
  case ::llvm::Intrinsic::lifetime_start:
  case ::llvm::Intrinsic::lifetime_end:

  // This intrinsic is ignored because it takes a parameter of type "metadata"
  case ::llvm::Intrinsic::experimental_noalias_scope_decl:
    return true;

  default:
    return false;
  }
}

static const Variable *
convertIntrinsicInstruction(
    const ::llvm::IntrinsicInst & intrinsicInstruction,
    tacsvector_t & threeAddressCodes,
    Context & context)
{
  switch (const auto intrinsicId = intrinsicInstruction.getIntrinsicID())
  {
  case ::llvm::Intrinsic::abs:
    return convertAbsIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::assume:
  {
    JLM_ASSERT(shouldIgnoreIntrinsic(intrinsicId));
    return nullptr;
  }
  case ::llvm::Intrinsic::bswap:
    return convertBSwapIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::ceil:
    return convertCeilIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::copysign:
    return convertCopysignIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::ctlz:
    return convertCtlzIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::cttz:
    return convertCttzIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::ctpop:
    return convertCtpopIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::expect:
  {
    JLM_ASSERT(shouldIgnoreIntrinsic(intrinsicId));
    return ConvertValue(intrinsicInstruction.getArgOperand(0), threeAddressCodes, context);
  }
  case ::llvm::Intrinsic::experimental_noalias_scope_decl:
  {
    JLM_ASSERT(shouldIgnoreIntrinsic(intrinsicId));
    return nullptr;
  }
  case ::llvm::Intrinsic::fabs:
    return convertFAbsIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::floor:
    return convertFloorIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::fmuladd:
    return convertFMulAddIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::fshl:
    return convertFShlIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::is_constant:
    return convertIsConstantIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::is_fpclass:
    return convertIsFPClassIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::lifetime_start:
  case ::llvm::Intrinsic::lifetime_end:
  {
    JLM_ASSERT(shouldIgnoreIntrinsic(intrinsicId));
    return nullptr;
  }
  case ::llvm::Intrinsic::memcpy:
  case ::llvm::Intrinsic::memcpy_inline:
  case ::llvm::Intrinsic::memcpy_element_unordered_atomic:
    return convertMemCpyCall(&intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::memmove:
  case ::llvm::Intrinsic::memmove_element_unordered_atomic:
    return convertMemMoveCall(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::memset:
  case ::llvm::Intrinsic::memset_inline:
  case ::llvm::Intrinsic::memset_element_unordered_atomic:
    return convertMemSetCall(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::prefetch:
  {
    JLM_ASSERT(shouldIgnoreIntrinsic(intrinsicId));
    return nullptr;
  }
  case ::llvm::Intrinsic::ptrmask:
    return convertPtrMaskIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::rint:
    return convertRIntIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::round:
    return convertRoundIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::sadd_with_overflow:
    return convertSAddWithOverflowIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::smax:
    return convertSMaxIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::smul_with_overflow:
    return convertSMulWithOverflowIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::smin:
    return convertSMinIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::ssub_with_overflow:
    return convertSSubWithOverflowIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::trunc:
    return convertTruncIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::uadd_with_overflow:
    return convertUAddWithOverflowIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::umax:
    return convertUMaxIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::umin:
    return convertUMinIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  case ::llvm::Intrinsic::umul_with_overflow:
    return convertUMulWithOverflowIntrinsic(intrinsicInstruction, threeAddressCodes, context);
  default:
  {
    JLM_ASSERT(!shouldIgnoreIntrinsic(intrinsicId));
    return createCall(intrinsicInstruction, threeAddressCodes, context);
  }
  }
}

static const Variable *
convertCallInstruction(
    const ::llvm::CallInst & callInstruction,
    tacsvector_t & threeAddressCodes,
    Context & context)
{
  if (const auto intrinsicInstruction = ::llvm::dyn_cast<::llvm::IntrinsicInst>(&callInstruction))
    return convertIntrinsicInstruction(*intrinsicInstruction, threeAddressCodes, context);

  if (isMallocCall(callInstruction))
    return convertMallocCall(callInstruction, threeAddressCodes, context);

  if (isFreeCall(callInstruction))
    return convertFreeCall(callInstruction, threeAddressCodes, context);

  return createCall(callInstruction, threeAddressCodes, context);
}

static inline const Variable *
convert_select_instruction(::llvm::Instruction * i, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(i->getOpcode() == ::llvm::Instruction::Select);
  auto instruction = static_cast<::llvm::SelectInst *>(i);

  auto p = ConvertValue(instruction->getCondition(), tacs, ctx);
  auto t = ConvertValue(instruction->getTrueValue(), tacs, ctx);
  auto f = ConvertValue(instruction->getFalseValue(), tacs, ctx);

  if (is<FixedVectorType>(p->type()) || is<ScalableVectorType>(p->type()))
  {
    if (isVectorOf<rvsdg::BitType>(p->type()))
    {
      tacs.push_back(BitToIntegerTypeOperation::createTac(p));
      p = tacs.back()->result(0);
    }

    tacs.push_back(VectorSelectOperation::createTac(p, t, f));
  }
  else
  {
    if (std::dynamic_pointer_cast<const rvsdg::BitType>(p->Type()))
    {
      tacs.push_back(BitToIntegerTypeOperation::createTac(p));
      p = tacs.back()->result(0);
    }
    tacs.push_back(SelectOperation::createTac(p, t, f));
  }

  return tacs.back()->result(0);
}

namespace
{
template<class IntegerOperation>
class BinaryOperationFactory final
{
public:
  explicit BinaryOperationFactory(const std::optional<fpop> floatingPointOperation = std::nullopt)
      : floatingPointOperation_(floatingPointOperation)
  {}

  std::unique_ptr<rvsdg::BinaryOperation>
  operator()(const std::size_t numBits) const
  {
    return std::make_unique<IntegerOperation>(numBits);
  }

  std::unique_ptr<rvsdg::BinaryOperation>
  operator()(const fpsize floatingPointSize) const
  {
    if (!floatingPointOperation_)
      throw std::logic_error("convert: Integer-only operation has no floating-point equivalent.");

    return std::make_unique<FBinaryOperation>(*floatingPointOperation_, floatingPointSize);
  }

private:
  std::optional<fpop> floatingPointOperation_;
};
}

template<class CreateOperation>
static const Variable *
convertBinaryInstruction(
    const ::llvm::BinaryOperator * instruction,
    tacsvector_t & tacs,
    Context & ctx,
    CreateOperation createOperation)
{
  const auto llvmResultType = instruction->getType();
  auto & typeConverter = ctx.GetTypeConverter();

  std::unique_ptr<rvsdg::BinaryOperation> operation;
  if (llvmResultType->isVectorTy() && llvmResultType->getScalarType()->isIntegerTy())
  {
    const auto numBits = llvmResultType->getScalarType()->getIntegerBitWidth();
    operation = createOperation(numBits);
  }
  else if (llvmResultType->isVectorTy() && llvmResultType->getScalarType()->isFloatingPointTy())
  {
    const auto fpSize = typeConverter.ExtractFloatingPointSize(*llvmResultType->getScalarType());
    operation = createOperation(fpSize);
  }
  else if (llvmResultType->isIntegerTy())
  {
    operation = createOperation(llvmResultType->getIntegerBitWidth());
  }
  else if (llvmResultType->isFloatingPointTy())
  {
    const auto fpSize = typeConverter.ExtractFloatingPointSize(*llvmResultType);
    operation = createOperation(fpSize);
  }
  else
  {
    throw std::logic_error("convert: Unhandled binary operation type.");
  }

  const auto jlmResultType = typeConverter.ConvertLlvmType(*llvmResultType);
  auto operand1 = ConvertValue(instruction->getOperand(0), tacs, ctx);
  auto operand2 = ConvertValue(instruction->getOperand(1), tacs, ctx);

  if (instruction->getOpcode() == ::llvm::Instruction::SDiv
      || instruction->getOpcode() == ::llvm::Instruction::UDiv
      || instruction->getOpcode() == ::llvm::Instruction::SRem
      || instruction->getOpcode() == ::llvm::Instruction::URem)
  {
    operand1 = AddIOBarrier(tacs, operand1, ctx);
  }

  if (llvmResultType->isVectorTy())
  {
    if (llvmResultType->getScalarType()->isIntegerTy())
    {
      const auto integerType =
          IntegerType::create(llvmResultType->getScalarType()->getIntegerBitWidth());
      tacs.push_back(BitToIntegerTypeOperation::createTac(operand1));
      operand1 = tacs.back()->result(0);
      tacs.push_back(BitToIntegerTypeOperation::createTac(operand2));
      operand2 = tacs.back()->result(0);
      const auto bitVectorType = std::dynamic_pointer_cast<const VectorType>(jlmResultType);
      std::shared_ptr<const VectorType> integerResultVectorType;
      if (dynamic_cast<const FixedVectorType *>(bitVectorType.get()))
        integerResultVectorType = FixedVectorType::Create(integerType, bitVectorType->size());
      else
        integerResultVectorType = ScalableVectorType::Create(integerType, bitVectorType->size());
      tacs.push_back(VectorBinaryOperation::createTac(
          *operation,
          operand1,
          operand2,
          integerResultVectorType));
      tacs.push_back(IntegerToBitTypeOperation::createTac(tacs.back()->result(0)));
    }
    else
    {
      tacs.push_back(
          VectorBinaryOperation::createTac(*operation, operand1, operand2, jlmResultType));
    }
  }
  else
  {
    if (llvmResultType->isIntegerTy())
    {
      const auto integerType = IntegerType::create(llvmResultType->getIntegerBitWidth());
      tacs.push_back(BitToIntegerTypeOperation::createTac(operand1));
      operand1 = tacs.back()->result(0);
      tacs.push_back(BitToIntegerTypeOperation::createTac(operand2));
      operand2 = tacs.back()->result(0);
      tacs.push_back(ThreeAddressCode::create(std::move(operation), { operand1, operand2 }));
      tacs.push_back(IntegerToBitTypeOperation::createTac(tacs.back()->result(0)));
    }
    else
    {
      tacs.push_back(ThreeAddressCode::create(std::move(operation), { operand1, operand2 }));
    }
  }

  return tacs.back()->result(0);
}

static inline const Variable *
convert_alloca_instruction(::llvm::Instruction * instruction, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(instruction->getOpcode() == ::llvm::Instruction::Alloca);
  auto i = static_cast<::llvm::AllocaInst *>(instruction);

  auto memstate = ctx.memory_state();
  auto size = ConvertValue(i->getArraySize(), tacs, ctx);
  auto vtype = ctx.GetTypeConverter().ConvertLlvmType(*i->getAllocatedType());
  auto alignment = i->getAlign().value();

  if (!is<IntegerType>(size->Type()))
  {
    tacs.push_back(BitToIntegerTypeOperation::createTac(size));
    size = tacs.back()->result(0);
  }

  tacs.push_back(AllocaOperation::createTac(vtype, size, alignment));
  auto result = tacs.back()->result(0);
  auto astate = tacs.back()->result(1);

  tacs.push_back(MemoryStateMergeOperation::createTac({ astate, memstate }));
  tacs.push_back(AssignmentOperation::createTac(tacs.back()->result(0), memstate));

  return result;
}

static const Variable *
convert_extractvalue(::llvm::Instruction * i, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(i->getOpcode() == ::llvm::Instruction::ExtractValue);
  auto ev = ::llvm::dyn_cast<::llvm::ExtractValueInst>(i);

  auto aggregate = ConvertValue(ev->getOperand(0), tacs, ctx);
  tacs.push_back(ExtractValueOperation::createTac(aggregate, ev->getIndices()));

  return tacs.back()->result(0);
}

static const Variable *
convertInsertValueInstruction(
    const ::llvm::InsertValueInst & instruction,
    tacsvector_t & tacs,
    Context & context)
{
  const auto aggregateOperand = ConvertValue(instruction.getOperand(0), tacs, context);
  const auto valueOperand = ConvertValue(instruction.getOperand(1), tacs, context);

  tacs.push_back(
      InsertValueOperation::createTac(*aggregateOperand, *valueOperand, instruction.getIndices()));

  return tacs.back()->result(0);
}

static inline const Variable *
convert_extractelement_instruction(::llvm::Instruction * i, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(i->getOpcode() == ::llvm::Instruction::ExtractElement);

  auto vector = ConvertValue(i->getOperand(0), tacs, ctx);
  auto index = ConvertValue(i->getOperand(1), tacs, ctx);
  if (!is<IntegerType>(index->Type()))
  {
    tacs.push_back(BitToIntegerTypeOperation::createTac(index));
    index = tacs.back()->result(0);
  }
  tacs.push_back(ExtractElementOperation::createTac(vector, index));

  return tacs.back()->result(0);
}

static const Variable *
convert(::llvm::ShuffleVectorInst * i, tacsvector_t & tacs, Context & ctx)
{
  auto v1 = ConvertValue(i->getOperand(0), tacs, ctx);
  auto v2 = ConvertValue(i->getOperand(1), tacs, ctx);

  std::vector<int> mask;
  for (auto & element : i->getShuffleMask())
    mask.push_back(element);

  tacs.push_back(ShuffleVectorOperation::createTac(v1, v2, mask));

  return tacs.back()->result(0);
}

static const Variable *
convert_insertelement_instruction(::llvm::Instruction * i, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(i->getOpcode() == ::llvm::Instruction::InsertElement);

  auto vector = ConvertValue(i->getOperand(0), tacs, ctx);
  auto value = ConvertValue(i->getOperand(1), tacs, ctx);
  auto index = ConvertValue(i->getOperand(2), tacs, ctx);
  if (!is<IntegerType>(index->Type()))
  {
    tacs.push_back(BitToIntegerTypeOperation::createTac(index));
    index = tacs.back()->result(0);
  }
  tacs.push_back(InsertElementOperation::createTac(vector, value, index));

  return tacs.back()->result(0);
}

static const Variable *
convertFreezeInstruction(::llvm::Instruction * i, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(i->getOpcode() == ::llvm::Instruction::Freeze);

  auto operand = ConvertValue(i->getOperand(0), tacs, ctx);
  tacs.push_back(FreezeOperation::createTac(*operand));

  return tacs.back()->result(0);
}

static const Variable *
convert(::llvm::UnaryOperator * unaryOperator, tacsvector_t & threeAddressCodeVector, Context & ctx)
{
  JLM_ASSERT(unaryOperator->getOpcode() == ::llvm::Instruction::FNeg);
  auto & typeConverter = ctx.GetTypeConverter();

  auto type = unaryOperator->getType();
  auto scalarType = typeConverter.ConvertLlvmType(*type->getScalarType());
  auto operand = ConvertValue(unaryOperator->getOperand(0), threeAddressCodeVector, ctx);

  if (type->isVectorTy())
  {
    auto vectorType = typeConverter.ConvertLlvmType(*type);
    threeAddressCodeVector.push_back(VectorUnaryOperation::createTac(
        FNegOperation(std::static_pointer_cast<const FloatingPointType>(scalarType)),
        operand,
        vectorType));
  }
  else
  {
    threeAddressCodeVector.push_back(FNegOperation::createTac(operand));
  }

  return threeAddressCodeVector.back()->result(0);
}

template<class OP>
static std::unique_ptr<rvsdg::SimpleOperation>
create_unop(std::shared_ptr<const rvsdg::Type> st, std::shared_ptr<const rvsdg::Type> dt)
{
  return std::unique_ptr<rvsdg::SimpleOperation>(new OP(std::move(st), std::move(dt)));
}

static std::unique_ptr<rvsdg::SimpleOperation>
create_sext(std::shared_ptr<const rvsdg::Type> st, std::shared_ptr<const rvsdg::Type> dt)
{
  auto sourceType = std::dynamic_pointer_cast<const IntegerType>(std::move(st));
  auto resultType = std::dynamic_pointer_cast<const IntegerType>(std::move(dt));
  if (!sourceType || !resultType)
    throw util::Error("expected integer type.");

  return std::make_unique<SExtOperation>(std::move(sourceType), std::move(resultType));
}

static std::unique_ptr<rvsdg::SimpleOperation>
create_zext(std::shared_ptr<const rvsdg::Type> st, std::shared_ptr<const rvsdg::Type> dt)
{
  auto sourceType = std::dynamic_pointer_cast<const IntegerType>(std::move(st));
  auto resultType = std::dynamic_pointer_cast<const IntegerType>(std::move(dt));
  if (!sourceType || !resultType)
    throw util::Error("expected integer type.");

  return std::make_unique<ZExtOperation>(std::move(sourceType), std::move(resultType));
}

static std::unique_ptr<rvsdg::SimpleOperation>
createIntToPtrOperation(std::shared_ptr<const rvsdg::Type> st, std::shared_ptr<const rvsdg::Type>)
{
  return std::make_unique<IntToPtrOperation>(std::move(st));
}

template<class CreateOperation>
static const Variable *
convertLaneWiseCastInstruction(
    ::llvm::Instruction * instruction,
    tacsvector_t & tacs,
    Context & ctx,
    CreateOperation createOperation)
{
  JLM_ASSERT(::llvm::dyn_cast<::llvm::CastInst>(instruction));
  auto & typeConverter = ctx.GetTypeConverter();

  const auto llvmOperandType = instruction->getOperand(0)->getType();
  const auto llvmResultType = instruction->getType();
  JLM_ASSERT(llvmOperandType->isVectorTy() == llvmResultType->isVectorTy());

  const bool requiresIntegerOperandType = instruction->getOpcode() == ::llvm::Instruction::SExt
                                       || instruction->getOpcode() == ::llvm::Instruction::ZExt
                                       || instruction->getOpcode() == ::llvm::Instruction::SIToFP
                                       || instruction->getOpcode() == ::llvm::Instruction::Trunc
                                       || instruction->getOpcode() == ::llvm::Instruction::UIToFP
                                       || instruction->getOpcode() == ::llvm::Instruction::IntToPtr;
  const bool requiresIntegerResultType = instruction->getOpcode() == ::llvm::Instruction::FPToSI
                                      || instruction->getOpcode() == ::llvm::Instruction::FPToUI
                                      || instruction->getOpcode() == ::llvm::Instruction::SExt
                                      || instruction->getOpcode() == ::llvm::Instruction::ZExt
                                      || instruction->getOpcode() == ::llvm::Instruction::PtrToInt
                                      || instruction->getOpcode() == ::llvm::Instruction::Trunc;

  auto operand = ConvertValue(instruction->getOperand(0), tacs, ctx);

  if (requiresIntegerOperandType)
  {
    tacs.push_back(BitToIntegerTypeOperation::createTac(operand));
    operand = tacs.back()->result(0);
  }

  if (llvmOperandType->isVectorTy())
  {
    auto jlmScalarOperandType = typeConverter.ConvertLlvmType(*llvmOperandType->getScalarType());
    auto jlmScalarResultType = typeConverter.ConvertLlvmType(*llvmResultType->getScalarType());
    if (requiresIntegerOperandType)
      jlmScalarOperandType = IntegerType::create(
          ::llvm::cast<::llvm::IntegerType>(llvmOperandType->getScalarType())->getBitWidth());
    if (requiresIntegerResultType)
      jlmScalarResultType = IntegerType::create(
          ::llvm::cast<::llvm::IntegerType>(llvmResultType->getScalarType())->getBitWidth());
    auto unop = createOperation(jlmScalarOperandType, jlmScalarResultType);

    auto integerResultVectorType = typeConverter.ConvertLlvmType(*llvmResultType);
    if (requiresIntegerResultType)
    {
      auto resultVectorType = ::llvm::cast<::llvm::VectorType>(llvmResultType);
      auto integerResultType = IntegerType::create(
          ::llvm::cast<::llvm::IntegerType>(resultVectorType->getElementType())->getBitWidth());
      if (resultVectorType->isScalableTy())
      {
        integerResultVectorType = ScalableVectorType::Create(
            std::move(integerResultType),
            resultVectorType->getElementCount().getKnownMinValue());
      }
      else
      {
        integerResultVectorType = FixedVectorType::Create(
            std::move(integerResultType),
            resultVectorType->getElementCount().getKnownMinValue());
      }
    }

    tacs.push_back(VectorUnaryOperation::createTac(
        *static_cast<rvsdg::UnaryOperation *>(unop.get()),
        operand,
        integerResultVectorType));
    if (requiresIntegerResultType)
      tacs.push_back(IntegerToBitTypeOperation::createTac(tacs.back()->result(0)));
  }
  else
  {
    auto jlmOperandType = typeConverter.ConvertLlvmType(*llvmOperandType);
    auto jlmResultType = typeConverter.ConvertLlvmType(*llvmResultType);
    auto resultType =
        requiresIntegerResultType
            ? IntegerType::create(::llvm::cast<::llvm::IntegerType>(llvmResultType)->getBitWidth())
            : jlmResultType;
    if (requiresIntegerOperandType)
      jlmOperandType =
          IntegerType::create(::llvm::cast<::llvm::IntegerType>(llvmOperandType)->getBitWidth());
    auto unop = createOperation(jlmOperandType, resultType);

    tacs.push_back(ThreeAddressCode::create(std::move(unop), { operand }));

    if (requiresIntegerResultType)
    {
      tacs.push_back(IntegerToBitTypeOperation::createTac(tacs.back()->result(0)));
    }
  }

  return tacs.back()->result(0);
}

static const Variable *
convertBitCastInstruction(
    const ::llvm::Instruction * instruction,
    tacsvector_t & tacs,
    Context & ctx)
{
  JLM_ASSERT(instruction->getOpcode() == ::llvm::Instruction::BitCast);
  auto & typeConverter = ctx.GetTypeConverter();

  const auto jlmOperandType = typeConverter.ConvertLlvmType(*instruction->getOperand(0)->getType());
  const auto jlmResultType = typeConverter.ConvertLlvmType(*instruction->getType());

  auto operand = ConvertValue(instruction->getOperand(0), tacs, ctx);
  auto operation = create_unop<BitCastOperation>(jlmOperandType, jlmResultType);
  tacs.push_back(ThreeAddressCode::create(std::move(operation), { operand }));

  return tacs.back()->result(0);
}

template<class INSTRUCTIONTYPE>
static const Variable *
convert(::llvm::Instruction * instruction, tacsvector_t & tacs, Context & ctx)
{
  JLM_ASSERT(::llvm::isa<INSTRUCTIONTYPE>(instruction));
  return convert(::llvm::cast<INSTRUCTIONTYPE>(instruction), tacs, ctx);
}

static const Variable *
convertInstruction(
    ::llvm::Instruction * instruction,
    std::vector<std::unique_ptr<ThreeAddressCode>> & threeAddressCodes,
    Context & context)
{
  switch (instruction->getOpcode())
  {
  case ::llvm::Instruction::Trunc:
    return convertLaneWiseCastInstruction(
        instruction,
        threeAddressCodes,
        context,
        create_unop<TruncOperation>);
  case ::llvm::Instruction::ZExt:
    return convertLaneWiseCastInstruction(instruction, threeAddressCodes, context, create_zext);
  case ::llvm::Instruction::UIToFP:
    return convertLaneWiseCastInstruction(
        instruction,
        threeAddressCodes,
        context,
        create_unop<UIToFPOperation>);
  case ::llvm::Instruction::SIToFP:
    return convertLaneWiseCastInstruction(
        instruction,
        threeAddressCodes,
        context,
        create_unop<SIToFPOperation>);
  case ::llvm::Instruction::SExt:
    return convertLaneWiseCastInstruction(instruction, threeAddressCodes, context, create_sext);
  case ::llvm::Instruction::PtrToInt:
    return convertLaneWiseCastInstruction(
        instruction,
        threeAddressCodes,
        context,
        create_unop<PtrToIntOperation>);
  case ::llvm::Instruction::IntToPtr:
    return convertLaneWiseCastInstruction(
        instruction,
        threeAddressCodes,
        context,
        createIntToPtrOperation);
  case ::llvm::Instruction::FPTrunc:
    return convertLaneWiseCastInstruction(
        instruction,
        threeAddressCodes,
        context,
        create_unop<FPTruncOperation>);
  case ::llvm::Instruction::FPToSI:
    return convertLaneWiseCastInstruction(
        instruction,
        threeAddressCodes,
        context,
        create_unop<FPToSIOperation>);
  case ::llvm::Instruction::FPToUI:
    return convertLaneWiseCastInstruction(
        instruction,
        threeAddressCodes,
        context,
        create_unop<FPToUIOperation>);
  case ::llvm::Instruction::FPExt:
    return convertLaneWiseCastInstruction(
        instruction,
        threeAddressCodes,
        context,
        create_unop<FPExtOperation>);
  case ::llvm::Instruction::BitCast:
    return convertBitCastInstruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::Add:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerAddOperation>{ fpop::add });
  case ::llvm::Instruction::And:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerAndOperation>{});
  case ::llvm::Instruction::AShr:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerAShrOperation>{});
  case ::llvm::Instruction::Sub:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerSubOperation>{ fpop::sub });
  case ::llvm::Instruction::UDiv:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerUDivOperation>{ fpop::div });
  case ::llvm::Instruction::SDiv:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerSDivOperation>{ fpop::div });
  case ::llvm::Instruction::URem:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerURemOperation>{ fpop::mod });
  case ::llvm::Instruction::SRem:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerSRemOperation>{ fpop::mod });
  case ::llvm::Instruction::Shl:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerShlOperation>{});
  case ::llvm::Instruction::LShr:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerLShrOperation>{});
  case ::llvm::Instruction::Or:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerOrOperation>{});
  case ::llvm::Instruction::Xor:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerXorOperation>{});
  case ::llvm::Instruction::Mul:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerMulOperation>{ fpop::mul });
  case ::llvm::Instruction::FAdd:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerAddOperation>{ fpop::add });
  case ::llvm::Instruction::FSub:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerSubOperation>{ fpop::sub });
  case ::llvm::Instruction::FMul:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerMulOperation>{ fpop::mul });
  case ::llvm::Instruction::FDiv:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerUDivOperation>{ fpop::div });
  case ::llvm::Instruction::FRem:
    return convertBinaryInstruction(
        ::llvm::cast<::llvm::BinaryOperator>(instruction),
        threeAddressCodes,
        context,
        BinaryOperationFactory<IntegerURemOperation>{ fpop::mod });
  case ::llvm::Instruction::Ret:
    return convert_return_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::Br:
    return ConvertBranchInstruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::Switch:
    return convertSwitchInstruction(
        ::llvm::cast<::llvm::SwitchInst>(instruction),
        threeAddressCodes,
        context);
  case ::llvm::Instruction::Unreachable:
    return convert_unreachable_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::FNeg:
    return convert<::llvm::UnaryOperator>(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::ICmp:
    return convert<::llvm::ICmpInst>(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::FCmp:
    return convert_fcmp_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::Load:
    return convert_load_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::Store:
    return convert_store_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::PHI:
    return ConvertPhiInstruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::GetElementPtr:
    return convert_getelementptr_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::Call:
    return convertCallInstruction(
        *::llvm::dyn_cast<::llvm::CallInst>(instruction),
        threeAddressCodes,
        context);
  case ::llvm::Instruction::Select:
    return convert_select_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::Alloca:
    return convert_alloca_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::ExtractValue:
    return convert_extractvalue(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::InsertValue:
    return convertInsertValueInstruction(
        *::llvm::dyn_cast<::llvm::InsertValueInst>(instruction),
        threeAddressCodes,
        context);
  case ::llvm::Instruction::ExtractElement:
    return convert_extractelement_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::ShuffleVector:
    return convert<::llvm::ShuffleVectorInst>(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::InsertElement:
    return convert_insertelement_instruction(instruction, threeAddressCodes, context);
  case ::llvm::Instruction::Freeze:
    return convertFreezeInstruction(instruction, threeAddressCodes, context);
  default:
    throw std::runtime_error(util::strfmt(instruction->getOpcodeName(), " is not supported."));
  }
}

static std::vector<::llvm::PHINode *>
convert_instructions(::llvm::Function & function, Context & ctx)
{
  std::vector<::llvm::PHINode *> phis;
  ::llvm::ReversePostOrderTraversal<::llvm::Function *> rpotraverser(&function);
  for (auto & bb : rpotraverser)
  {
    for (auto & instruction : *bb)
    {
      tacsvector_t tacs;
      if (auto result = convertInstruction(&instruction, tacs, ctx))
      {
        if (!instruction.getType()->isVoidTy())
        {
          const auto expectedType = ctx.GetTypeConverter().ConvertLlvmType(*instruction.getType());
          result = convertTypeRepresentation(*result, expectedType, tacs);
        }
        ctx.insert_value(&instruction, result);
      }

      // When an LLVM PhiNode is converted to a jlm SsaPhiOperation, some of its operands may not be
      // ready. The created SsaPhiOperation therefore has no operands, but is instead added to a
      // list. Once all basic blocks have been converted, all SsaPhiOperations are revisited and
      // given operands.
      if (!tacs.empty() && is<SsaPhiOperation>(tacs.back()->operation()))
      {
        auto phi = ::llvm::dyn_cast<::llvm::PHINode>(&instruction);
        phis.push_back(phi);
      }

      ctx.get(bb)->append_last(tacs);
    }
  }

  return phis;
}

/**
 * During conversion of LLVM instructions, phi instructions were created without operands.
 * Once all instructions have been converted, this function goes over all phi instructions
 * and assigns proper operands.
 */
static void
PatchPhiOperands(const std::vector<::llvm::PHINode *> & phis, Context & ctx)
{
  for (const auto & phi : phis)
  {
    std::vector<ControlFlowGraphNode *> incomingNodes;
    std::vector<const Variable *> operands;
    for (size_t n = 0; n < phi->getNumOperands(); n++)
    {
      // In LLVM, phi instructions may have incoming basic blocks that are unreachable.
      // These are not visited during convert_basic_blocks, and thus do not have corresponding
      // jlm::llvm::basic_blocks. The SsaPhiOperation can safely ignore these, as they are dead.
      if (!ctx.has(phi->getIncomingBlock(n)))
        continue;

      // The LLVM phi instruction may have multiple operands with the same incoming cfg node.
      // When this happens in valid LLVM IR, all operands from the same basic block are identical.
      // We therefore skip any operands that reference already handled basic blocks.
      auto predecessor = ctx.get(phi->getIncomingBlock(n));
      if (std::find(incomingNodes.begin(), incomingNodes.end(), predecessor) != incomingNodes.end())
        continue;

      // Convert the operand value in the predecessor basic block, as that is where it is "used".
      tacsvector_t tacs;
      operands.push_back(ConvertValue(phi->getIncomingValue(n), tacs, ctx));
      predecessor->insert_before_branch(tacs);
      incomingNodes.push_back(predecessor);
    }

    JLM_ASSERT(operands.size() >= 1);

    auto phi_tac = util::assertedCast<const ThreeAddressCodeVariable>(ctx.lookup_value(phi))->tac();
    phi_tac->replace(
        SsaPhiOperation(std::move(incomingNodes), phi_tac->result(0)->Type()),
        operands);
  }
}

static BasicBlockMap
convert_basic_blocks(::llvm::Function & f, ControlFlowGraph & cfg)
{
  BasicBlockMap bbmap;
  ::llvm::ReversePostOrderTraversal<::llvm::Function *> rpotraverser(&f);
  for (auto & bb : rpotraverser)
    bbmap.Insert(bb, BasicBlock::create(cfg));

  return bbmap;
}

static std::unique_ptr<llvm::Argument>
convert_argument(const ::llvm::Argument & argument, Context & ctx)
{
  auto name = argument.getName().str();
  auto type = ctx.GetTypeConverter().ConvertLlvmType(*argument.getType());
  return llvm::Argument::create(name, type);
}

static void
EnsureSingleInEdgeToExitNode(ControlFlowGraph & cfg)
{
  auto exitNode = cfg.exit();

  if (exitNode->NumInEdges() == 0)
  {
    /*
      LLVM can produce CFGs that have no incoming edge to the exit node. This can happen if
      endless loops are present in the code. For example, this code

      \code{.cpp}
        int foo()
        {
          while (1) {
            printf("foo\n");
          }

          return 0;
        }
      \endcode

      results in a JLM CFG with no incoming edge to the exit node.

      We solve this problem by finding the first SCC with no exit edge, i.e., an endless loop, and
      restructure it to an SCC with an exit edge to the CFG's exit node.
    */
    auto stronglyConnectedComponents = findSCCs(cfg);
    for (auto stronglyConnectedComponent : stronglyConnectedComponents)
    {
      auto sccStructure = StronglyConnectedComponentStructure::Create(stronglyConnectedComponent);

      if (sccStructure->NumExitEdges() == 0)
      {
        auto repetitionEdge = *sccStructure->RepetitionEdges().begin();

        auto basicBlock = BasicBlock::create(cfg);

        auto op = std::make_unique<rvsdg::ControlConstantOperation>(
            rvsdg::ControlValueRepresentation(1, 2));
        auto operand =
            basicBlock->append_last(ThreeAddressCode::create(std::move(op), {}))->result(0);
        basicBlock->append_last(BranchOperation::createTac(2, operand));

        basicBlock->add_outedge(exitNode);
        basicBlock->add_outedge(repetitionEdge->sink());

        repetitionEdge->divert(basicBlock);
        break;
      }
    }
  }

  if (exitNode->NumInEdges() == 1)
    return;

  /*
    We have multiple incoming edges to the exit node. Insert an empty basic block, divert all
    incoming edges to this block, and add an outgoing edge from this block to the exit node.
  */
  auto basicBlock = BasicBlock::create(cfg);
  exitNode->divert_inedges(basicBlock);
  basicBlock->add_outedge(exitNode);
}

static std::unique_ptr<ControlFlowGraph>
create_cfg(::llvm::Function & f, Context & ctx)
{
  auto node = static_cast<const FunctionVariable *>(ctx.lookup_value(&f))->function();

  auto add_arguments = [](const ::llvm::Function & f, ControlFlowGraph & cfg, Context & ctx)
  {
    auto node = static_cast<const FunctionVariable *>(ctx.lookup_value(&f))->function();

    size_t n = 0;
    for (const auto & arg : f.args())
    {
      auto argument = cfg.entry()->append_argument(convert_argument(arg, ctx));
      ctx.insert_value(&arg, argument);
      n++;
    }

    if (f.isVarArg())
    {
      JLM_ASSERT(n < node->fcttype().NumArguments());
      auto & type = node->fcttype().Arguments()[n++];
      cfg.entry()->append_argument(Argument::create("_varg_", type));
    }
    JLM_ASSERT(n < node->fcttype().NumArguments());

    auto & iotype = node->fcttype().Arguments()[n++];
    auto iostate = cfg.entry()->append_argument(Argument::create("_io_", iotype));

    auto & memtype = node->fcttype().Arguments()[n++];
    auto memstate = cfg.entry()->append_argument(Argument::create("_s_", memtype));

    JLM_ASSERT(n == node->fcttype().NumArguments());
    ctx.set_iostate(iostate);
    ctx.set_memory_state(memstate);
  };

  auto cfg = ControlFlowGraph::create(ctx.module());

  add_arguments(f, *cfg, ctx);
  auto bbmap = convert_basic_blocks(f, *cfg);

  /* create entry block */
  auto entry_block = BasicBlock::create(*cfg);
  cfg->exit()->divert_inedges(entry_block);
  entry_block->add_outedge(bbmap.LookupKey(&f.getEntryBlock()));

  /* add results */
  const ThreeAddressCodeVariable * result = nullptr;
  if (!f.getReturnType()->isVoidTy())
  {
    auto type = ctx.GetTypeConverter().ConvertLlvmType(*f.getReturnType());
    entry_block->append_last(UndefValueOperation::createTac(type, "_r_"));
    result = entry_block->last()->result(0);

    JLM_ASSERT(node->fcttype().NumResults() == 3);
    JLM_ASSERT(result->type() == node->fcttype().ResultType(0));
    cfg->exit()->append_result(result);
  }
  cfg->exit()->append_result(ctx.iostate());
  cfg->exit()->append_result(ctx.memory_state());

  /* convert instructions */
  ctx.set_basic_block_map(std::move(bbmap));
  ctx.set_result(result);
  auto phis = convert_instructions(f, ctx);
  PatchPhiOperands(phis, ctx);

  EnsureSingleInEdgeToExitNode(*cfg);

  mergeLinearBasicBlocks(*cfg);
  removeUnreachableBasicBlocks(*cfg);
  return cfg;
}

static void
convert_function(::llvm::Function & function, Context & ctx)
{
  if (function.isDeclaration())
    return;

  auto fv = static_cast<const FunctionVariable *>(ctx.lookup_value(&function));

  ctx.set_node(fv->function());
  fv->function()->add_cfg(create_cfg(function, ctx));
  ctx.set_node(nullptr);
}

static const llvm::Linkage &
convert_linkage(const ::llvm::GlobalValue::LinkageTypes & linkage)
{
  static std::unordered_map<::llvm::GlobalValue::LinkageTypes, llvm::Linkage> map(
      { { ::llvm::GlobalValue::ExternalLinkage, llvm::Linkage::externalLinkage },
        { ::llvm::GlobalValue::AvailableExternallyLinkage,
          llvm::Linkage::availableExternallyLinkage },
        { ::llvm::GlobalValue::LinkOnceAnyLinkage, llvm::Linkage::linkOnceAnyLinkage },
        { ::llvm::GlobalValue::LinkOnceODRLinkage, llvm::Linkage::linkOnceOdrLinkage },
        { ::llvm::GlobalValue::WeakAnyLinkage, llvm::Linkage::weakAnyLinkage },
        { ::llvm::GlobalValue::WeakODRLinkage, llvm::Linkage::weakOdrLinkage },
        { ::llvm::GlobalValue::AppendingLinkage, llvm::Linkage::appendingLinkage },
        { ::llvm::GlobalValue::InternalLinkage, llvm::Linkage::internalLinkage },
        { ::llvm::GlobalValue::PrivateLinkage, llvm::Linkage::privateLinkage },
        { ::llvm::GlobalValue::ExternalWeakLinkage, llvm::Linkage::externalWeakLinkage },
        { ::llvm::GlobalValue::CommonLinkage, llvm::Linkage::commonLinkage } });

  JLM_ASSERT(map.find(linkage) != map.end());
  return map[linkage];
}

static void
declare_globals(::llvm::Module & lm, Context & ctx)
{
  auto create_data_node = [](const ::llvm::GlobalVariable & gv, Context & ctx)
  {
    auto name = gv.getName().str();
    auto constant = gv.isConstant();
    auto type = ctx.GetTypeConverter().ConvertLlvmType(*gv.getValueType());
    auto linkage = convert_linkage(gv.getLinkage());
    auto section = gv.getSection().str();
    const auto alignment = gv.getAlign().valueOrOne().value();

    return DataNode::Create(
        ctx.module().ipgraph(),
        name,
        type,
        linkage,
        std::move(section),
        constant,
        alignment);
  };

  auto create_function_node = [](const ::llvm::Function & f, Context & ctx)
  {
    auto name = f.getName().str();
    auto type = ctx.GetTypeConverter().ConvertFunctionType(*f.getFunctionType());
    auto linkage = convert_linkage(f.getLinkage());
    auto callingConvention = convertCallingConventionToJlm(f.getCallingConv());
    auto attributeList =
        convertAttributeList(f.getAttributes(), f.arg_size(), ctx.GetTypeConverter());

    return FunctionNode::create(
        ctx.module().ipgraph(),
        name,
        type,
        linkage,
        callingConvention,
        std::move(attributeList));
  };

  for (auto & gv : lm.globals())
  {
    auto node = create_data_node(gv, ctx);
    ctx.insert_value(&gv, ctx.module().create_global_value(node));
  }

  for (auto & f : lm.getFunctionList())
  {
    if (f.isIntrinsic() && shouldIgnoreIntrinsic(f.getIntrinsicID()))
      continue;

    auto node = create_function_node(f, ctx);
    ctx.insert_value(&f, ctx.module().create_variable(node));
  }
}

static std::unique_ptr<DataNodeInit>
create_initialization(::llvm::GlobalVariable & gv, Context & ctx)
{
  if (!gv.hasInitializer())
    return nullptr;

  auto init = gv.getInitializer();
  auto tacs = ConvertConstant(init, ctx);
  if (tacs.empty())
    return std::make_unique<DataNodeInit>(ctx.lookup_value(init));

  return std::make_unique<DataNodeInit>(std::move(tacs));
}

static void
convert_global_value(::llvm::GlobalVariable & gv, Context & ctx)
{
  auto v = static_cast<const GlobalValue *>(ctx.lookup_value(&gv));

  ctx.set_node(v->node());
  v->node()->set_initialization(create_initialization(gv, ctx));
  ctx.set_node(nullptr);
}

static void
convert_globals(::llvm::Module & lm, Context & ctx)
{
  for (auto & gv : lm.globals())
    convert_global_value(gv, ctx);

  for (auto & f : lm.getFunctionList())
    convert_function(f, ctx);
}

std::unique_ptr<InterProceduralGraphModule>
ConvertLlvmModule(::llvm::Module & llvmModule)
{
  auto ipgModule = InterProceduralGraphModule::create(
      util::FilePath(llvmModule.getSourceFileName()),
      llvmModule.getTargetTriple(),
      llvmModule.getDataLayoutStr());

  Context ctx(*ipgModule);
  declare_globals(llvmModule, ctx);
  convert_globals(llvmModule, ctx);

  return ipgModule;
}

}
