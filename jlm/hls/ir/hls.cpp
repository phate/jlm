/*
 * Copyright 2021 David Metz <david.c.metz@ntnu.no>
 * See COPYING for terms of redistribution.
 */

#include <jlm/hls/ir/hls.hpp>
#include <jlm/llvm/ir/operators/MemoryStateOperations.hpp>
#include <jlm/rvsdg/substitution.hpp>
#include <jlm/util/Hash.hpp>

#include <algorithm>
#include <cmath>

namespace jlm::hls
{

HlsLambdaOperation::HlsLambdaOperation(
    std::shared_ptr<const jlm::rvsdg::FunctionType> type,
    std::string name)
    : rvsdg::LambdaOperation(std::move(type)),
      name_(std::move(name))
{}

HlsLambdaOperation::~HlsLambdaOperation() noexcept = default;

std::string
HlsLambdaOperation::debug_string() const
{
  return util::strfmt("LAMBDA[", name(), "]");
}

bool
HlsLambdaOperation::operator==(const Operation & other) const noexcept
{
  auto operation = dynamic_cast<const HlsLambdaOperation *>(&other);
  return operation && type() == operation->type() && name() == operation->name();
}

[[nodiscard]] std::unique_ptr<rvsdg::Operation>
HlsLambdaOperation::copy() const
{
  return Create(Type(), name());
}

rvsdg::Output *
HlsLambdaOperation::tryGetMemoryStateArgument(rvsdg::LambdaNode & lambda)
{
  JLM_ASSERT(rvsdg::is<HlsLambdaOperation>(lambda.GetOperation()));
  const auto functionArguments = lambda.GetFunctionArguments();
  if (functionArguments.empty())
    return nullptr;

  const auto memStateArgument = functionArguments.back();
  if (rvsdg::is<llvm::MemoryStateType>(memStateArgument->Type()))
    return memStateArgument;
  return nullptr;
}

rvsdg::Input *
HlsLambdaOperation::tryGetMemoryStateResult(rvsdg::LambdaNode & lambda)
{
  JLM_ASSERT(rvsdg::is<HlsLambdaOperation>(lambda.GetOperation()));
  const auto functionResults = lambda.GetFunctionResults();
  if (functionResults.empty())
    return nullptr;

  const auto memStateResult = functionResults.back();
  if (rvsdg::is<llvm::MemoryStateType>(memStateResult->Type()))
    return memStateResult;
  return nullptr;
}

rvsdg::SimpleNode *
HlsLambdaOperation::tryGetEntryMemoryStateSplit(rvsdg::LambdaNode & lambda)
{
  auto memStateArgument = tryGetMemoryStateArgument(lambda);
  if (!memStateArgument)
    return nullptr;
  if (memStateArgument->nusers() != 1)
    return nullptr;

  // Check if the single user is a simple node with the right operation
  auto & singleUser = memStateArgument->SingleUser();
  auto [userNode, userOp] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<llvm::LambdaEntryMemoryStateSplitOperation>(singleUser);
  if (userOp)
    return userNode;

  return nullptr;
}

rvsdg::SimpleNode *
HlsLambdaOperation::tryGetExitMemoryStateMerge(rvsdg::LambdaNode & lambda)
{
  auto memStateResult = tryGetMemoryStateResult(lambda);
  if (!memStateResult)
    return nullptr;
  auto & origin = *memStateResult->origin();

  // Check if the origin is a simple node with the right operation
  auto [userNode, userOp] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<llvm::LambdaExitMemoryStateMergeOperation>(origin);
  if (userOp)
    return userNode;

  return nullptr;
}

BranchOperation::~BranchOperation() noexcept = default;

ForkOperation::~ForkOperation() noexcept = default;

MuxOperation::~MuxOperation() noexcept = default;

SinkOperation::~SinkOperation() noexcept = default;

PredicateBufferOperation::~PredicateBufferOperation() noexcept = default;

LoopConstantBufferOperation::~LoopConstantBufferOperation() noexcept = default;

BundleType::~BundleType() noexcept = default;

LoopOperation::~LoopOperation() noexcept = default;

PrintOperation::~PrintOperation() noexcept = default;

BufferOperation::~BufferOperation() noexcept = default;

TriggerOperation::~TriggerOperation() noexcept = default;

TriggerType::~TriggerType() noexcept = default;

StateGateOperation::~StateGateOperation() noexcept = default;

LoadOperation::~LoadOperation() noexcept = default;

DecoupledLoadOperation::~DecoupledLoadOperation() noexcept = default;

AddressQueueOperation::~AddressQueueOperation() noexcept = default;

MemoryResponseOperation::~MemoryResponseOperation() noexcept = default;

LocalLoadOperation::~LocalLoadOperation() noexcept = default;

LocalMemoryOperation::~LocalMemoryOperation() noexcept = default;

LocalMemoryRequestOperation::~LocalMemoryRequestOperation() noexcept = default;

LocalMemoryResponseOperation::~LocalMemoryResponseOperation() noexcept = default;

LocalStoreOperation::~LocalStoreOperation() noexcept = default;

StoreOperation::~StoreOperation() noexcept = default;

std::size_t
TriggerType::ComputeHash() const noexcept
{
  return typeid(TriggerType).hash_code();
}

rvsdg::TypeKind
TriggerType::Kind() const noexcept
{
  return rvsdg::TypeKind::State;
}

std::shared_ptr<const TriggerType>
TriggerType::Create()
{
  static const TriggerType instance;
  return std::shared_ptr<const TriggerType>(std::shared_ptr<void>(), &instance);
}

std::size_t
BundleType::ComputeHash() const noexcept
{
  std::size_t seed = typeid(BundleType).hash_code();
  for (auto & element : elements_)
  {
    auto firstHash = std::hash<std::string>()(element.first);
    util::combineHashesWithSeed(seed, firstHash, element.second->ComputeHash());
  }

  return seed;
}

rvsdg::TypeKind
BundleType::Kind() const noexcept
{
  return rvsdg::TypeKind::Value;
}

EntryArgument::~EntryArgument() noexcept = default;

EntryArgument &
EntryArgument::Copy(rvsdg::Region & region, rvsdg::StructuralInput * input) const
{
  return Create(region, *input, Type());
}

BackEdgeArgument &
BackEdgeArgument::Copy(rvsdg::Region & region, rvsdg::StructuralInput * input) const
{
  JLM_ASSERT(input == nullptr);
  return create(&region, Type());
}

BackEdgeResult &
BackEdgeResult::Copy(rvsdg::Output & origin, rvsdg::StructuralOutput * output) const
{
  JLM_ASSERT(output == nullptr);
  return create(&origin);
}

ExitResult::~ExitResult() noexcept = default;

ExitResult::ExitResult(rvsdg::Output & origin, rvsdg::StructuralOutput & output)
    : rvsdg::RegionResult(origin.region(), &origin, &output, origin.Type())
{
  JLM_ASSERT(dynamic_cast<const LoopNode *>(origin.region()->node()));
}

ExitResult &
ExitResult::Copy(rvsdg::Output & origin, rvsdg::StructuralOutput * output) const
{
  return Create(origin, *output);
}

rvsdg::StructuralOutput *
LoopNode::AddLoopVar(jlm::rvsdg::Output * origin, jlm::rvsdg::Output ** buffer)
{
  // Create StructuralInput and EntryArgument
  const auto input =
      addInput(std::make_unique<rvsdg::StructuralInput>(this, origin, origin->Type()), true);
  auto & argument_in = EntryArgument::Create(*subregion(), *input, origin->Type());

  // Create back-edge
  auto backedge_argument = add_backedge(origin->Type());
  auto backedge_result = backedge_argument->result();

  // Create Mux to pick between EntryArgument and BackEdgeArgument
  auto mux = MuxOperation::create(
      GetPredicateBuffer(),
      { &argument_in, backedge_argument },
      false,
      true)[0];
  // Give the caller a
  if (buffer != nullptr)
    *buffer = mux;

  // Create Branch to send the result to either an ExitResult or a BackEdgeResult
  // We need to give it a value, so use the output of the mux as the result for now
  auto branch = BranchOperation::create(*predicate()->origin(), *mux, true);

  // Create an ExitResult + StructuralOutput for when the loop is finished
  const auto output = addOutput(std::make_unique<rvsdg::StructuralOutput>(this, origin->Type()));
  ExitResult::Create(*branch[0], *output);

  // If the loop is not done, send the value to the BackEdgeResult, with a small buffer in between.
  auto buf = BufferOperation::create(*branch[1], 2)[0];
  backedge_result->divert_to(buf);
  return output;
}

jlm::rvsdg::Output *
LoopNode::addLoopConstant(jlm::rvsdg::Output * origin)
{
  auto input =
      addInput(std::make_unique<rvsdg::StructuralInput>(this, origin, origin->Type()), true);

  auto & argument_in = EntryArgument::Create(*subregion(), *input, origin->Type());
  auto buffer = LoopConstantBufferOperation::create(GetPredicateBuffer(), argument_in)[0];
  return buffer;
}

rvsdg::Output *
LoopNode::addResponseInput(rvsdg::Output * origin)
{
  const auto input =
      addInput(std::make_unique<rvsdg::StructuralInput>(this, origin, origin->Type()), true);
  return &EntryArgument::Create(*subregion(), *input, origin->Type());
}

rvsdg::Output *
LoopNode::addRequestOutput(rvsdg::Output * origin)
{
  const auto output = addOutput(std::make_unique<rvsdg::StructuralOutput>(this, origin->Type()));
  ExitResult::Create(*origin, *output);
  return output;
}

[[nodiscard]] const rvsdg::Operation &
LoopNode::GetOperation() const noexcept
{
  static const LoopOperation singleton;
  return singleton;
}

LoopNode::EntryVar
LoopNode::mapInput(const rvsdg::Input & input)
{
  return EntryVar{ const_cast<rvsdg::Input *>(&input),
                   const_cast<rvsdg::RegionArgument *>(
                       &*static_cast<const rvsdg::StructuralInput &>(input).arguments.begin()) };
}

LoopNode::ExitVar
LoopNode::mapOutput(const rvsdg::Output & output)
{
  return ExitVar{ const_cast<rvsdg::RegionResult *>(
                      &*static_cast<const rvsdg::StructuralOutput &>(output).results.begin()),
                  const_cast<rvsdg::Output *>(&output) };
}

std::variant<LoopNode::EntryVar, LoopNode::BackEdgeVar>
LoopNode::mapArgument(const rvsdg::Output & argument)
{
  if (auto backedge = dynamic_cast<const BackEdgeArgument *>(&argument))
  {
    return BackEdgeVar{ const_cast<BackEdgeArgument *>(backedge),
                        const_cast<BackEdgeArgument *>(backedge)->result() };
  }
  else if (auto entry = dynamic_cast<const EntryArgument *>(&argument))
  {
    return EntryVar{ entry->input(), const_cast<EntryArgument *>(entry) };
  }
  else
  {
    throw std::logic_error("LoopNode argument is neither entry nor backedge");
  }
}

std::variant<LoopNode::ExitVar, LoopNode::BackEdgeVar>
LoopNode::mapResult(const rvsdg::Input & result)
{
  if (auto backedge = dynamic_cast<const BackEdgeResult *>(&result))
  {
    return BackEdgeVar{ const_cast<BackEdgeResult *>(backedge)->argument(),
                        const_cast<BackEdgeResult *>(backedge) };
  }
  else if (auto exit = dynamic_cast<const ExitResult *>(&result))
  {
    return ExitVar{ const_cast<ExitResult *>(exit), exit->output() };
  }
  else
  {
    throw std::logic_error("LoopNode result is neither exit nor backedge");
  }
}

std::vector<LoopNode::EntryVar>
LoopNode::getEntryVars()
{
  std::vector<EntryVar> entryvars;
  for (const auto & input : Inputs())
  {
    entryvars.push_back(mapInput(input));
  }
  return entryvars;
}

std::vector<LoopNode::ExitVar>
LoopNode::getExitVars()
{
  std::vector<ExitVar> exitvars;
  for (const auto & output : Outputs())
  {
    exitvars.push_back(mapOutput(output));
  }
  return exitvars;
}

std::vector<LoopNode::BackEdgeVar>
LoopNode::getBackEdgeVars()
{
  std::vector<BackEdgeVar> backedges;
  for (const auto & argument : subregion()->Arguments())
  {
    auto var = mapArgument(*argument);
    if (auto backedge = std::get_if<BackEdgeVar>(&var))
    {
      backedges.push_back(*backedge);
    }
  }
  return backedges;
}

void
LoopNode::removeEntryVars(std::vector<EntryVar> vars)
{
  jlm::util::HashSet<std::size_t> inputs;
  jlm::util::HashSet<std::size_t> arguments;
  for (const auto & var : vars)
  {
    JLM_ASSERT(dynamic_cast<rvsdg::StructuralInput *>(var.input)->node() == this);
    JLM_ASSERT(dynamic_cast<EntryArgument *>(var.inner)->input() == var.input);
    JLM_ASSERT(var.inner->IsDead());
    inputs.insert(var.input->index());
    arguments.insert(var.inner->index());
  }
  subregion()->RemoveArguments(arguments);
  RemoveInputs(inputs);
}

void
LoopNode::removeExitVars(std::vector<ExitVar> vars)
{
  jlm::util::HashSet<std::size_t> results;
  jlm::util::HashSet<std::size_t> outputs;
  for (const auto & var : vars)
  {
    JLM_ASSERT(dynamic_cast<rvsdg::StructuralOutput *>(var.output)->node() == this);
    JLM_ASSERT(dynamic_cast<ExitResult *>(var.inner)->output() == var.output);
    JLM_ASSERT(var.output->IsDead());
    results.insert(var.inner->index());
    outputs.insert(var.output->index());
  }
  subregion()->RemoveResults(results);
  RemoveOutputs(outputs);
}

void
LoopNode::removeBackEdgeVars(std::vector<BackEdgeVar> vars)
{
  jlm::util::HashSet<std::size_t> arguments;
  jlm::util::HashSet<std::size_t> results;
  for (const auto & var : vars)
  {
    JLM_ASSERT(dynamic_cast<BackEdgeArgument *>(var.pre)->region() == subregion());
    JLM_ASSERT(dynamic_cast<BackEdgeResult *>(var.post)->region() == subregion());
    arguments.insert(var.pre->index());
    results.insert(var.post->index());
  }
  subregion()->RemoveResults(results);
  subregion()->RemoveArguments(arguments);
}

LoopNode *
LoopNode::copy(rvsdg::Region * region, rvsdg::SubstitutionMap & smap) const
{
  auto loop = new LoopNode(region);

  for (size_t i = 0; i < ninputs(); ++i)
  {
    auto in_origin = &smap.lookup(*input(i)->origin());
    auto inp = loop->addInput(
        std::make_unique<rvsdg::StructuralInput>(loop, in_origin, in_origin->Type()),
        true);

    auto oarg = input(i)->arguments.begin().ptr();
    auto & narg = EntryArgument::Create(*loop->subregion(), *inp, oarg->Type());
    smap.insert(oarg, &narg);
  }
  for (size_t i = 0; i < noutputs(); ++i)
  {
    auto out = loop->addOutput(std::make_unique<rvsdg::StructuralOutput>(loop, output(i)->Type()));

    smap.insert(output(i), out);
    smap.insert(output(i), out);
  }
  for (size_t i = 0; i < subregion()->narguments(); ++i)
  {
    auto arg = subregion()->argument(i);
    if (auto ba = dynamic_cast<BackEdgeArgument *>(arg))
    {
      auto na = loop->add_backedge(arg->Type());
      smap.insert(ba, na);
    }
  }

  subregion()->copy(loop->subregion(), smap);
  loop->PredicateBuffer_ = &smap.lookup(*PredicateBuffer_);
  // redirect backedges
  for (size_t i = 0; i < subregion()->narguments(); ++i)
  {
    auto arg = subregion()->argument(i);
    if (auto ba = dynamic_cast<BackEdgeArgument *>(arg))
    {
      auto na = dynamic_cast<BackEdgeArgument *>(&smap.lookup(*ba));
      na->result()->divert_to(&smap.lookup(*ba->result()->origin()));
    }
  }
  for (size_t i = 0; i < noutputs(); ++i)
  {
    auto outp = output(i);
    auto res = outp->results.begin().ptr();
    auto origin = &smap.lookup(*res->origin());
    ExitResult::Create(*origin, *loop->output(i));
  }

  return loop;
}

BackEdgeArgument *
LoopNode::add_backedge(std::shared_ptr<const jlm::rvsdg::Type> type)
{
  auto & argument_loop = BackEdgeArgument::create(subregion(), std::move(type));
  auto & result_loop = BackEdgeResult::create(&argument_loop);
  argument_loop.result_ = &result_loop;
  result_loop.argument_ = &argument_loop;
  return &argument_loop;
}

LoopNode *
LoopNode::create(rvsdg::Region * parent)
{
  auto ln = new LoopNode(parent);
  auto predicate = &rvsdg::ControlConstantOperation::createFalse(*ln->subregion());
  auto pred_arg = ln->add_backedge(rvsdg::ControlType::Create(2));
  pred_arg->result()->divert_to(predicate);
  // we need a buffer without pass-through behavior to avoid a combinatorial cycle of ready
  // signals
  auto pre_buffer = BufferOperation::create(*pred_arg, 2)[0];
  ln->PredicateBuffer_ = PredicateBufferOperation::create(*pre_buffer)[0];
  return ln;
}

void
LoopNode::set_predicate(jlm::rvsdg::Output * p)
{
  auto node = rvsdg::TryGetOwnerNode<Node>(*predicate()->origin());
  predicate()->origin()->divert_users(p);
  if (node && node->IsDead())
    remove(node);
}

std::shared_ptr<const BundleType>
get_mem_req_type(std::shared_ptr<const rvsdg::Type> elementType, bool write)
{
  std::vector<std::pair<std::string, std::shared_ptr<const jlm::rvsdg::Type>>> elements;
  elements.emplace_back("addr", llvm::PointerType::Create());
  elements.emplace_back("size", jlm::rvsdg::BitType::Create(4));
  elements.emplace_back("id", jlm::rvsdg::BitType::Create(8));
  if (write)
  {
    elements.emplace_back("data", std::move(elementType));
    elements.emplace_back("write", jlm::rvsdg::BitType::Create(1));
  }
  return std::make_shared<BundleType>(std::move(elements));
}

std::shared_ptr<const BundleType>
get_mem_res_type(std::shared_ptr<const jlm::rvsdg::Type> dataType)
{
  std::vector<std::pair<std::string, std::shared_ptr<const jlm::rvsdg::Type>>> elements;
  elements.emplace_back("data", std::move(dataType));
  elements.emplace_back("id", jlm::rvsdg::BitType::Create(8));
  return std::make_shared<BundleType>(std::move(elements));
}

int
JlmSize(const jlm::rvsdg::Type * type)
{
  if (auto it = dynamic_cast<const llvm::IntegerType *>(type))
  {
    return it->numBits();
  }
  else if (auto bt = dynamic_cast<const jlm::rvsdg::BitType *>(type))
  {
    return bt->nbits();
  }
  else if (auto at = dynamic_cast<const llvm::ArrayType *>(type))
  {
    return JlmSize(&at->element_type()) * at->nelements();
  }
  else if (auto vt = dynamic_cast<const llvm::VectorType *>(type))
  {
    return JlmSize(&vt->type()) * vt->size();
  }
  else if (dynamic_cast<const llvm::PointerType *>(type))
  {
    return GetPointerSizeInBits();
  }
  else if (auto ct = dynamic_cast<const rvsdg::ControlType *>(type))
  {
    return ceil(log2(ct->nalternatives()));
  }
  else if (type->Kind() == rvsdg::TypeKind::State)
  {
    return 1;
  }
  else if (rvsdg::is<BundleType>(*type))
  {
    // TODO: fix this ugly hack needed for get_node_name
    return 0;
  }
  else if (auto ft = dynamic_cast<const llvm::FloatingPointType *>(type))
  {
    switch (ft->size())
    {
    case llvm::fpsize::half:
      return 16;
    case llvm::fpsize::flt:
      return 32;
    case llvm::fpsize::dbl:
      return 64;
    default:
      throw std::logic_error("Size of '" + type->debug_string() + "' is not implemented!");
    }
  }
  else
  {
    throw std::logic_error("Size of '" + type->debug_string() + "' is not implemented!");
  }
}

size_t
GetPointerSizeInBits()
{
  return 64;
}
}
