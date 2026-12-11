/*
 * Copyright 2025 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_OPT_ALIAS_ANALYSES_ALIASANALYSIS_HPP
#define JLM_LLVM_OPT_ALIAS_ANALYSES_ALIASANALYSIS_HPP

#include <jlm/rvsdg/node.hpp>
#include <memory>
#include <string>

namespace jlm::llvm::aa
{

/**
 * Interface for making alias analysis queries about pairs of pointers p1 and p2.
 * Each pointer must also have an associated compile time byte size, s1 and s2.
 * The analysis response gives guarantees about the possibility of [p1, p1+s1) and [p2, p2+s2)
 * overlapping.
 *
 * If p1 and p2 are both defined within a lambda region, it must be the same lambda region.
 * When both pointers are defined within a region, the alias query is made relative to an
 * execution of that region. Thus, a NoAlias response does not make any guarantees about aliasing
 * between different executions of the region.
 */
class AliasAnalysis
{
public:
  /**
   * The possible responses of an alias query about two memory regions (p1, s1) and (p2, s2)
   */
  enum AliasQueryResponse
  {
    // The analysis guarantees that [p1, p1+s1) and [p2, p2+s2) never overlap
    NoAlias,

    // The analysis is unable to determine any facts about p1 and p2
    MayAlias,

    // p1 and p2 always have identical values (s1 and s2 are ignored)
    MustAlias
  };

  AliasAnalysis();

  virtual ~AliasAnalysis() noexcept;

  /**
   * @return a string description of the alias analysis
   */
  [[nodiscard]] virtual std::string
  ToString() const = 0;

  /**
   * Queries the alias analysis about two memory regions represented as pointer + size pairs.
   * @param p1 the first pointer value
   * @param s1 the byte size of the first pointer access
   * @param p2 the second pointer value
   * @param s2 the byte size of the second pointer access
   * @return the result of the alias query
   */
  virtual AliasQueryResponse
  Query(const rvsdg::Output & p1, size_t s1, const rvsdg::Output & p2, size_t s2) = 0;
};

/**
 * Class using two instances of AliasAnalysis to answer alias analysis queries.
 * If the first analysis responds "May Alias", the second analysis is queried.
 */
class ChainedAliasAnalysis final : public AliasAnalysis
{
public:
  ChainedAliasAnalysis(std::shared_ptr<AliasAnalysis> first, std::shared_ptr<AliasAnalysis> second);

  ~ChainedAliasAnalysis() noexcept override;

  std::string
  ToString() const override;

  AliasQueryResponse
  Query(const rvsdg::Output & p1, size_t s1, const rvsdg::Output & p2, size_t s2) override;

private:
  std::shared_ptr<AliasAnalysis> First_;
  std::shared_ptr<AliasAnalysis> Second_;
};

/**
 * Wrapper class for alias analysis that caches responses to avoid repeated queries.
 */
class AliasAnalysisCache : public AliasAnalysis
{
  struct AliasAnalysisCacheContext;

public:
  AliasAnalysisCache(std::shared_ptr<AliasAnalysis> aliasAnalysis);

  ~AliasAnalysisCache() noexcept override;

  std::string
  ToString() const override;

  [[nodiscard]] aa::AliasAnalysis::AliasQueryResponse
  Query(const rvsdg::Output & p1, size_t s1, const rvsdg::Output & p2, size_t s2) override;

  /**
   * @return the number of times the alias analysis cache has been queried
   * about a pointer pair that was already in the cache.
   */
  size_t
  getNumCacheHits() const noexcept
  {
    return numCacheHits_;
  }

private:
  std::shared_ptr<AliasAnalysis> aliasAnalysis_;

  std::unique_ptr<AliasAnalysisCacheContext> context_;
  size_t numCacheHits_ = 0;
};

/**
 * Determines if the given value is regarded as representing a pointer
 * @param value the value in question
 * @return true if value is or contains a pointer, false otherwise
 */
[[nodiscard]] bool
IsPointerCompatible(const rvsdg::Output & value);

}

#endif // JLM_LLVM_OPT_ALIAS_ANALYSES_ALIASANALYSIS_HPP
