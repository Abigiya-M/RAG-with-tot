"""
Tree of Thoughts (ToT) Reasoning Engine.
Implements multi-path reasoning with thought generation, evaluation, and refinement.
"""

import re
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass

from openai import OpenAI
from config import LLMConfig, TreeOfThoughtsConfig
from prompts import SystemPrompts
from retriever import Retriever, RetrieverConfig


logger = logging.getLogger(__name__)


@dataclass
class Thought:
    """Represents a single reasoning path."""
    
    text: str
    depth: int = 0  # How many refinement iterations
    scores: dict = None  # {relevance, coherence, grounding}
    overall_score: float = 0.0
    supporting_evidence: str = ""
    identified_gaps: Optional[str] = None
    
    def __post_init__(self):
        if self.scores is None:
            self.scores = {}


class LLMInterface:
    """Abstraction for LLM calls (OpenAI-compatible)."""
    
    def __init__(self, config: LLMConfig):
        """
        Initialize LLM interface.
        
        Args:
            config: LLMConfig object
        """
        self.config = config
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url
        )
    
    def generate(self, prompt: str, temperature: Optional[float] = None) -> str:
        """
        Generate text using the LLM.
        
        Args:
            prompt: Input prompt
            temperature: Temperature for generation (uses config default if None)
            
        Returns:
            Generated text
        """
        if temperature is None:
            temperature = self.config.temperature
        
        try:
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=self.config.max_tokens
            )
            return response.choices[0].message.content.strip()
        
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise


class TreeOfThoughtReasoner:
    """
    Core Tree of Thoughts reasoning engine.
    Implements multi-path reasoning with explicit thought generation, evaluation, and expansion.
    """
    
    def __init__(
        self,
        llm_config: LLMConfig = None,
        tot_config: TreeOfThoughtsConfig = None,
        retriever: Retriever = None
    ):
        """
        Initialize the ToT reasoner.
        
        Args:
            llm_config: LLM configuration
            tot_config: Tree of Thoughts configuration
            retriever: Document retriever
        """
        if llm_config is None:
            llm_config = LLMConfig()
        if tot_config is None:
            tot_config = TreeOfThoughtsConfig()
        
        self.llm_config = llm_config
        self.tot_config = tot_config
        self.llm = LLMInterface(llm_config)
        self.retriever = retriever
        
        # Reasoning trace
        self.reasoning_trace = []
    
    def reason(self, query: str, context: str = None) -> Tuple[str, str, float]:
        """
        Main reasoning pipeline: Generate -> Evaluate -> Select -> Expand -> Answer.
        
        Args:
            query: User question
            context: Optional pre-retrieved context (if None, retrieves automatically)
            
        Returns:
            Tuple of (final_answer, reasoning_summary, confidence)
        """
        self.reasoning_trace = []
        
        # Step 1: Retrieve context if not provided
        if context is None:
            if self.retriever is None:
                raise ValueError("No retriever provided and no context given")
            
            retrieved_docs = self.retriever.retrieve(query)
            context = "\n\n".join(retrieved_docs)
            
            if not context:
                logger.warning("No documents retrieved for query")
                context = "(No relevant documents found)"
        
        logger.info(f"Query: {query}")
        logger.info(f"Retrieved context: {len(context)} characters")
        
        # Step 2: Generate candidate thoughts
        thoughts = self._generate_thoughts(query, context)
        logger.info(f"Generated {len(thoughts)} candidate thoughts")
        
        # Step 3: Evaluate thoughts
        thoughts = self._evaluate_thoughts(query, thoughts, context)
        
        # Step 4: Select top thoughts
        best_thoughts = self._select_best_thoughts(thoughts)
        logger.info(f"Selected top {len(best_thoughts)} thoughts")
        
        # Step 5: Deep research (iterative refinement)
        best_thought = best_thoughts[0] if best_thoughts else thoughts[0]
        
        if self.tot_config.enable_deep_research and self.retriever:
            best_thought = self._deep_research(query, best_thought, context, depth=0)
        
        self.reasoning_trace.append(f"Final best thought (depth 0): {best_thought.overall_score:.2f}")
        
        # Step 6: Generate final answer
        final_answer = self._generate_final_answer(query, best_thought, context)
        
        # Step 7: Generate reasoning summary
        reasoning_summary = self._generate_reasoning_summary(
            query,
            best_thought,
            best_thoughts
        )
        
        return (final_answer, reasoning_summary, best_thought.overall_score / 10.0)
    
    def _generate_thoughts(self, query: str, context: str) -> List[Thought]:
        """
        Step 1: Generate N independent candidate reasoning paths.
        
        Args:
            query: User question
            context: Retrieved evidence
            
        Returns:
            List of Thought objects
        """
        logger.info(f"[STEP 1] Generating {self.tot_config.num_initial_thoughts} candidate thoughts...")
        
        prompt = SystemPrompts.thought_generation(
            query=query,
            context=context,
            num_thoughts=self.tot_config.num_initial_thoughts
        )
        
        response = self.llm.generate(prompt)
        thoughts = self._parse_thoughts(response, context)
        
        self.reasoning_trace.append(f"Generated {len(thoughts)} thoughts")
        
        return thoughts
    
    def _evaluate_thoughts(
        self,
        query: str,
        thoughts: List[Thought],
        context: str
    ) -> List[Thought]:
        """
        Step 2: Score each thought on relevance, coherence, and grounding.
        
        Args:
            query: User question
            thoughts: Candidate thoughts
            context: Retrieved evidence
            
        Returns:
            List of Thought objects with scores
        """
        logger.info(f"[STEP 2] Evaluating {len(thoughts)} thoughts...")
        
        for i, thought in enumerate(thoughts):
            prompt = SystemPrompts.thought_evaluation(
                query=query,
                thought=thought.text,
                context=context
            )
            
            response = self.llm.generate(prompt, temperature=self.tot_config.evaluation_temperature)
            
            # Parse scores from response
            scores = self._parse_evaluation_response(response)
            thought.scores = scores
            thought.overall_score = scores.get("overall_score", 5.0)
            thought.supporting_evidence = context
            
            logger.info(f"Thought {i+1}: {thought.overall_score:.1f}/10")
        
        # Sort by score (descending)
        thoughts.sort(key=lambda t: t.overall_score, reverse=True)
        
        trace_msg = "Thought scores: " + ", ".join(
            f"{t.overall_score:.1f}" for t in thoughts
        )
        self.reasoning_trace.append(trace_msg)
        
        return thoughts
    
    def _select_best_thoughts(self, thoughts: List[Thought]) -> List[Thought]:
        """
        Step 3: Prune and keep top-k thoughts.
        
        Args:
            thoughts: All evaluated thoughts (already sorted by score)
            
        Returns:
            Top-k thoughts
        """
        logger.info(f"[STEP 3] Selecting top {self.tot_config.top_k_thoughts} thoughts...")
        
        best = thoughts[:self.tot_config.top_k_thoughts]
        self.reasoning_trace.append(f"Selected {len(best)} thoughts for expansion")
        
        return best
    
    def _deep_research(
        self,
        query: str,
        thought: Thought,
        context: str,
        depth: int
    ) -> Thought:
        """
        Step 4: Deep Research - Iteratively refine reasoning via re-retrieval.
        
        Identifies gaps in the best thought and performs additional retrieval
        to strengthen the reasoning.
        
        Args:
            query: Original user question
            thought: The best thought to refine
            context: Current supporting evidence
            depth: Current refinement depth
            
        Returns:
            Expanded/refined thought
        """
        if depth >= self.tot_config.max_depth:
            logger.info(f"[STEP 4] Reached max depth ({depth}), stopping deep research")
            return thought
        
        logger.info(f"[STEP 4] Deep Research - Iteration {depth + 1}...")
        
        # Identify gaps and weak assumptions
        prompt = SystemPrompts.thought_expansion(
            query=query,
            best_thought=thought.text,
            context=context
        )
        
        response = self.llm.generate(prompt, temperature=self.tot_config.evaluation_temperature)
        gaps_info = self._parse_expansion_response(response)
        
        thought.identified_gaps = gaps_info.get("identified_gaps", "")
        
        # If we have a refinement query, retrieve more specific evidence
        refinement_query = gaps_info.get("refinement_query", None)
        
        if refinement_query and self.retriever:
            logger.info(f"Refining retrieval with: {refinement_query}")
            
            # Retrieve with refined query
            refined_docs = self.retriever.retrieve(refinement_query, top_k=3)
            refined_context = "\n\n".join(refined_docs)
            
            if refined_context:
                # Expand the thought with new context
                expanded_text = self._expand_thought_text(
                    query=query,
                    current_thought=thought.text,
                    original_context=context,
                    new_context=refined_context,
                    identified_gaps=gaps_info.get("identified_gaps", "")
                )
                
                # Create new thought
                expanded_thought = Thought(
                    text=expanded_text,
                    depth=depth + 1,
                    supporting_evidence=context + "\n\n[REFINED]\n\n" + refined_context
                )
                
                # Re-evaluate expanded thought
                eval_prompt = SystemPrompts.thought_evaluation(
                    query=query,
                    thought=expanded_thought.text,
                    context=expanded_thought.supporting_evidence
                )
                
                eval_response = self.llm.generate(eval_prompt, temperature=self.tot_config.evaluation_temperature)
                eval_scores = self._parse_evaluation_response(eval_response)
                expanded_thought.scores = eval_scores
                expanded_thought.overall_score = eval_scores.get("overall_score", thought.overall_score)
                
                logger.info(f"Expanded thought score: {expanded_thought.overall_score:.1f}/10")
                
                # Recursively expand if score improved and under depth limit
                if expanded_thought.overall_score > thought.overall_score:
                    self.reasoning_trace.append(
                        f"Deep research iteration {depth+1}: score improved from "
                        f"{thought.overall_score:.1f} to {expanded_thought.overall_score:.1f}"
                    )
                    return self._deep_research(
                        query,
                        expanded_thought,
                        expanded_thought.supporting_evidence,
                        depth + 1
                    )
                else:
                    self.reasoning_trace.append(
                        f"Deep research iteration {depth+1}: score did not improve, stopping"
                    )
                    return thought
        
        self.reasoning_trace.append(f"Deep research iteration {depth+1}: no refinement opportunity found")
        return thought
    
    def _expand_thought_text(
        self,
        query: str,
        current_thought: str,
        original_context: str,
        new_context: str,
        identified_gaps: str
    ) -> str:
        """
        Generate expanded text for a thought using new evidence.
        
        Args:
            query: Original query
            current_thought: Current reasoning
            original_context: Original evidence
            new_context: Newly retrieved evidence
            identified_gaps: Identified information gaps
            
        Returns:
            Expanded reasoning text
        """
        prompt = f"""You are expanding a reasoning path with newly retrieved evidence.

Original Reasoning:
{current_thought}

Identified Gaps:
{identified_gaps}

New Evidence:
{new_context}

Expand the original reasoning to incorporate the new evidence and address the identified gaps.
Maintain the original structure and logic, but strengthen it with the new information.
Keep the response concise but thorough.

EXPANDED_REASONING:"""
        
        response = self.llm.generate(prompt)
        return response
    
    def _generate_final_answer(
        self,
        query: str,
        best_thought: Thought,
        context: str
    ) -> str:
        """
        Step 5: Generate final answer based on best reasoning path.
        
        Args:
            query: User question
            best_thought: Selected best thought
            context: Supporting evidence
            
        Returns:
            Final answer string
        """
        logger.info("[STEP 5] Generating final answer...")
        
        prompt = SystemPrompts.final_answer_generation(
            query=query,
            best_thought=best_thought.text,
            context=context
        )
        
        response = self.llm.generate(prompt)
        final_answer = self._parse_final_answer(response)
        
        return final_answer
    
    def _generate_reasoning_summary(
        self,
        query: str,
        best_thought: Thought,
        all_selected_thoughts: List[Thought]
    ) -> str:
        """
        Step 6: Generate concise reasoning summary.
        
        Args:
            query: User question
            best_thought: Best thought selected
            all_selected_thoughts: All selected thoughts for comparison
            
        Returns:
            Reasoning summary
        """
        logger.info("[STEP 6] Generating reasoning summary...")
        
        # Create a concise summary based on the best thought
        summary = f"""The system explored {len(all_selected_thoughts)} distinct reasoning paths. 
The highest-scoring path (Score: {best_thought.overall_score:.1f}/10) focused on:
{best_thought.text[:300]}...

This path was selected because it scored highest on relevance, logical coherence, and grounding in the provided evidence."""
        
        return summary
    
    # ========== Parsing utilities ==========
    
    def _parse_thoughts(self, response: str, context: str) -> List[Thought]:
        """
        Parse multiple thoughts from LLM response.
        
        Expected format:
        THOUGHT 1: [text]
        THOUGHT 2: [text]
        """
        thoughts = []
        
        # Split by "THOUGHT N:"
        pattern = r'THOUGHT\s+\d+:\s*(.+?)(?=THOUGHT\s+\d+:|$)'
        matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
        
        for match in matches:
            text = match.strip()
            if len(text) > 20:  # Filter very short thoughts
                thoughts.append(Thought(text=text, supporting_evidence=context))
        
        # If no thoughts found, treat entire response as one thought
        if not thoughts and len(response) > 50:
            thoughts.append(Thought(text=response, supporting_evidence=context))
        
        return thoughts if thoughts else [Thought(text="Unable to generate thoughts", supporting_evidence=context)]
    
    def _parse_evaluation_response(self, response: str) -> dict:
        """
        Parse evaluation scores from LLM response.
        
        Expected format:
        RELEVANCE: [number]
        COHERENCE: [number]
        GROUNDING: [number]
        OVERALL_SCORE: [number]
        """
        scores = {}
        
        # Extract numbers
        relevance = re.search(r'RELEVANCE:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
        coherence = re.search(r'COHERENCE:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
        grounding = re.search(r'GROUNDING:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
        overall = re.search(r'OVERALL_SCORE:\s*(\d+(?:\.\d+)?)', response, re.IGNORECASE)
        
        if relevance:
            scores["relevance"] = float(relevance.group(1))
        if coherence:
            scores["coherence"] = float(coherence.group(1))
        if grounding:
            scores["grounding"] = float(grounding.group(1))
        if overall:
            scores["overall_score"] = float(overall.group(1))
        
        # Compute overall if not provided
        if "overall_score" not in scores and scores:
            scores["overall_score"] = sum(scores.values()) / len(scores)
        
        # Default if no scores found
        if not scores:
            scores["overall_score"] = 5.0
        
        return scores
    
    def _parse_expansion_response(self, response: str) -> dict:
        """
        Parse gap identification and refinement query from response.
        """
        info = {}
        
        # Extract identified gaps
        gaps_match = re.search(r'IDENTIFIED_GAPS:\s*(.+?)(?=WEAK_ASSUMPTIONS:|SUGGESTED_|$)', response, re.DOTALL | re.IGNORECASE)
        if gaps_match:
            info["identified_gaps"] = gaps_match.group(1).strip()
        
        # Extract refinement query
        query_match = re.search(r'SUGGESTED_REFINEMENT_QUERY:\s*(.+?)$', response, re.DOTALL | re.IGNORECASE | re.MULTILINE)
        if query_match:
            info["refinement_query"] = query_match.group(1).strip()
        
        return info
    
    def _parse_final_answer(self, response: str) -> str:
        """
        Parse final answer from response.
        """
        # Try to extract FINAL_ANSWER section
        match = re.search(r'FINAL_ANSWER:\s*(.+?)(?=KEY_SUPPORTING|CONFIDENCE|$)', response, re.DOTALL | re.IGNORECASE)
        
        if match:
            return match.group(1).strip()
        
        # Fallback: return entire response
        return response.strip()
