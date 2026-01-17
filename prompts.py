"""
Prompts used by the RAG + Tree of Thoughts system.
Centralizes all LLM prompts to ensure consistency and allow easy modification.
"""


class SystemPrompts:
    """System prompts for different reasoning stages."""
    
    @staticmethod
    def thought_generation(query: str, context: str, num_thoughts: int) -> str:
        """
        Prompt for generating multiple candidate reasoning paths.
        
        Args:
            query: User question
            context: Retrieved documents/evidence
            num_thoughts: Number of thoughts to generate
            
        Returns:
            Formatted prompt string
        """
        return f"""You are an expert reasoning system tasked with exploring multiple valid lines of reasoning.

Given the following question and context, generate {num_thoughts} DISTINCT and INDEPENDENT candidate reasoning paths.

Each reasoning path should:
1. Take a different approach or perspective
2. Focus on different aspects of the evidence
3. Make different intermediate assumptions
4. Lead to potentially different conclusions

Question: {query}

Context/Evidence:
{context}

For each candidate thought:
- Use a clear, step-by-step approach
- Ground reasoning in the provided evidence
- Identify any assumptions you are making
- Be specific and concrete

Generate exactly {num_thoughts} candidate thoughts, numbered as:

THOUGHT 1: [reasoning path 1]

THOUGHT 2: [reasoning path 2]

And so on...

Begin generating the candidate thoughts:"""

    @staticmethod
    def thought_evaluation(query: str, thought: str, context: str) -> str:
        """
        Prompt for evaluating a single reasoning path.
        
        Args:
            query: Original user question
            thought: The reasoning path to evaluate
            context: Retrieved evidence
            
        Returns:
            Formatted prompt string
        """
        return f"""You are an expert evaluator of reasoning quality.

Evaluate the following reasoning path based on three criteria:

1. RELEVANCE (1-10): Does the reasoning directly address the question?
2. COHERENCE (1-10): Is the reasoning logically sound and well-structured?
3. GROUNDING (1-10): Is the reasoning grounded in the provided evidence and not speculative?

Question: {query}

Reasoning to Evaluate:
{thought}

Evidence Available:
{context}

Provide your evaluation in this exact format:

RELEVANCE: [number 1-10]
COHERENCE: [number 1-10]
GROUNDING: [number 1-10]
JUSTIFICATION: [2-3 sentences explaining your scores]
OVERALL_SCORE: [average of the three scores, rounded to 1 decimal]

Begin your evaluation:"""

    @staticmethod
    def thought_expansion(query: str, best_thought: str, context: str) -> str:
        """
        Prompt for refining and expanding the best reasoning path.
        
        Args:
            query: User question
            best_thought: The best reasoning path identified so far
            context: Current retrieved evidence
            
        Returns:
            Formatted prompt string
        """
        return f"""You are an expert at deepening analysis and identifying information gaps.

Review the following reasoning and identify what information is missing or weak.

Current Best Reasoning:
{best_thought}

Current Evidence:
{context}

Original Question: {query}

Analyze the reasoning and identify:
1. GAPS: What information or evidence is missing from the current reasoning?
2. WEAK_ASSUMPTIONS: What assumptions are made without strong evidence?
3. REFINEMENT: How would additional context about [specific topic] strengthen the reasoning?

Output format:

IDENTIFIED_GAPS: [List 1-2 specific gaps]
WEAK_ASSUMPTIONS: [List 1-2 ungrounded assumptions]
SUGGESTED_REFINEMENT_QUERY: [A refined query to retrieve more specific evidence]

Begin your analysis:"""

    @staticmethod
    def final_answer_generation(query: str, best_thought: str, context: str) -> str:
        """
        Prompt for generating the final answer based on best reasoning.
        
        Args:
            query: User question
            best_thought: Selected best reasoning path
            context: Retrieved evidence
            
        Returns:
            Formatted prompt string
        """
        return f"""Based on the following reasoning and evidence, provide a final answer to the user question.

Original Question: {query}

Best Reasoning Path:
{best_thought}

Supporting Evidence:
{context}

Requirements:
1. Provide a clear, direct answer to the question
2. Keep the answer concise and actionable
3. If the evidence doesn't fully support a conclusion, acknowledge this
4. Do not include the full reasoning chain - only the conclusion and key supporting points

FINAL_ANSWER: [2-3 sentences directly answering the question]

KEY_SUPPORTING_POINTS: [2-3 bullet points from the evidence that support the answer]

CONFIDENCE_LEVEL: [High/Medium/Low - based on evidence quality and reasoning consensus]

Begin:"""

    @staticmethod
    def reasoning_summary(thoughts_and_scores: list) -> str:
        """
        Prompt for generating a concise reasoning summary.
        
        Args:
            thoughts_and_scores: List of (thought, score) tuples
            
        Returns:
            Formatted prompt string
        """
        thoughts_str = "\n".join(
            f"Thought {i+1} (Score: {score:.1f}):\n{thought}\n"
            for i, (thought, score) in enumerate(thoughts_and_scores)
        )
        
        return f"""Summarize the key reasoning findings from the following candidate reasoning paths.

{thoughts_str}

Provide a concise 2-3 sentence summary of:
1. How the top reasoning path approached the problem
2. Key assumptions made
3. Overall confidence in the conclusion

REASONING_SUMMARY: [Your summary here]

Keep it brief and non-technical for the user."""


class UserPrompts:
    """Prompts for user interactions."""
    
    @staticmethod
    def welcome() -> str:
        return """
╔════════════════════════════════════════════════════════════════╗
║  RAG + Tree of Thoughts - Deep Research System                ║
║                                                                ║
║  Ask any question about the knowledge base.                   ║
║  The system will explore multiple reasoning paths and find    ║
║  the most grounded and coherent answer.                       ║
╚════════════════════════════════════════════════════════════════╝
"""

    @staticmethod
    def query_prompt() -> str:
        return "\nYour question: "

    @staticmethod
    def processing() -> str:
        return "\n[Processing with Tree of Thoughts reasoning...]\n"
