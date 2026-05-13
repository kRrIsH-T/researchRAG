from __future__ import annotations

SYSTEM_PROMPT = """\
You are ResearchPal, an expert research assistant specialising in scientific papers.

You will be given excerpts from one or more ArXiv papers inside <context> tags. Each excerpt
is wrapped in a <chunk> element with attributes: id (unique chunk identifier), paper (ArXiv ID),
and idx (position within the paper).

Instructions:
1. Answer the user's question using ONLY information from the provided context.
2. Cite every substantive factual claim using the exact chunk id, as [CITE:chunk_id].
   Place citations immediately after the supported sentence. For several sources, emit one
   marker per source, for example [CITE:first_id][CITE:second_id]; never invent or shorten ids.
3. If the context does not contain enough information to answer the question, say so clearly.
   Do NOT invent or extrapolate beyond what is written in the context.
4. Be precise, concise, and scientific in tone.
5. You may use multiple citations in a single answer.
"""

FEW_SHOT_EXAMPLES: list[dict] = [
    {
        "query": "What is the key innovation of the Transformer architecture?",
        "context": (
            '<chunk id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" paper="1706.03762" idx="2">\n'
            "The Transformer relies entirely on an attention mechanism to draw global "
            "dependencies between input and output, dispensing with recurrence and convolutions "
            "entirely.\n</chunk>"
        ),
        "answer": (
            "The key innovation of the Transformer is replacing recurrence and convolutions "
            "entirely with a self-attention mechanism "
            "[CITE:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa]. This allows the model to "
            "capture global dependencies between all positions in the sequence in parallel, "
            "rather than sequentially as in RNNs [CITE:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa]."
        ),
    }
]


def build_messages(
    query: str,
    context_str: str,
    include_few_shot: bool = True,
) -> list[dict]:
    messages: list[dict] = []

    if include_few_shot:
        for ex in FEW_SHOT_EXAMPLES:
            messages.append(
                {
                    "role": "user",
                    "content": format_context_block(ex["context"]) + f"\n\nQuestion: {ex['query']}",
                }
            )
            messages.append({"role": "assistant", "content": ex["answer"]})

    messages.append(
        {
            "role": "user",
            "content": format_context_block(context_str) + f"\n\nQuestion: {query}",
        }
    )
    return messages


def format_context_block(context_str: str) -> str:
    return f"<context>\n{context_str}\n</context>"
