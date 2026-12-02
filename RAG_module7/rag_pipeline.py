from module1.llm_setup import get_llm
from RAG_module7.memory_agent import retrieve_memory
from RAG_module7.memory_store import get_latest_roadmap
from RAG_module7.retriever import retrieve_documents
from RAG_module7.schemas import RAGResponse


def build_rag_context(cv_id: int, question: str) -> RAGResponse:
    memory = retrieve_memory(cv_id)
    roadmap = get_latest_roadmap(cv_id)

    target_career = (
        memory.target_career if memory and memory.target_career
        else roadmap.target_career if roadmap
        else None
    )

    documents = retrieve_documents(
        question,
        target_career=target_career,
    )

    if memory:
        completed_skills = [
            item.get("skill", key)
            for key, item in memory.roadmap_progress.items()
            if item.get("status") == "done"
        ]

        user_context = (
            f"Target career: {target_career or 'Not selected'}\n"
            f"Current skills: {', '.join(memory.current_skills)}\n"
            f"Knowledge gaps: {', '.join(memory.knowledge_gaps)}\n"
            f"Completed skills: {', '.join(completed_skills)}"
        )
    else:
        user_context = "No user memory available."

    if roadmap:
        all_items = roadmap.all_items()

        completed = [
            item.skill for item in all_items if item.status == "done"
        ]
        in_progress = [
            item.skill for item in all_items if item.status == "in_progress"
        ]
        pending = [
            item.skill for item in all_items if item.status == "todo"
        ]

        roadmap_context = (
            f"Roadmap version: {roadmap.version}\n"
            f"Target career: {roadmap.target_career}\n"
            f"Total hours: {roadmap.total_hours}\n"
            f"Total weeks: {roadmap.total_weeks}\n"
            f"Completed roadmap skills: {', '.join(completed)}\n"
            f"Skills in progress: {', '.join(in_progress)}\n"
            f"Pending skills: {', '.join(pending[:10])}"
        )
    else:
        roadmap_context = "No saved roadmap available."

    answer_context = "\n\n".join(
        f"Source: {doc.source}\n"
        f"Title: {doc.title}\n"
        f"Content: {doc.content}"
        for doc in documents
    ) or "No relevant documents found."

    prompt = f"""
You are a helpful Data Science career learning assistant.

Answer the user's question using the retrieved knowledge and user context.

Rules:
- Give a clear, practical answer.
- Adapt explanations to the user's current skills and roadmap.
- Do not invent facts or sources.
- If the retrieved sources do not contain enough information, say so clearly.
- Treat graph prerequisites as hypotheses, not confirmed knowledge gaps.
- Do not claim the user has a skill unless the memory supports it.

User question:
{question}

User context:
{user_context}

Roadmap context:
{roadmap_context}

Retrieved knowledge:
{answer_context}
"""

    response = get_llm().invoke(prompt)
    answer = response.content

    return RAGResponse(
        question=question,
        answer=answer,
        sources=documents,
    )
