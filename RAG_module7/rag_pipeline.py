
from RAG_module7.memory_agent import retrieve_memory
from RAG_module7.memory_store import get_latest_roadmap
from RAG_module7.retriever import retrieve_documents
from RAG_module7.schemas import RAGResponse


def build_rag_context(cv_id: int, question: str) -> RAGResponse:
    # 1. Retrieve user memory and latest roadmap.
    memory = retrieve_memory(cv_id)
    roadmap = get_latest_roadmap(cv_id)

    target_career = (
        memory.target_career if memory and memory.target_career
        else roadmap.target_career if roadmap
        else None
    )

    # 2. Retrieve relevant knowledge.
    documents = retrieve_documents(
        question,
        target_career=target_career,
    )

    # 3. Build personalized user context.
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

    # 4. Add latest roadmap information.
    if roadmap:
        all_items = roadmap.all_items()

        completed = [
            item.skill for item in all_items
            if item.status == "done"
        ]

        in_progress = [
            item.skill for item in all_items
            if item.status == "in_progress"
        ]

        pending = [
            item.skill for item in all_items
            if item.status == "todo"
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

    # 5. Format retrieved knowledge.
    if documents:
        answer_context = "\n\n".join(
            f"Source: {doc.source}\n"
            f"Title: {doc.title}\n"
            f"Content: {doc.content}"
            for doc in documents
        )
    else:
        answer_context = "No relevant documents found."

    # 6. Combine all context.
    answer = (
        f"User context:\n{user_context}\n\n"
        f"Roadmap context:\n{roadmap_context}\n\n"
        f"Retrieved knowledge:\n{answer_context}"
    )

    return RAGResponse(
        question=question,
        answer=answer,
        sources=documents,
    )
