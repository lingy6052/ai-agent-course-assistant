"""Build the local vector index for imported document passages."""

from course_agent.knowledge.embeddings import build_index


if __name__ == "__main__":
    print(f"Embedding index ready: {build_index()} passages")
