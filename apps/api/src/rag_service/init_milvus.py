from rag_service.integrations.milvus import initialize_collection
from rag_service.settings import Settings


def main() -> None:
    initialize_collection(Settings())


if __name__ == "__main__":
    main()
