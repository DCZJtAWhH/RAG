from rag_service.integrations.milvus import initialize_collection
from rag_service.settings import Settings


def main() -> None:
    settings = Settings()
    initialize_collection(settings)
    print(f"Milvus 集合 {settings.milvus_collection} 已就绪。")


if __name__ == "__main__":
    main()
