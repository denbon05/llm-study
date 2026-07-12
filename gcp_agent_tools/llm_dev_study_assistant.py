import os

from dotenv import load_dotenv
from google.cloud import discoveryengine_v1 as discoveryengine

load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "llm-dev-502208")
DATA_STORE_ID = os.environ.get(
    "GOOGLE_CLOUD_DATA_STORE", "cloud-storage_1783858932693"
)


def search_my_data(
    project_id: str, data_store_id: str, query_text: str
) -> None:
    # Initialize the client
    client = discoveryengine.SearchServiceClient()

    # Construct the full path to your data store
    serving_config = client.serving_config_path(
        project=project_id,
        location="global",
        data_store=data_store_id,
        serving_config="default_search",
    )

    # Create the search request
    request = discoveryengine.SearchRequest(
        serving_config=serving_config,
        query=query_text,
        page_size=5,
        content_search_spec=discoveryengine.SearchRequest.ContentSearchSpec(
            summary_spec=discoveryengine.SearchRequest.ContentSearchSpec.SummarySpec(
                summary_result_count=3,
                include_citations=True,
            )
        ),
    )

    response = client.search(request)

    if response.summary and response.summary.summary_text:
        print(f"\nAnswer:\n{response.summary.summary_text}\n")
    else:
        print("\nNo answer could be generated for this query.\n")


if __name__ == "__main__":
    print("Welcome to the Study Assistant! (Press Ctrl+C to exit)")
    print(
        "Note: This is a single-turn search. Previous questions are not remembered."
    )

    try:
        while True:
            query: str = input("Ask a question: ").strip()
            if query:
                search_my_data(PROJECT_ID, DATA_STORE_ID, query)
    except KeyboardInterrupt:
        print("\nGoodbye!")
