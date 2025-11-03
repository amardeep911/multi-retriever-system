from ingestion.loaders import pdfLoader
from ingestion.loaders import csvLoader
from ingestion.loaders import urlLoader
from ingestion.db_unifier import insert_into_db

def run_ingestion(input_source: str):
    """
    Detects input type (PDF, CSV, or URL), loads data, and inserts into DB.
    """
    if input_source.endswith('.pdf'):
        documents = pdfLoader.load_pdf_documents(input_source)
    elif input_source.endswith('.csv'):
        documents = csvLoader.load_csv_documents(input_source)
    elif input_source.startswith('http://') or input_source.startswith('https://'):
        documents = urlLoader.load_url_documents(input_source)
    else:
        raise ValueError("Unsupported input source type. Provide a PDF, CSV, or URL.")  
    
    insert_into_db(documents)
    print(f"Inserted {len(documents)} documents into the database.")