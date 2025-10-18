from dotenv import load_dotenv
load_dotenv()


from fastapi import FastAPI, HTTPException, UploadFile 
from fastapi.middleware.cors import CORSMiddleware
import os
import aiofiles
from models.models import ProcessRequest  , ChatRequest
from langchain_community.document_loaders import TextLoader,PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
import google.generativeai as genai 

genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, PUT, DELETE, etc.)
    allow_headers=["*"],
)

@app.get('/')
def hello():

    app_name = os.getenv('APP_NAME')
    app_version = os.getenv('APP_VERSION')

    return {
        'message' : app_name,
        'message1' : app_version
}



@app.post('/upload/document/{project_id}' , status_code=201)
async def upload_file(project_id  , file : UploadFile):
    allowed_types = os.getenv('FILE_ALLoWED_TYPES')

    if(file.content_type not in allowed_types):
        raise HTTPException(status_code=400 , detail='unsupported type')



    project_directory = os.path.dirname(__file__) 
    project_directory = os.path.join( project_directory , 'files')
    project_directory = os.path.join( project_directory , project_id)

    if not os.path.exists(project_directory):
        os.makedirs(project_directory)

    file_directory = os.path.join(project_directory, file.filename)

    async with aiofiles.open(file_directory, 'wb') as f:
        while chunk := await file.read(int(os.getenv('FILE_UPLOAD_CHUNK_SIZE'))):
            await f.write(chunk)
    
    request_for_processing_file = ProcessRequest(file_id=file.filename)
    process_result = await process_file(project_id , request_for_processing_file)
    

    return {
        'upload result': 'file uploaded successfully',
        'process result': process_result
        }



def extract_root_file_extension(file_name):
    return os.path.splitext(file_name)[-1]

def get_file_loader(full_file_path):
    extension = extract_root_file_extension(file_name=full_file_path)
    if(extension == '.txt'):
        return TextLoader(full_file_path)
    if(extension== '.pdf'):
        return PyMuPDFLoader(full_file_path)
    return None




async def process_file(project_id , request : ProcessRequest):
    file_id = request.file_id
    chunk_size = request.chunk_size
    chunk_overlap = request.overlap_size

    project_path = os.path.join(os.path.dirname(__file__),'files', project_id)
    file_path = os.path.join(project_path, file_id)


    file_extension = extract_root_file_extension(file_id)
    document_loader = get_file_loader(file_path)
    file_content = document_loader.load()


    text_splitter = RecursiveCharacterTextSplitter( chunk_size= chunk_size , 
                                                   chunk_overlap = chunk_overlap
                                                   , length_function = len )
    
    chunked_documents = text_splitter.split_documents(file_content)

    if chunked_documents == None or len(chunked_documents) == 0:
        raise HTTPException(status_code=404, detail='parsing the document failed')
    

    # print(type(chunked_documents))
    # print(type(chunked_documents[0]))

    # embed the documents
    embeddings = await embed_chunks_and_store_on_disk(chunked_documents=chunked_documents)

 
    return  {            
            'processing result': "file processed successfully",
            'embedding result' : embeddings
            }

async def embed_chunks_and_store_on_disk(chunked_documents ):

    text  = []
    for chunk in chunked_documents:
        text.append(chunk.page_content)

    model = SentenceTransformer('all-MPNet-base-v2')
    embeddings = model.encode(text)

    print(embeddings)



    client = chromadb.PersistentClient(path='./chroma_db')

    collection_name = "my_precomputed_docs"
    try:
        client.delete_collection(name=collection_name)  # Optional: clean slate
    except:
        pass
    
    collection = client.create_collection(name=collection_name)



    ids = [f"chunk_{i}" for i in range(len(chunked_documents))]
    texts = [chunk.page_content for chunk in chunked_documents]
    metadatas = [chunk.metadata for chunk in chunked_documents]
    
    collection.add(
        embeddings=embeddings,      # YOUR pre-computed embeddings
        documents=texts,            # The text content
        metadatas=metadatas,        # Metadata
        ids=ids                     # Unique IDs
    )
    
    return  {
                'embedding result': 'chunks embedded and stored successfully',
            }


@app.post('/rag-query')
async def query_rag(request: ChatRequest):
    query_text = request.prompt
    model = SentenceTransformer('all-MPNet-base-v2')

    #this is a 2D list
    query_embedding = model.encode([query_text]).tolist()
   
    client = chromadb.PersistentClient(path='./chroma_db')
    collection = client.get_collection(name="my_precomputed_docs")
    
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=10,
        include=["embeddings", "documents", "metadatas", "distances"]
         
    )

    print(results['documents'])


    context = ""

    for doc in results['documents'][0]:
        context += doc + "\n"



    prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided context below.
        
            Context:
            {context}

            Question: {request.prompt}

            Answer:"""
    
    final_result = call_gemini(prompt=prompt)
    return {'response': final_result}
    



def call_gemini(prompt: str) -> str:
    """Call Google Gemini API with your prompt"""
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        response = model.generate_content(
            prompt
        )
        return response.text
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini API error: {str(e)}")
    

@app.post('/test-chat-with-llm')
async def chat_with_gemini(request: ChatRequest):
    user_prompt = request.prompt
    gemini_response = call_gemini(user_prompt)
    return {'response': gemini_response}

