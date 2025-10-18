from click import prompt
from pydantic import BaseModel


class ProcessRequest(BaseModel):
    file_id: str
    chunk_size: int = 500
    overlap_size : int = 100
    do_reset: int = 0


class ChatRequest(BaseModel):
    prompt: str