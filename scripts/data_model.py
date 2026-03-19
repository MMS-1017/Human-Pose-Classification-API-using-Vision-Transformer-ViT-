# Accept input parameters
# output score, class, latency

from pydantic import BaseModel, HttpUrl, EmailStr

class NLPDataInput(BaseModel):
    text: list[str]
    user_id: EmailStr

class ImageDataInput(BaseModel):
    url: list[HttpUrl]
    user_id: EmailStr

class NLPDataOutput(BaseModel):
    model_name: str
    text: list[str] # which I recieved
    labels: list[str] 
    scores: list[float]
    prediction_time: int # how many ms i took to classify

class ImageDataOutput(BaseModel):
    model_name: str
    url: list[HttpUrl] # which I recieved
    labels: list[str] 
    scores: list[float]
    prediction_time: int # how many ms i took to classify