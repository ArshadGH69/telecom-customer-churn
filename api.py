"""Run locally with python -m uvicorn api:app."""
from functools import lru_cache
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from pipeline import load, score

app = FastAPI(title="Telecom churn lab", description="Fictional data for software testing and education.")
get_bundle = lru_cache(maxsize=1)(load)


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    contract: Literal["Monthly", "Annual", "Two years"]
    monthly_bill: float = Field(ge=150, le=2400)
    tenure: int = Field(ge=1, le=72)
    tickets: int = Field(default=0, ge=0, le=20)
    outages: int = Field(default=0, ge=0, le=20)
    late_payments: int = Field(default=0, ge=0, le=3)
    autopay: int = Field(default=1, ge=0, le=1)
    network: Literal["DSL", "Fibre", "Mobile"] = "Fibre"
    usage_change: float = Field(default=0, ge=-1, le=2)


@app.get("/health")
def health():
    return {"status": "ready", "model": get_bundle()[2]}


@app.post("/predict")
def predict(customer: Scenario):
    return score(get_bundle(), customer.model_dump(exclude_unset=True))
