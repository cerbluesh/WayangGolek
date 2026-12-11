from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn, sys

class Req(BaseModel):
    state: list[float]

def make_app(agent_id):
    app = FastAPI()
    @app.post("/run")
    def run(req: Req):
        # Agent 0-3: reward +1 (baik), 4-7: reward -1 (buruk)
        reward = 1.0 if agent_id < 4 else -1.0
        return {"reward": reward, "result": f"agent_{agent_id} ok"}
    return app

if __name__ == "__main__":
    agent_id = int(sys.argv[1])
    port = 9001 + agent_id
    uvicorn.run(make_app(agent_id), host="0.0.0.0", port=port, log_level="error")
