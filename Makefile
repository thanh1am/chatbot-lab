PY := uv
PORT := 8000

.PHONY: install dev-backend dev-frontend build test eval tracing docker clean

install:
	cd backend && uv sync
	cd frontend && npm install

tracing:
	cd backend && uv sync --extra tracing

dev-backend:
	cd backend && uv run uvicorn app.main:app --reload --port $(PORT)

dev-frontend:
	cd frontend && npm run dev

build:
	cd frontend && npm run build

test:
	cd backend && uv run pytest

eval:
	curl -s -X POST http://localhost:$(PORT)/api/eval/run | uv run python -m json.tool

docker:
	docker compose up --build

clean:
	rm -rf backend/data backend/.pytest_cache backend/.venv frontend/dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
