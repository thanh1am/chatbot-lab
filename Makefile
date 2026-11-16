PY := python
PORT := 8000

.PHONY: install dev-backend dev-frontend build test eval docker clean tracing

install:
	cd backend && $(PY) -m pip install -r requirements-dev.txt
	cd frontend && npm install

tracing:
	cd backend && $(PY) -m pip install -r requirements-tracing.txt

dev-backend:
	cd backend && $(PY) -m uvicorn app.main:app --reload --port $(PORT)

dev-frontend:
	cd frontend && npm run dev

build:
	cd frontend && npm run build

test:
	cd backend && $(PY) -m pytest

eval:
	curl -s -X POST http://localhost:$(PORT)/api/eval/run | $(PY) -m json.tool

docker:
	docker compose up --build

clean:
	rm -rf backend/data backend/.pytest_cache frontend/dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
