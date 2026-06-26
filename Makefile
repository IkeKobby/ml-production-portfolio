.PHONY: setup test lint format format-check import-check docker-build docker-up docker-down clean help

PYTHON ?= python3
PROJECTS := 01_predictive_ml_service 02_personalized_search_recommender 03_agentic_mlops_assistant

help:
	@echo "ML Production Portfolio — available targets:"
	@echo "  make setup          Install dependencies for all projects"
	@echo "  make test           Run pytest across all projects"
	@echo "  make lint           Run ruff linter across all projects"
	@echo "  make format         Format code with ruff"
	@echo "  make format-check   Verify formatting without modifying files"
	@echo "  make import-check   Run import sanity tests across all projects"
	@echo "  make docker-build   Build Docker images for all services"
	@echo "  make docker-up      Start docker-compose stack"
	@echo "  make docker-down    Stop docker-compose stack"
	@echo "  make clean          Remove caches and build artifacts"

setup:
	@for proj in $(PROJECTS); do \
		echo "==> Setting up $$proj"; \
		cd $$proj && $(PYTHON) -m pip install -e ".[dev]" && cd ..; \
	done

test:
	@for proj in $(PROJECTS); do \
		echo "==> Testing $$proj"; \
		cd $$proj && $(PYTHON) -m pytest tests/ -v --tb=short && cd ..; \
	done

lint:
	@for proj in $(PROJECTS); do \
		echo "==> Linting $$proj"; \
		cd $$proj && $(PYTHON) -m ruff check src app tests scripts && cd ..; \
	done

format:
	@for proj in $(PROJECTS); do \
		echo "==> Formatting $$proj"; \
		cd $$proj && $(PYTHON) -m ruff format src app tests scripts && cd ..; \
	done

format-check:
	@for proj in $(PROJECTS); do \
		echo "==> Format check $$proj"; \
		cd $$proj && $(PYTHON) -m ruff format --check src app tests scripts && cd ..; \
	done

import-check:
	@for proj in $(PROJECTS); do \
		echo "==> Import check $$proj"; \
		cd $$proj && $(PYTHON) -m pytest tests/test_imports.py -v --tb=short && cd ..; \
	done

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
