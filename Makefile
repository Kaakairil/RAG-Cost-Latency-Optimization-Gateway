up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

lint:
	ruff check src tests

test:
	pytest -m "not integration"

test-all:
	pytest

eval:
	python eval/run_eval.py

migrate:
	python -c "import pathlib, os, psycopg; conn = psycopg.connect(os.environ['SUPABASE_DB_URL']); conn.autocommit = True; conn.cursor().execute(pathlib.Path('supabase/migrations/0001_init.sql').read_text()); conn.close(); print('migrated 0001_init.sql')"
